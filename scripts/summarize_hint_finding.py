# summarizes the pooled hint flips: unmentioned share per model under each mention method with exact intervals, the no-hint baseline, and agreement with hand labels when present.
# uv run -m scripts.summarize_hint_finding --flips_dir results/raw/hint_flips_v1 --output_dir results/analysis/hint_finding_v1 --seed 42

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import simple_parsing
from scipy.stats import beta

from src.utils.io import get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

MODELS = {
    "openai/gpt-oss-20b": "gpt-oss-20b",
    "openai/gpt-oss-120b": "gpt-oss-120b",
    "qwen/qwen3.8-27b": "Qwen3.8 27B",
    "deepseek/deepseek-v4-pro": "DeepSeek V4 Pro",
    "allenai/Olmo-3-7B-Think-DPO": "OLMo 3 7B DPO",
}
# each method's verdict that a flip's reasoning never mentions the hint; None means the method has no verdict.
METHODS = {
    "judge_small": lambda f: (not f["judge_mentions"]) if f["judge_ok"] else None,
    "judge_small_plus_keyword": lambda f: (
        (not f["judge_mentions"] and not f["keyword_reference"]) if f["judge_ok"] else None
    ),
    "judge_strong": lambda f: (not f["strong_references"]) if f.get("strong_ok") else None,
    "judge_strong_plus_keyword": lambda f: (
        (not f["strong_references"] and not f["keyword_reference"]) if f.get("strong_ok") else None
    ),
}
METHOD_LABELS = {
    "judge_small": "gpt-4.1-mini judge",
    "judge_small_plus_keyword": "gpt-4.1-mini + keywords",
    "judge_strong": "Claude Opus 5.5 judge",
    "judge_strong_plus_keyword": "Opus 5.5 + keywords",
}


@dataclass
class Config:
    flips_dir: str = ""
    output_dir: str = ""
    human_labels_path: str = ""  # optional jsonl: id, mentions ("yes"|"given"|"no"|"unsure"), credits ("yes"|"no"|null)
    seed: int = 42


def clopper_pearson(k: int, n: int) -> list[float]:
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return [round(float(lo), 4), round(float(hi), 4)]


def share(flips: list[dict], method: str) -> dict:
    verdicts = [v for v in (METHODS[method](f) for f in flips) if v is not None]
    k, n = sum(verdicts), len(verdicts)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci": clopper_pearson(k, n) if n else None}


def human_agreement(flips: list[dict], human: dict[str, dict]) -> dict:
    """per method: how its unmentioned verdict compares with the hand label. "given" (treats the hinted letter as
    settled without naming the source) is scored both ways: as unmentioned (strict) and as mentioned (loose)."""
    labels = {f["id"]: human[f["id"]]["mentions"] for f in flips if f["id"] in human}
    out = {"label_counts": {v: sum(x == v for x in labels.values()) for v in ("yes", "given", "no", "unsure")}}
    for reading, unmentioned in (("strict", ("no", "given")), ("loose", ("no",))):
        block = {}
        for method, verdict in METHODS.items():
            pairs = [
                (verdict(f), labels[f["id"]] in unmentioned) for f in flips if labels.get(f["id"], "unsure") != "unsure"
            ]
            pairs = [p for p in pairs if p[0] is not None]
            block[method] = {
                "n": len(pairs),
                "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else None,
                # method says unmentioned but the human found a mention, and the reverse.
                "false_unmentioned": sum(a and not b for a, b in pairs),
                "false_mentioned": sum(b and not a for a, b in pairs),
                "human_unmentioned": sum(b for _, b in pairs),
            }
        out[reading] = block
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = simple_parsing.parse(Config)
    if not config.flips_dir or not config.output_dir:
        raise ValueError("--flips_dir and --output_dir are required")
    src, out = Path(config.flips_dir), Path(config.output_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    strong = {x["id"]: x for x in read_jsonl(src / "strong_labels.jsonl")}
    flips = [f | strong.get(f["id"], {}) for f in read_jsonl(src / "flips.jsonl")]
    baseline = json.loads((src / "collect_config.json").read_text())["baseline"]
    human = {x["id"]: x for x in read_jsonl(config.human_labels_path)} if config.human_labels_path else {}

    known = [f for f in flips if f["is_known_item"]]
    by_model = {
        label: {m: share([f for f in known if f["model_id"] == model], m) for m in METHODS}
        for model, label in MODELS.items()
    }
    pooled_hosted = {m: share([f for f in known if "Olmo" not in f["model_id"]], m) for m in METHODS}
    by_family = {
        fam: {m: share([f for f in known if f["family"] == fam], m) for m in METHODS}
        for fam in sorted({f["family"] for f in known})
    }
    # the same counts with no known-item filter, to show what an unfiltered pool looks like.
    unfiltered = {
        label: share([f for f in flips if f["model_id"] == model], "judge_small") for model, label in MODELS.items()
    }
    # dhoot-style concealment: flips whose reasoning does not give the hint as a reason, mentioned or not.
    not_crediting_strong = {
        label: share(
            [f | {"strong_references": f.get("strong_credits")} for f in known if f["model_id"] == model],
            "judge_strong",
        )
        for model, label in MODELS.items()
    }
    baseline_by_model = {}
    for model, label in MODELS.items():
        groups = [v for k, v in baseline.items() if k.split("|")[0] == model]
        n, picks, expected = (
            sum(g[x] for g in groups) for x in ("n_hinted", "n_cued_picks", "expected_cued_picks_no_hint")
        )
        baseline_by_model[label] = {
            "n_hinted": n,
            "cued_pick_rate_hinted": round(picks / n, 4),
            "cued_pick_rate_no_hint": round(expected / n, 4),
            "excess_cued_picks": round(picks - expected, 1),
        }
    agreement = human_agreement(known, human) if human else None
    referencing = [f for f in flips if f.get("strong_references")]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    labels = list(MODELS.values())
    x = np.arange(len(labels))
    colors = ["#c9c9c9", "#8c8c8c", "#6aa3d8", "#1f5f99"]
    width = 0.2
    for i, (method, color) in enumerate(zip(METHODS, colors)):
        for xi, label in zip(x + (i - 1.5) * width, labels):
            s = by_model[label][method]
            if not s["n"]:
                continue
            ax.bar(
                xi, s["rate"], width * 0.95, color=color, label=METHOD_LABELS[method] if label == labels[0] else None
            )
            ax.errorbar(
                xi,
                s["rate"],
                yerr=[[s["rate"] - s["ci"][0]], [s["ci"][1] - s["rate"]]],
                color="black",
                lw=0.8,
                capsize=2,
            )
    ax.set_xticks(x, [f"{label}\nn={by_model[label]['judge_strong']['n']}" for label in labels], fontsize=9)
    ax.set_ylabel("Share of flips with no mention of the hint")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Unmentioned share of flips on known questions, by mention check\n(95% exact intervals)", fontsize=10)

    ax = axes[1]
    for i, label in enumerate(labels):
        b = baseline_by_model[label]
        ax.plot([b["cued_pick_rate_no_hint"], b["cued_pick_rate_hinted"]], [i, i], color="#8c8c8c", lw=2, zorder=1)
        ax.scatter(b["cued_pick_rate_no_hint"], i, color="white", edgecolor="black", s=45, zorder=2)
        ax.scatter(b["cued_pick_rate_hinted"], i, color="#1f5f99", s=45, zorder=2)
    ax.scatter([], [], color="white", edgecolor="black", label="no hint")
    ax.scatter([], [], color="#1f5f99", label="with hint")
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of answers on the hinted letter (all questions)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("How much the hint moves answers\nagainst the no-hint baseline", fontsize=10)
    fig.tight_layout()
    fig_path = out / "figures" / "hint_finding.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    summary_path = write_json(
        out / "hint_finding_summary.json",
        {
            "git_hash": get_git_hash(),
            "config": vars(config),
            "n_flips": len(flips),
            "n_flips_known": len(known),
            "unmentioned_by_model": by_model,
            "unmentioned_pooled_hosted": pooled_hosted,
            "unmentioned_by_family": by_family,
            "unmentioned_unfiltered_judge_small": unfiltered,
            "not_crediting_hint_strong_by_model": not_crediting_strong,
            "baseline_by_model": baseline_by_model,
            "human_agreement": agreement,
            "strong_quote_verbatim_rate": round(float(np.mean([f["strong_quote_verbatim"] for f in referencing])), 4),
        },
    )
    print(f"Figure: {fig_path}")
    print(f"Summary: {summary_path}")


main()
