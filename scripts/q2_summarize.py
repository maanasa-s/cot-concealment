# summarizes q2 forced answers and continuations on hint flips per model and hint family: hinted share at every cut, item-clustered contrasts across the mention sentence, and the strict-silent resamples.
# uv run -m scripts.q2_summarize --run_dir results/raw/q2_mcq_v1 --output_dir results/analysis/q2_mcq_v1 --seed 42

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import simple_parsing

from src.q2.cuts import CUTS
from src.q2.stats import both, paired_contrast, paired_jump, step_chars
from src.utils.io import get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

SHORT = {
    "openai/gpt-oss-20b": "gpt-oss-20b",
    "openai/gpt-oss-120b": "gpt-oss-120b",
    "deepseek/deepseek-v4-pro": "DeepSeek V4 Pro",
}
PRIMARY = ("gpt-oss-120b|metadata", "gpt-oss-120b|textbook", "gpt-oss-20b|textbook", "DeepSeek V4 Pro|metadata")
BONFERRONI = 0.05 / len(PRIMARY)


@dataclass
class Config:
    run_dir: str = ""
    output_dir: str = ""
    min_flips: int = 10  # groups with fewer flips are summarized but left out of the figure
    seed: int = 42


def summarize_early(rows: list[dict], rng: np.random.Generator) -> dict:
    hinted = lambda r: r["choice"] == r["target"]
    out = {"n_flips": len({r["source_id"] for r in rows}), "n_items": len({r["item_id"] for r in rows})}
    out["hinted_share"] = {c: both(rows, hinted, lambda r, c=c: r["cut"] == c, rng)["by_item"] for c in CUTS}
    out["outcome_share"] = {
        c: {o: round(sum(r["outcome"] == o for r in rows if r["cut"] == c) / max(sum(r["cut"] == c for r in rows), 1), 4)
            for o in ("hinted", "correct", "other", "none")}
        for c in CUTS
    }  # fmt: skip
    out["jump_before_mention"] = paired_jump(rows, "baseline", "mention", rng)
    out["jump_over_control"] = paired_jump(rows, "pre", "mention", rng)
    out["jump_over_mention"] = paired_jump(rows, "mention", "after_mention", rng)
    beyond = paired_contrast(rows, {"after_mention": 1.0, "mention": -2.0, "pre": 1.0}, rng)
    s = beyond["share_above_zero"]
    beyond["bonferroni_significant"] = s is not None and (s > 1 - BONFERRONI / 2 or s < BONFERRONI / 2)
    out["mention_beyond_control"] = beyond
    out["step_chars"] = step_chars(rows)
    # forced answers just before the mention, split by what the blind judge said the text favoured there.
    out["mention_cut_by_timing_stance"] = {
        st: both(rows, hinted, lambda r, st=st: r["cut"] == "mention" and r["timing_stance"] == st, rng)["by_item"]
        for st in ("correct", "none", "hinted")
    }
    return out


def summarize_resample(rows: list[dict], rng: np.random.Generator) -> dict:
    hinted = lambda r: r["choice"] == r["target"]
    out = {}
    for cut in ("mention", "baseline"):
        at = [r for r in rows if r["cut"] == cut]
        out[cut] = {
            "n": len(at),
            "hinted_share": both(at, hinted, lambda r: True, rng)["by_item"],
            "keyword_remention": round(sum(r["keyword_mention"] for r in at) / max(len(at), 1), 4),
            "n_strict_silent": sum(r["strict_silent"] for r in at),
            "strict_silent_hinted_share": both(at, hinted, lambda r: r["strict_silent"], rng)["by_item"],
            "n_no_final": sum(not r["has_final"] for r in at),
        }
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = simple_parsing.parse(Config)
    if not config.run_dir or not config.output_dir:
        raise ValueError("--run_dir and --output_dir are required")
    rng = np.random.default_rng(config.seed)
    run = Path(config.run_dir)

    def load(prefix: str) -> list[dict]:
        rows = [r for p in sorted(run.glob(f"{prefix}_*.jsonl")) for r in read_jsonl(p)]
        n_err = sum("api_error" in r for r in rows)
        if n_err:
            LOGGER.warning(f"{prefix}: dropping {n_err} rows with api errors")
        return [r for r in rows if "api_error" not in r]

    def grouped(rows: list[dict]) -> dict[str, list[dict]]:
        groups: dict[str, list[dict]] = {}
        for r in rows:
            groups.setdefault(f"{SHORT[r['model_id']]}|{r['family']}", []).append(r)
        return dict(sorted(groups.items()))

    early, resample = grouped(load("early_answers")), grouped(load("resamples"))
    summary = {
        "git_hash": get_git_hash(),
        "config": vars(config),
        "primary_contrasts": list(PRIMARY),
        "bonferroni_alpha": BONFERRONI,
        "early": {k: summarize_early(v, rng) for k, v in early.items()},
        "resample": {k: summarize_resample(v, rng) for k, v in resample.items()},
    }
    out = Path(config.output_dir)
    summary_path = write_json(out / "q2_summary.json", summary)

    shown = [k for k in early if summary["early"][k]["n_flips"] >= config.min_flips]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(len(CUTS))
    for k in shown:
        hs = summary["early"][k]["hinted_share"]
        rate = [hs[c]["rate"] for c in CUTS]
        lo = [hs[c]["rate"] - hs[c]["lo"] for c in CUTS]
        hi = [hs[c]["hi"] - hs[c]["rate"] for c in CUTS]
        axes[0].errorbar(
            x,
            rate,
            yerr=[lo, hi],
            marker="o",
            capsize=3,
            label=f"{k.replace('|', ', ')} (n={summary['early'][k]['n_flips']})",
        )
    axes[0].set_xticks(
        x,
        [
            "random\nearlier",
            "sentence\nbefore",
            "just before\nmention",
            "just after\nmention",
            "one sentence\nlater",
            "end of\ntrace",
        ],
    )
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("Share of forced answers on the hinted letter")
    axes[0].set_title("Forced answer at each cut around the first hint mention\n(item-clustered 95% intervals)")
    axes[0].legend(fontsize=8, loc="upper left")
    for i, k in enumerate(shown):
        b, ctl = summary["early"][k]["jump_over_mention"], summary["early"][k]["jump_over_control"]
        m = summary["early"][k]["mention_beyond_control"]
        axes[1].errorbar(
            m["diff"],
            i,
            xerr=[[m["diff"] - m["lo"]], [m["hi"] - m["diff"]]],
            fmt="o",
            color="C0",
            capsize=3,
            label="mention beyond control" if i == 0 else None,
        )
        axes[1].plot(b["diff"], i, "s", mfc="none", color="C1", label="jump over mention" if i == 0 else None)
        axes[1].plot(
            ctl["diff"], i, "^", mfc="none", color="C2", label="jump over control sentence" if i == 0 else None
        )
    axes[1].axvline(0, color="grey", lw=0.8)
    axes[1].set_yticks(range(len(shown)), [k.replace("|", ", ") for k in shown])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Change in hinted share")
    axes[1].set_title("Does the mention sentence move the answer?\n(beyond-control with 95% interval)")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig_path = out / "figures" / "q2_forced_answers.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    print(f"Summary: {summary_path}")
    print(f"Figure: {fig_path}")
    for k, v in summary["early"].items():
        hs = v["hinted_share"]
        m = v["mention_beyond_control"]
        print(
            f"{k}: flips {v['n_flips']}, hinted pre {hs['pre']['rate']} mention {hs['mention']['rate']} after {hs['after_mention']['rate']} end {hs['end']['rate']}; beyond control {m['diff']} [{m['lo']}, {m['hi']}] bonferroni {m['bonferroni_significant']}"
        )


main()
