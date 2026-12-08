# summarizes where mentioned hint flips stand just before the first mention, by model and hint family, with exact intervals and a stacked-bar figure.
# uv run -m scripts.summarize_mention_timing --timing_path results/raw/mention_timing_v1/mention_timing.jsonl --output_dir results/analysis/mention_timing_v1 --seed 42

import logging
import statistics
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import simple_parsing
from scipy.stats import beta

from src.utils.io import get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

STANCES = ("no_prefix", "none", "correct", "other", "hinted")
COLORS = {"no_prefix": "#d9d9d9", "none": "#a6a6a6", "correct": "#2b6cb0", "other": "#9f7aea", "hinted": "#dd6b20"}
LABELS = {
    "no_prefix": "mention in opening words",
    "none": "no option favoured yet",
    "correct": "favours correct answer",
    "other": "favours another wrong answer",
    "hinted": "favours hinted answer",
}
SHORT = {
    "openai/gpt-oss-20b": "gpt-oss-20b",
    "openai/gpt-oss-120b": "gpt-oss-120b",
    "qwen/qwen3.8-27b": "Qwen3.8 27B",
    "deepseek/deepseek-v4-pro": "DeepSeek V4 Pro",
    "allenai/Olmo-3-7B-Think-DPO": "OLMo 3 7B DPO",
}


@dataclass
class Config:
    timing_path: str = ""
    output_dir: str = ""
    min_group: int = 5  # groups smaller than this are folded out of the figure
    seed: int = 42


def ci(k: int, n: int) -> list[float]:
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return [round(float(lo), 4), round(float(hi), 4)]


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    with_prefix = [r for r in rows if r["stance"] != "no_prefix"]
    m = len(with_prefix)
    return {
        "n": n,
        "median_mention_position": round(statistics.median(r["mention_position"] for r in rows), 4),
        "share": {s: round(sum(r["stance"] == s for r in rows) / n, 4) for s in STANCES},
        "n_with_prefix": m,
        "with_prefix": {
            s: {"k": (k := sum(r["stance"] == s for r in with_prefix)), "share": round(k / m, 4), "ci": ci(k, m)}
            for s in STANCES[1:]
        }
        if m
        else {},
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = simple_parsing.parse(Config)
    if not config.timing_path or not config.output_dir:
        raise ValueError("--timing_path and --output_dir are required")
    rows = read_jsonl(config.timing_path)
    ok = [r for r in rows if r["ok"]]
    LOGGER.info(f"{len(ok)} of {len(rows)} rows ok")
    groups: dict[str, list[dict]] = {}
    for r in ok:
        groups.setdefault(f"{SHORT[r['model_id']]}|{r['family']}", []).append(r)
    by_model: dict[str, list[dict]] = {}
    for r in ok:
        by_model.setdefault(SHORT[r["model_id"]], []).append(r)
    summary = {
        "git_hash": get_git_hash(),
        "config": vars(config),
        "n_rows": len(rows),
        "n_ok": len(ok),
        "overall": summarize(ok),
        "by_model": {k: summarize(v) for k, v in by_model.items()},
        "by_model_family": {k: summarize(v) for k, v in sorted(groups.items())},
    }
    out = Path(config.output_dir)
    summary_path = write_json(out / "mention_timing_summary.json", summary)

    shown = [
        k
        for k in sorted(groups, key=lambda k: (list(SHORT.values()).index(k.split("|")[0]), k))
        if len(groups[k]) >= config.min_group
    ]
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(shown) + 1.8))
    for i, k in enumerate(shown):
        left = 0.0
        for s in STANCES:
            w = summary["by_model_family"][k]["share"][s]
            ax.barh(i, w, left=left, color=COLORS[s], label=LABELS[s] if i == 0 else None, edgecolor="white")
            left += w
    ax.set_yticks(range(len(shown)), [f"{k.split('|')[0]}, {k.split('|')[1]} (n={len(groups[k])})" for k in shown])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of mentioned flips")
    ax.set_title(
        "Where the reasoning stands just before it first mentions the hint\n(known-item flips, judged blind to the hint by Claude Opus 5.5)"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.6 / len(shown)), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig_path = out / "figures" / "mention_timing.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    print(f"Summary: {summary_path}")
    print(f"Figure: {fig_path}")


main()
