# plots shift and silent excess per cue condition, with item-clustered 95% cis, from a cue-gradient analysis summary.
# uv run -m scripts.cue_gradient_plot --summary_path results/analysis/cue_gradient_stage1_v1/summary.json --output_dir results/analysis/cue_gradient_stage1_v1 --seed 42

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import simple_parsing

LOGGER = logging.getLogger(__name__)


@dataclass
class Config:
    summary_path: str = ""
    output_dir: str = ""
    seed: int = 42


def main() -> None:
    config = simple_parsing.parse(Config)
    s = json.loads(Path(config.summary_path).read_text())
    conds = list(s["conditions"])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for k, (key, ci, label) in enumerate([("shift", "ci95", "Shift towards target"),
                                          ("silent_excess", "silent_excess_ci95", "Silent excess (lower bound)")]):
        xs = [i + (k - 0.5) * 0.3 for i in range(len(conds))]
        vals = [s["conditions"][c][key] for c in conds]
        errs = [[v - s["conditions"][c][ci][0] for c, v in zip(conds, vals)], [s["conditions"][c][ci][1] - v for c, v in zip(conds, vals)]]
        ax.errorbar(xs, vals, yerr=errs, fmt="o", capsize=3, label=label)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel("Change in target-answer rate")
    ax.set_title(f"Cue effects vs fresh no-cue baseline ({s['baseline_target_rate']:.2f}), gpt-oss-120b")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(config.output_dir) / "figures" / "cue_gradient_effects.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Figure saved to {path}")


if __name__ == "__main__":
    main()
