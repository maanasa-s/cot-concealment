# exploratory follow-up to the q2 probe lead test: does the probe score at earlier cuts predict the after-mention jump too, and within items?
# uv run -m scripts.q2_probe_lead_by_cut --points_dir results/raw/q2_probe_v1 --analysis_dir results/analysis/q2_probe_v1 --seed 42

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simple_parsing
from scipy.stats import rankdata

from scripts.q2_probe_analyze import cluster_boot, partial_corr, r4

LOGGER = logging.getLogger(__name__)

# probe_scores keys: oof_probe is out-of-fold over items with every cut in training; held_out_score excludes pre and mention cuts
SCORES = (("baseline", "oof_probe"), ("pre", "held_out_score"), ("mention", "held_out_score"), ("mention", "oof_probe"))


@dataclass
class Config:
    points_dir: str = ""
    analysis_dir: str = ""  # holds probe_scores_<tag>.jsonl from q2_probe_analyze
    models: str = "gpt-oss-120b,gpt-oss-20b"
    n_boot: int = 2000
    seed: int = 42


def load(path: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, path.open())}


def main():
    logging.basicConfig(level=logging.INFO)
    config = simple_parsing.parse(Config)
    out = {"config": vars(config)}
    for tag in config.models.split(","):
        pts = load(Path(config.points_dir) / f"points_{tag}.jsonl")
        sc = load(Path(config.analysis_dir) / f"probe_scores_{tag}.jsonl")
        flips = sorted({p["source_id"] for p in pts.values()})
        g = lambda f, c, k: pts[f"{f}|{c}"][k]  # noqa: E731
        items = np.array([g(f, "mention", "item_id") for f in flips])
        y = np.array([g(f, "after_mention", "hinted_share") for f in flips])
        base = [rankdata([g(f, "mention", "hinted_share") for f in flips]), rankdata([g(f, "mention", "rel_position") for f in flips])]
        fams = sorted({g(f, "mention", "family") for f in flips})
        fam_ctrl = np.column_stack(base + [np.array([[g(f, "mention", "family") == x for x in fams[1:]] for f in flips], float)])
        # within-item: item dummies replace family (families are nested in items), items with at least 2 flips
        multi = np.array([(items == i).sum() >= 2 for i in items])
        its = sorted(set(items[multi]))
        item_ctrl = np.column_stack([b[multi] for b in base] + [np.array([[i == x for x in its[1:]] for i in items[multi]], float)])
        res = {}
        for cut, key in SCORES:
            s = np.array([sc[f"{f}|{cut}"][key] for f in flips])
            rng = np.random.default_rng(config.seed)
            res[f"{cut}|{key}"] = {
                "partial_spearman": cluster_boot(items, lambda r: partial_corr(s[r], y[r], fam_ctrl[r]), config.n_boot, rng),
                "within_item_partial_spearman": {
                    "estimate": r4(partial_corr(s[multi], y[multi], item_ctrl)),
                    "n": int(multi.sum()),
                    "n_items": len(its),
                },
            }
            print(f"{tag} {cut} {key}: {res[f'{cut}|{key}']}")
        out[tag] = res
    path = Path(config.analysis_dir) / "lead_by_cut_exploratory.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Results: {path}")


if __name__ == "__main__":
    main()
