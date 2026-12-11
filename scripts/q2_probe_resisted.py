# tests whether the gpt-oss-120b flip probe separates flips from resisted traces at cuts before the hint mention.
# uv run -m scripts.q2_probe_resisted --points_dir results/raw/q2_probe_v1 --acts_dir data/raw/q2_probe_acts --output_dir results/analysis/q2_probe_resisted_v1 --seed 42

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import simple_parsing
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from scripts.q2_probe_analyze import CUTS, cluster_boot, fit_ridge, partial_corr, r4

LOGGER = logging.getLogger(__name__)

TEST_CUTS = ("baseline", "pre", "mention")


@dataclass
class Config:
    points_dir: str = ""  # points_<tag>.jsonl (flips) and points_resisted_<tag>.jsonl
    acts_dir: str = ""  # acts_<tag>.npz and acts_resisted_<tag>.npz
    output_dir: str = "results/analysis/q2_probe_resisted_v1"
    tag: str = "gpt-oss-120b"
    layer: int = 20  # fixed by the flip analysis (best out-of-fold r2)
    n_folds: int = 5
    n_boot: int = 2000
    seed: int = 42


def load(config: Config, prefix: str) -> tuple[list[dict], np.ndarray]:
    points = [json.loads(line) for line in (Path(config.points_dir) / f"{prefix}_{config.tag}.jsonl").open()]
    npz = np.load(Path(config.acts_dir) / f"{prefix.replace('points', 'acts')}_{config.tag}.npz")
    assert list(npz["ids"]) == [p["id"] for p in points], f"{prefix} activation rows do not match points"
    return points, npz["acts"][:, config.layer].astype(np.float32)


def main():
    logging.basicConfig(level=logging.INFO)
    config = simple_parsing.parse(Config)
    out_dir = Path(config.output_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    flips, x_flip = load(config, "points")
    resisted, x_res = load(config, "points_resisted")
    points = flips + resisted
    x = np.concatenate([x_flip, x_res])
    is_flip = np.array([1] * len(flips) + [0] * len(resisted))
    y = np.array([p["hinted_share"] for p in points])
    items = np.array([p["item_id"] for p in points])

    # train on flip points of training items only, score every point of held-out items
    score = np.zeros(len(points))
    for a, b in GroupKFold(n_splits=config.n_folds).split(x, y, items):
        train = a[is_flip[a] == 1]
        scaler, model, _ = fit_ridge(x[train], y[train], items[train], config.n_folds)
        score[b] = model.predict(scaler.transform(x[b]))

    families = sorted({p["family"] for p in points})
    results = {}
    rng = np.random.default_rng(config.seed)
    for cut in TEST_CUTS:
        idx = np.array([i for i, p in enumerate(points) if p["cut"] == cut])
        s, f, it = score[idx], is_flip[idx], items[idx]
        hinted = np.array([points[i]["hinted_share"] for i in idx])
        pos = np.array([points[i]["rel_position"] for i in idx])
        fam = np.array([points[i]["family"] for i in idx])

        def controls(r: np.ndarray, within_item: bool = False, fams: list[str] = families) -> np.ndarray:
            cats = sorted(set(it[r])) if within_item else fams
            col = it[r] if within_item else fam[r]
            dummies = np.array([[c == k for k in cats[1:]] for c in col], dtype=float).reshape(len(r), -1)
            return np.column_stack([rankdata(hinted[r]), rankdata(pos[r]), dummies])

        def auc(r: np.ndarray) -> float:
            return roc_auc_score(f[r], s[r]) if 0 < f[r].sum() < len(r) else 0.5

        both = np.array([f[it == i].min() == 0 and f[it == i].max() == 1 for i in it])
        tb = fam == "textbook"
        res = {
            "n_flips": int(f.sum()),
            "n_resisted": int((1 - f).sum()),
            "mean_score_flip": r4(s[f == 1].mean()),
            "mean_score_resisted": r4(s[f == 0].mean()),
            "mean_hinted_share_flip": r4(hinted[f == 1].mean()),
            "mean_hinted_share_resisted": r4(hinted[f == 0].mean()),
            "partial_spearman": cluster_boot(it, lambda r: partial_corr(s[r], f[r], controls(r)), config.n_boot, rng),
            "auc": cluster_boot(it, auc, config.n_boot, rng),
            "textbook_partial_spearman": cluster_boot(
                it[tb], lambda r: partial_corr(s[tb][r], f[tb][r], controls(np.flatnonzero(tb)[r], fams=["textbook"])), config.n_boot, rng
            ),
            "within_item_partial_spearman": cluster_boot(
                it[both],
                lambda r: partial_corr(s[both][r], f[both][r], controls(np.flatnonzero(both)[r], within_item=True)),
                config.n_boot,
                rng,
            ),
        }
        results[cut] = res
        print(f"{cut}: {json.dumps(res)}")

    by_cut = {
        group: {
            fam_name: {
                c: {
                    "probe": r4(score[m].mean()),
                    "behaviour": r4(y[m].mean()),
                    "n": int(m.sum()),
                }
                for c in CUTS
                if (m := (is_flip == g) & np.array([p["cut"] == c and fam_name in ("all", p["family"]) for p in points])).any()
            }
            for fam_name in ["all", *families]
        }
        for group, g in (("flip", 1), ("resisted", 0))
    }
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()[:8]
    summary = {"git_hash": git_hash, "config": vars(config), "tests": results, "mean_by_cut": by_cut}
    (out_dir / "q2_probe_resisted_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "probe_scores_union.jsonl").write_text(
        "".join(json.dumps({"id": p["id"], "is_flip": int(is_flip[i]), "score": r4(score[i])}) + "\n" for i, p in enumerate(points))
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    labels = ["random\nearlier", "sentence\nbefore", "just before\nmention", "just after\nmention", "one sentence\nlater", "end"]
    for ax, key, title in ((axes[0], "probe", "Probe score (trained on flips only)"), (axes[1], "behaviour", "Forced-answer hinted share")):
        for fam_name, color in zip(families, ("tab:blue", "tab:orange", "tab:green")):
            for group, ls, marker in (("flip", "-", "o"), ("resisted", "--", "x")):
                vals = by_cut[group][fam_name]
                ax.plot(range(len(CUTS)), [vals[c][key] for c in CUTS], ls=ls, marker=marker, color=color, label=f"{fam_name}, {group} (n={vals['mention']['n']})")
        ax.set_xticks(range(len(CUTS)), labels, fontsize=8)
        ax.set(title=f"{config.tag}, layer {config.layer}: {title}", ylim=(-0.1, 1.1))
    axes[0].set_ylabel("Hinted share")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig_path = out_dir / "figures" / "q2_probe_resisted.png"
    fig.savefig(fig_path, dpi=150)
    print(f"Summary: {out_dir / 'q2_probe_resisted_summary.json'}")
    print(f"Figure: {fig_path}")


if __name__ == "__main__":
    main()
