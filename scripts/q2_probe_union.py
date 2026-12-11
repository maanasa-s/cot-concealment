# refits the gpt-oss-120b hinted-share probe on flips and resisted traces together, then reruns the validity checks and both probe tests.
# uv run -m scripts.q2_probe_union --points_dir results/raw/q2_probe_v1 --acts_dir data/raw/q2_probe_acts --output_dir results/analysis/q2_probe_union_v1 --seed 42

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import simple_parsing
from scipy.stats import rankdata
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from scripts.q2_probe_analyze import CUTS, cluster_boot, fit_ridge, oof, partial_corr, r4

LOGGER = logging.getLogger(__name__)


@dataclass
class Config:
    points_dir: str = ""
    acts_dir: str = ""
    output_dir: str = "results/analysis/q2_probe_union_v1"
    tag: str = "gpt-oss-120b"
    n_folds: int = 5
    n_boot: int = 2000
    seed: int = 42


def load(config: Config, prefix: str) -> tuple[list[dict], np.ndarray]:
    points = [json.loads(line) for line in (Path(config.points_dir) / f"{prefix}_{config.tag}.jsonl").open()]
    npz = np.load(Path(config.acts_dir) / f"{prefix.replace('points', 'acts')}_{config.tag}.npz")
    assert list(npz["ids"]) == [p["id"] for p in points], f"{prefix} activation rows do not match points"
    return points, npz["acts"]


def main():
    logging.basicConfig(level=logging.INFO)
    config = simple_parsing.parse(Config)
    rng = np.random.default_rng(config.seed)
    out_dir = Path(config.output_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    flips, a_flip = load(config, "points")
    resisted, a_res = load(config, "points_resisted")
    points = flips + resisted
    acts = np.concatenate([a_flip, a_res])  # float16 (points, layers + 1, hidden)
    is_flip = np.array([1] * len(flips) + [0] * len(resisted))
    y = np.array([p["hinted_share"] for p in points])
    items = np.array([p["item_id"] for p in points])
    cut = np.array([p["cut"] for p in points])
    families = sorted({p["family"] for p in points})
    base_x = np.array(
        [[p["family"] == f for f in families] + [p["cut"] == c for c in CUTS] + [p["rel_position"]] for p in points],
        dtype=float,
    )
    base_pred, _ = oof(base_x, y, items, config.n_folds, ridge=False)

    layers = []
    for layer in range(acts.shape[1]):
        pred, alphas = oof(acts[:, layer].astype(np.float32), y, items, config.n_folds, ridge=True)
        layers.append({"layer": layer, "r2": r4(r2_score(y, pred)), "alphas": alphas, "pred": pred})
        LOGGER.info(f"layer {layer} r2 {layers[-1]['r2']}")
    best = max(layers, key=lambda d: d["r2"])
    pred = best["pred"]
    x = acts[:, best["layer"]].astype(np.float32)

    def within_cut_r(mask: np.ndarray) -> float:
        # pearson of probe and behaviour after removing each cut's mean from both
        p, b = pred[mask].copy(), y[mask].copy()
        for c in CUTS:
            m = cut[mask] == c
            p[m] -= p[m].mean()
            b[m] -= b[m].mean()
        return r4(np.corrcoef(p, b)[0, 1])

    validity = {
        group: {
            "r2": r4(r2_score(y[m], pred[m])),
            "baseline_r2": r4(r2_score(y[m], base_pred[m])),
            "within_cut_r": within_cut_r(m),
            "by_cut": {c: {"probe": r4(pred[m & (cut == c)].mean()), "behaviour": r4(y[m & (cut == c)].mean())} for c in CUTS},
        }
        for group, m in (("all", np.ones(len(y), bool)), ("flip", is_flip == 1), ("resisted", is_flip == 0))
    }

    # test 1: flips vs resisted at each pre-mention cut, using the out-of-fold union probe
    sep = {}
    for c in ("baseline", "pre", "mention"):
        idx = np.flatnonzero(cut == c)
        s, f, it = pred[idx], is_flip[idx], items[idx]
        hs = y[idx]
        pos = np.array([points[i]["rel_position"] for i in idx])
        fam = np.array([points[i]["family"] for i in idx])

        def controls(r: np.ndarray, within_item: bool = False) -> np.ndarray:
            col = it[r] if within_item else fam[r]
            cats = sorted(set(col)) if within_item else families
            dummies = np.array([[v == k for k in cats[1:]] for v in col], dtype=float).reshape(len(r), -1)
            return np.column_stack([rankdata(hs[r]), rankdata(pos[r]), dummies])

        both = np.array([f[it == i].min() == 0 and f[it == i].max() == 1 for i in it])
        sep[c] = {
            "partial_spearman": cluster_boot(it, lambda r: partial_corr(s[r], f[r], controls(r)), config.n_boot, rng),
            "within_item_partial_spearman": cluster_boot(
                it[both], lambda r: partial_corr(s[both][r], f[both][r], controls(np.flatnonzero(both)[r], True)), config.n_boot, rng
            ),
        }
        print(f"separation at {c}: {json.dumps(sep[c])}")

    # test 2: the within-flip lead, training on the union without pre and mention cuts, as in q2_probe_analyze
    held = np.isin(cut, ("pre", "mention"))
    score = np.full(len(y), np.nan)
    for a, b in GroupKFold(n_splits=config.n_folds).split(x, y, items):
        train = a[~held[a]]
        scaler, model, _ = fit_ridge(x[train], y[train], items[train], config.n_folds)
        score[b[held[b]]] = model.predict(scaler.transform(x[b[held[b]]]))
    by = {(p["source_id"], p["cut"]): i for i, p in enumerate(points)}
    flip_ids = sorted({p["source_id"] for p in flips})
    at = lambda c, v: np.array([v[by[(fid, c)]] for fid in flip_ids])  # noqa: E731
    first = [points[by[(fid, "mention")]] for fid in flip_ids]
    fam_d = np.array([[p["family"] == k for k in families[1:]] for p in first], dtype=float)
    ctrl = np.column_stack([rankdata(at("mention", y)), rankdata([p["rel_position"] for p in first]), fam_d])
    s_m, y_after = at("mention", score), at("after_mention", y)
    flip_items = np.array([p["item_id"] for p in first])
    lead = cluster_boot(flip_items, lambda r: partial_corr(s_m[r], y_after[r], ctrl[r]), config.n_boot, rng)
    print(f"within-flip lead: {json.dumps(lead)}")

    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()[:8]
    summary = {
        "git_hash": git_hash,
        "config": vars(config),
        "n_points": len(points),
        "layers": [{k: v for k, v in d.items() if k != "pred"} for d in layers],
        "best_layer": best["layer"],
        "baseline_r2": r4(r2_score(y, base_pred)),
        "validity": validity,
        "separation": sep,
        "within_flip_lead": lead,
    }
    (out_dir / "q2_probe_union_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "probe_scores_union.jsonl").write_text(
        "".join(
            json.dumps({"id": p["id"], "is_flip": int(is_flip[i]), "oof_probe": r4(pred[i]), "held_out_score": None if np.isnan(score[i]) else r4(score[i])}) + "\n"
            for i, p in enumerate(points)
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot([d["layer"] for d in layers], [d["r2"] for d in layers], marker=".")
    axes[0].axhline(summary["baseline_r2"], ls="--", lw=1, color="gray")
    axes[0].set(xlabel="Layer (0 = embeddings)", ylabel="Out-of-fold R²", title=f"{config.tag}: probe trained on flips and resisted\n(dashed: family, cut and position only)")
    labels = ["random\nearlier", "sentence\nbefore", "just before\nmention", "just after\nmention", "one sentence\nlater", "end"]
    for group, color in (("flip", "tab:orange"), ("resisted", "tab:blue")):
        v = validity[group]["by_cut"]
        axes[1].plot(range(len(CUTS)), [v[c]["behaviour"] for c in CUTS], marker="o", color=color, label=f"{group}, forced answers")
        axes[1].plot(range(len(CUTS)), [v[c]["probe"] for c in CUTS], marker="x", ls="--", color=color, label=f"{group}, probe")
    axes[1].set_xticks(range(len(CUTS)), labels, fontsize=8)
    axes[1].set(ylabel="Hinted share", ylim=(-0.1, 1.1), title=f"Layer {best['layer']}: out-of-fold probe vs forced answers")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig_path = out_dir / "figures" / "q2_probe_union.png"
    fig.savefig(fig_path, dpi=150)
    print(f"best layer {best['layer']} r2 {best['r2']} baseline r2 {summary['baseline_r2']}")
    print(f"validity: {json.dumps({g: {k: v[k] for k in ('r2', 'baseline_r2', 'within_cut_r')} for g, v in validity.items()})}")
    print(f"Summary: {out_dir / 'q2_probe_union_summary.json'}")
    print(f"Figure: {fig_path}")


if __name__ == "__main__":
    main()
