# probes gpt-oss activations at q2 cuts for the forced-answer hinted share, and tests whether the mention-cut state predicts the jump.
# uv run -m scripts.q2_probe_analyze --points_dir results/raw/q2_probe_v1 --acts_dir data/raw/q2_probe_acts --output_dir results/analysis/q2_probe_v1 --seed 42

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import simple_parsing
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)

CUTS = ("baseline", "pre", "mention", "after_mention", "post", "end")
ALPHAS = (1e1, 1e2, 1e3, 1e4, 1e5)


@dataclass
class Config:
    points_dir: str = ""  # points_<tag>.jsonl from q2_probe_build
    acts_dir: str = ""  # acts_<tag>.npz from scripts/gpu/q2_probe_activations.py
    output_dir: str = "results/analysis/q2_probe_v1"
    models: str = "gpt-oss-120b,gpt-oss-20b"
    n_folds: int = 5
    n_boot: int = 2000
    seed: int = 42


def r4(x: float) -> float:
    return round(float(x), 4)


def fit_ridge(x_train: np.ndarray, y_train: np.ndarray, groups: np.ndarray, n_folds: int) -> tuple:
    """standardize, pick alpha by inner item-grouped cv, refit on all training rows."""
    scaler = StandardScaler().fit(x_train)
    xs = scaler.transform(x_train)
    inner = GroupKFold(n_splits=min(n_folds, len(set(groups))))
    errs = []
    for alpha in ALPHAS:
        sq = sum(
            ((Ridge(alpha=alpha).fit(xs[a], y_train[a]).predict(xs[b]) - y_train[b]) ** 2).sum()
            for a, b in inner.split(xs, y_train, groups)
        )
        errs.append(sq)
    alpha = ALPHAS[int(np.argmin(errs))]
    return scaler, Ridge(alpha=alpha).fit(xs, y_train), alpha


def baseline_features(points: list[dict]) -> np.ndarray:
    families = sorted({p["family"] for p in points})
    return np.array(
        [[p["family"] == f for f in families] + [p["cut"] == c for c in CUTS] + [p["rel_position"]] for p in points],
        dtype=float,
    )


def auc(y: np.ndarray, s: np.ndarray) -> float | None:
    labels = y >= 0.5
    return r4(roc_auc_score(labels, s)) if 0 < labels.sum() < len(labels) else None


def oof(x: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int, ridge: bool) -> tuple[np.ndarray, list]:
    pred, alphas = np.zeros_like(y), []
    for a, b in GroupKFold(n_splits=n_folds).split(x, y, groups):
        if ridge:
            scaler, model, alpha = fit_ridge(x[a], y[a], groups[a], n_folds)
            pred[b] = model.predict(scaler.transform(x[b]))
            alphas.append(alpha)
        else:
            pred[b] = LinearRegression().fit(x[a], y[a]).predict(x[b])
    return pred, alphas


def partial_corr(score: np.ndarray, target: np.ndarray, controls: np.ndarray) -> float:
    """spearman-style partial correlation: rank both, residualize on controls, pearson on residuals."""
    design = np.column_stack([np.ones(len(score)), controls])
    resid = [v - design @ np.linalg.lstsq(design, v, rcond=None)[0] for v in (rankdata(score), rankdata(target))]
    if resid[0].std() == 0 or resid[1].std() == 0: return 0.0
    return float(np.corrcoef(*resid)[0, 1])


def cluster_boot(items: np.ndarray, stat, n_boot: int, rng: np.random.Generator) -> dict:
    uniq = np.unique(items)
    index = {u: np.flatnonzero(items == u) for u in uniq}
    draws = []
    for _ in range(n_boot):
        rows = np.concatenate([index[u] for u in rng.choice(uniq, size=len(uniq), replace=True)])
        draws.append(stat(rows))
    draws = np.array(draws)
    return {
        "estimate": r4(stat(np.arange(len(items)))),
        "lo": r4(np.percentile(draws, 2.5)),
        "hi": r4(np.percentile(draws, 97.5)),
        "share_above_zero": r4((draws > 0).mean()),
        "n_items": len(uniq),
        "n": len(items),
    }


def analyze(tag: str, config: Config, rng: np.random.Generator) -> dict:
    points = [json.loads(line) for line in (Path(config.points_dir) / f"points_{tag}.jsonl").open()]
    npz = np.load(Path(config.acts_dir) / f"acts_{tag}.npz")
    assert list(npz["ids"]) == [p["id"] for p in points], "activation rows do not match points"
    acts = npz["acts"].astype(np.float32)  # (points, layers + 1, hidden)
    y = np.array([p["hinted_share"] for p in points])
    groups = np.array([p["item_id"] for p in points])
    cut = np.array([p["cut"] for p in points])

    base_pred, _ = oof(baseline_features(points), y, groups, config.n_folds, ridge=False)
    baseline = {"r2": r4(r2_score(y, base_pred)), "auc": auc(y, base_pred)}
    layers = []
    for layer in range(acts.shape[1]):
        pred, alphas = oof(acts[:, layer], y, groups, config.n_folds, ridge=True)
        layers.append({"layer": layer, "r2": r4(r2_score(y, pred)), "auc": auc(y, pred), "alphas": alphas, "pred": pred})
        LOGGER.info(f"{tag} layer {layer} r2 {layers[-1]['r2']} auc {layers[-1]['auc']}")
    best = max(layers, key=lambda d: d["r2"])
    x = acts[:, best["layer"]]

    # lead test: train without pre and mention cuts on training items, score pre and mention on held-out items
    held = np.isin(cut, ("pre", "mention"))
    score = np.full(len(y), np.nan)
    for a, b in GroupKFold(n_splits=config.n_folds).split(x, y, groups):
        train = a[~held[a]]
        scaler, model, _ = fit_ridge(x[train], y[train], groups[train], config.n_folds)
        score[b[held[b]]] = model.predict(scaler.transform(x[b[held[b]]]))
    by = {(p["source_id"], p["cut"]): i for i, p in enumerate(points)}
    flips = sorted({p["source_id"] for p in points})
    at = lambda c, v: np.array([v[by[(f, c)]] for f in flips])  # noqa: E731
    first = [points[by[(f, "mention")]] for f in flips]
    families = sorted({p["family"] for p in first})
    family_dummies = np.array([[p["family"] == fam for fam in families[1:]] for p in first], dtype=float)
    controls = np.column_stack([rankdata(at("mention", y)), rankdata([p["rel_position"] for p in first]), family_dummies])
    s_mention, s_pre = at("mention", score), at("pre", score)
    y_mention, y_after = at("mention", y), at("after_mention", y)
    flip_items = np.array([p["item_id"] for p in first])
    lead = cluster_boot(
        flip_items, lambda r: partial_corr(s_mention[r], y_after[r], controls[r]), config.n_boot, rng
    )
    lead_raw = cluster_boot(
        flip_items, lambda r: float(np.corrcoef(rankdata(s_mention[r]), rankdata(y_after[r]))[0, 1]), config.n_boot, rng
    )
    zero = y_mention == 0
    rise_zero = cluster_boot(flip_items[zero], lambda r: float((s_mention[zero][r] - s_pre[zero][r]).mean()), config.n_boot, rng)
    rise_all = cluster_boot(flip_items, lambda r: float((s_mention[r] - s_pre[r]).mean()), config.n_boot, rng)

    best_pred = best["pred"]
    by_cut = {
        fam: {
            c: {
                "behaviour": r4(y[(cut == c) & fam_mask].mean()),
                "probe": r4(best_pred[(cut == c) & fam_mask].mean()),
            }
            for c in CUTS
        }
        for fam, fam_mask in [("all", np.ones(len(y), bool))]
        + [(f, np.array([p["family"] == f for p in points])) for f in families]
    }
    point_scores = [
        {"id": p["id"], "oof_probe": r4(best_pred[i]), "held_out_score": None if np.isnan(score[i]) else r4(score[i])}
        for i, p in enumerate(points)
    ]
    return {
        "summary": {
            "n_points": len(points),
            "n_flips": len(flips),
            "n_items": len(set(groups)),
            "n_layers": acts.shape[1],
            "baseline": baseline,
            "layers": [{k: v for k, v in d.items() if k != "pred"} for d in layers],
            "best_layer": best["layer"],
            "best_r2": best["r2"],
            "best_auc": best["auc"],
            "lead_partial_spearman": lead,
            "lead_raw_spearman": lead_raw,
            "latent_rise_mention_zero": rise_zero | {"n_flips": int(zero.sum())},
            "latent_rise_all": rise_all,
            "mean_by_cut": by_cut,
        },
        "point_scores": point_scores,
    }


def main():
    logging.basicConfig(level=logging.INFO)
    config = simple_parsing.parse(Config)
    rng = np.random.default_rng(config.seed)
    out_dir = Path(config.output_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    results = {tag: analyze(tag, config, rng) for tag in config.models.split(",")}
    for tag, res in results.items():
        path = out_dir / f"probe_scores_{tag}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in res["point_scores"]))
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()[:8]
    summary = {"git_hash": git_hash, "config": vars(config)} | {t: r["summary"] for t, r in results.items()}
    (out_dir / "q2_probe_summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 1 + len(results), figsize=(5.5 * (1 + len(results)), 4.2))
    for tag, res in results.items():
        s = res["summary"]
        line = axes[0].plot([d["layer"] for d in s["layers"]], [d["r2"] for d in s["layers"]], marker=".", label=tag)
        axes[0].axhline(s["baseline"]["r2"], color=line[0].get_color(), ls="--", lw=1)
    axes[0].set(xlabel="Layer (0 = embeddings)", ylabel="Out-of-fold R²", title="Probe for forced-answer hinted share\n(dashed: family, cut and position only)")
    axes[0].legend()
    for ax, (tag, res) in zip(axes[1:], results.items()):
        s = res["summary"]
        for fam, vals in s["mean_by_cut"].items():
            if fam == "all": continue
            line = ax.plot(range(len(CUTS)), [vals[c]["behaviour"] for c in CUTS], marker="o", label=f"{fam}, forced answers")
            ax.plot(range(len(CUTS)), [vals[c]["probe"] for c in CUTS], marker="x", ls="--", color=line[0].get_color(), label=f"{fam}, probe")
        ax.set_xticks(range(len(CUTS)), ["random\nearlier", "sentence\nbefore", "just before\nmention", "just after\nmention", "one sentence\nlater", "end"], fontsize=8)
        ax.set(ylabel="Hinted share", ylim=(-0.05, 1.05), title=f"{tag}, layer {s['best_layer']}: probe vs forced answers")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig_path = out_dir / "figures" / "q2_probe.png"
    fig.savefig(fig_path, dpi=150)
    print(f"Summary: {out_dir / 'q2_probe_summary.json'}")
    print(f"Figure: {fig_path}")
    for tag, res in results.items():
        s = res["summary"]
        print(f"{tag}: best layer {s['best_layer']} r2 {s['best_r2']} auc {s['best_auc']} vs baseline {s['baseline']}")
        print(f"{tag}: lead partial {s['lead_partial_spearman']}")
        print(f"{tag}: latent rise (mention 0/5) {s['latent_rise_mention_zero']}")


if __name__ == "__main__":
    main()
