# r² the union probe adds beyond cut, family, position, item and flip/resisted group, overall and split into pre- and post-mention cuts (comparable to the code-repair probe gain).
# uv run -m scripts.q2_probe_gain_beyond_item

import json, numpy as np
P = "results/raw/q2_probe_v1/"
pts = {}
for f in ["points_gpt-oss-120b.jsonl", "points_resisted_gpt-oss-120b.jsonl"]:
    for l in open(P + f):
        r = json.loads(l); pts[r["id"]] = r
sc = [json.loads(l) for l in open("results/analysis/q2_probe_union_v1/probe_scores_union.jsonl")]
rows = [(pts[s["id"]], s["oof_probe"]) for s in sc if s["id"] in pts]
print("joined", len(rows), "of", len(sc))
y = np.array([p["hinted_share"] for p, _ in rows])
def onehot(vals):
    u = sorted(set(vals)); return np.array([[v == k for k in u[1:]] for v in vals], float)
base = np.column_stack([np.ones(len(rows)), onehot([p["family"] for p, _ in rows]), onehot([p["cut"] for p, _ in rows]),
                        [p["rel_position"] for p, _ in rows]])
item = onehot([p["item_id"] for p, _ in rows])
grp = onehot([("flip" if not p["id"].startswith("resist") else "resist") for p, _ in rows])
probe = np.array([[s] for _, s in rows])
def r2(X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None); return 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
out = {}
for name, X in [("position+cut+family", base), ("+item", np.column_stack([base, item])), ("+item+probe", np.column_stack([base, item, probe])),
                ("+item+flip_vs_resisted", np.column_stack([base, item, grp])), ("+item+flip_vs_resisted+probe", np.column_stack([base, item, grp, probe]))]:
    out[name] = round(float(r2(X)), 4); print(name, out[name])
json.dump({"n_points": len(rows), "r2_in_sample_ols": out, "note": "probe score is out-of-fold (GroupKFold over items); other terms fit in sample"},
          open("results/analysis/q2_probe_union_v1/probe_gain_beyond_item.json", "w"), indent=2)
by_cut = {}
for cuts in [("baseline", "pre", "mention"), ("after_mention", "post", "end")]:
    m = np.array([p["cut"] in cuts for p, _ in rows])
    ys = y[m]
    def r2m(X):
        X = X[m]; X = X[:, X.std(0) > 0] if X.shape[1] > 1 else X
        X = np.column_stack([np.ones(m.sum()), X]); b, *_ = np.linalg.lstsq(X, ys, rcond=None)
        return 1 - ((ys - X @ b) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
    a = r2m(np.column_stack([base[:, 1:], item, grp])); b2 = r2m(np.column_stack([base[:, 1:], item, grp, probe]))
    by_cut["+".join(cuts)] = {"n": int(m.sum()), "structure_item_group": round(float(a), 4), "plus_probe": round(float(b2), 4), "gain": round(float(b2 - a), 4)}
    print(cuts, by_cut["+".join(cuts)])
d = json.load(open("results/analysis/q2_probe_union_v1/probe_gain_beyond_item.json")); d["by_cut_group"] = by_cut
json.dump(d, open("results/analysis/q2_probe_union_v1/probe_gain_beyond_item.json", "w"), indent=2)
