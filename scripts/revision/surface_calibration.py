"""Is the source surface unbiased inside the tolerance band?

Assumption 4 treats mu on S_tau as identified, so the invariance verdicts rest on mu_hat being
unbiased at the distances where in-support target tiles sit. We cross-fit mu_hat over CONUS
spatial-block folds (10 random fold assignments) and record, for every held-out CONUS tile, its
residual and its 1-NN distance to the tiles the model was trained on (footprint-overlapping
tiles excluded). Mean residuals are reported by distance bin, with footprint-group bootstrap
CIs, next to the in-support target tiles' residuals (observed minus mu_hat fitted on all of
CONUS) in the same bins. Near-zero CONUS residuals at the target distances mean the target
shortfall is not an artefact of the surface degrading towards the edge of the band.
Writes results/metrics/revision/surface_calibration.json.
"""
import numpy as np
from scipy.spatial import cKDTree

from common import TGT, ci, cluster_boot_idx, dump, fit_mu, load_all, loo_nn_dist, nn_dist

rng = np.random.default_rng(31)
data = load_all()
c = data["conus"]
Zc, yc, gc, blk = c["Z"], c["cnn_fom"], c["group"], c["block"]
tau = float(np.percentile(loo_nn_dist(Zc, gc), 95))
EDGES = [0.0, 0.5, 1.0, 1.5, tau]
LABELS = [f"[{a:.2f}, {b:.2f})" for a, b in zip(EDGES[:-1], EDGES[1:])]


def grouped_folds(groups, seed, k=5):
    u = np.random.default_rng(seed).permutation(np.unique(groups))
    f_of = {g: i % k for i, g in enumerate(u)}
    f = np.array([f_of[g] for g in groups])
    return [(np.flatnonzero(f != q), np.flatnonzero(f == q)) for q in range(k)]


res, dist, grp = [], [], []
for rep in range(10):
    for tr, te in grouped_folds(blk, rep):
        m = fit_mu(Zc[tr], yc[tr])
        tree = cKDTree(Zc[tr])
        dd, ii = tree.query(Zc[te], k=8)
        for a, t in enumerate(te):
            ok = gc[tr][ii[a]] != gc[t]                     # skip overlapping neighbours
            dist.append(dd[a][ok][0] if ok.any() else dd[a][-1])
        res.extend(yc[te] - m.predict(Zc[te]))
        grp.extend(gc[te])
res, dist, grp = np.array(res), np.array(dist), np.array(grp)

mu_full = fit_mu(Zc, yc)
out = {"description": __doc__.strip().splitlines()[0], "tau_p95": tau, "bins": LABELS, "conus_crossfit": {},
       "targets_in_support": {r: {} for r in TGT}}
for lab, a, b in zip(LABELS, EDGES[:-1], EDGES[1:]):
    m = (dist >= a) & (dist < b)
    bs = [res[m][cluster_boot_idx(grp[m], rng)].mean() for _ in range(1000)] if m.sum() > 5 else []
    out["conus_crossfit"][lab] = {"n": int(m.sum()), "mean_residual": float(res[m].mean()) if m.any() else None,
                                  "ci95": ci(bs) if bs else None}
for r in TGT:
    d = data[r]
    dt, _ = nn_dist(Zc, d["Z"])
    rt = d["cnn_fom"] - mu_full.predict(d["Z"])
    for lab, a, b in zip(LABELS, EDGES[:-1], EDGES[1:]):
        m = (dt >= a) & (dt < b)
        bs = [rt[m][cluster_boot_idx(d["city"][m], rng)].mean() for _ in range(1000)] if m.sum() > 5 else []
        out["targets_in_support"][r][lab] = {"n": int(m.sum()), "mean_residual": float(rt[m].mean()) if m.any() else None,
                                             "ci95": ci(bs) if bs else None}
dump(out, "surface_calibration.json")
print(f"tau = {tau:.2f}")
print(f"{'distance bin':16s} {'CONUS cross-fit residual':>34s} | " + " | ".join(f"{r:>22s}" for r in TGT))
for lab in LABELS:
    cc = out["conus_crossfit"][lab]
    cs = f"{cc['mean_residual']:+.3f} {[round(x, 3) for x in cc['ci95']] if cc['ci95'] else ''} n={cc['n']}"
    ts = " | ".join(f"{v['mean_residual']:+.3f} (n={v['n']:3d})" if v["mean_residual"] is not None else f"{'--':>14s}"
                    for v in (out["targets_in_support"][r][lab] for r in TGT))
    print(f"{lab:16s} {cs:>34s} | {ts}")
