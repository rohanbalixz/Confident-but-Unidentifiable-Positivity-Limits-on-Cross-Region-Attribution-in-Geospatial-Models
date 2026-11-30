"""Spatial-dependence sensitivity of the calibration of L_local, K and tau, and of the identified set.

For each of 5 spatial-block folds (unions of the 320-km upstream training blocks), the fold's
CONUS tiles are removed and everything source-side is recalibrated on the remaining tiles:
the local slope L_local, the calibration quantiles of K (random and closest pairs), the
tolerance tau (p95 of leave-one-out 1-NN distances), the source surface mu_hat and the source
mean. The identified set (tau = p95, K = that fold's random-pair q95) and the breakdown value
at which the observed gap enters the set are then recomputed (point estimates). Stable results
across folds mean the calibration is not driven by one part of CONUS.
Writes results/metrics/revision/calibration_spatial.json.
"""
import numpy as np

from common import TGT, dump, fit_mu, load_all, local_L, loo_nn_dist, nn_dist

data = load_all()
c = data["conus"]
Zc, yc, gc, blk = c["Z"], c["cnn_fom"], c["group"], c["block"]
ub = np.unique(blk)
fold_of = dict(zip(np.random.default_rng(0).permutation(ub), np.arange(len(ub)) % 5))
fold = np.array([fold_of[b] for b in blk])
K_GRID = np.round(np.linspace(0, 1.0, 201), 4)


def k_quantiles(Z, L, g, rng):
    i = rng.integers(0, len(Z), 20000)
    j = rng.integers(0, len(Z), 20000)
    ok = (i != j) & (g[i] != g[j])
    dz = np.linalg.norm(Z[i[ok]] - Z[j[ok]], axis=1)
    q_rand = np.abs(L[i[ok]] - L[j[ok]]) / dz
    a, b = np.triu_indices(len(Z), 1)
    keep = g[a] != g[b]
    d_all = np.linalg.norm(Z[a[keep]] - Z[b[keep]], axis=1)
    close = np.argsort(d_all)[:2000]
    q_close = np.abs(L[a[keep]][close] - L[b[keep]][close]) / d_all[close]
    return {"K90": float(np.percentile(q_rand, 90)), "K95": float(np.percentile(q_rand, 95)),
            "K99": float(np.percentile(q_rand, 99)), "K95_close": float(np.percentile(q_close, 95))}


out = {"description": __doc__.strip().splitlines()[0], "n_folds": 5, "folds": []}
for q in range(5):
    keep = fold != q
    Zs, ys, gs = Zc[keep], yc[keep], gc[keep]
    Ls = local_L(Zs, Zs, ys)
    Kq = k_quantiles(Zs, Ls, gs, np.random.default_rng(q))
    tau = float(np.percentile(loo_nn_dist(Zs, gs), 95))
    mu = fit_mu(Zs, ys)
    ES = ys.mean()
    rec = {"fold": q, "n_source_tiles": int(keep.sum()), "tau": tau, "K": Kq, "regions": {}}
    for r in TGT:
        Zt, yt = data[r]["Z"], data[r]["cnn_fom"]
        d, s = nn_dist(Zs, Zt)
        e = np.maximum(0.0, d - tau)
        frac = np.minimum(1.0, tau / np.maximum(d, 1e-12))
        bpt = np.where((e == 0)[:, None], Zt, Zs[s] + frac[:, None] * (Zt - Zs[s]))
        L = local_L(bpt, Zs, ys)
        cen = mu.predict(bpt)
        act = yt.mean() - ES

        def bounds(K):
            rr = L * e + 0.5 * K * e ** 2
            return np.maximum(0, cen - rr).mean() - ES, np.minimum(1, cen + rr).mean() - ES

        lo, hi = bounds(Kq["K95"])
        los = np.array([bounds(K)[0] for K in K_GRID])
        his = np.array([bounds(K)[1] for K in K_GRID])
        enter = np.flatnonzero(los <= act)
        straddle = np.flatnonzero((los <= 0) & (his >= 0))
        rec["regions"][r] = {"share_in_support": float((e == 0).mean()), "set_K95": [float(lo), float(hi)],
                             "observed_gap": float(act), "outside_at_K95": bool(act < lo or act > hi),
                             "K_observed_gap_enters_set": float(K_GRID[enter[0]]) if enter.size else None,
                             "K_sign_unidentified_from": float(K_GRID[straddle[0]]) if straddle.size else None}
    out["folds"].append(rec)

summ = {"K95_range": [min(f["K"]["K95"] for f in out["folds"]), max(f["K"]["K95"] for f in out["folds"])],
        "K95_close_range": [min(f["K"]["K95_close"] for f in out["folds"]), max(f["K"]["K95_close"] for f in out["folds"])],
        "tau_range": [min(f["tau"] for f in out["folds"]), max(f["tau"] for f in out["folds"])], "regions": {}}
for r in TGT:
    v = [f["regions"][r] for f in out["folds"]]
    ent = [x["K_observed_gap_enters_set"] for x in v]
    summ["regions"][r] = {"folds_outside_at_K95": int(sum(x["outside_at_K95"] for x in v)),
                          "share_in_support_range": [min(x["share_in_support"] for x in v), max(x["share_in_support"] for x in v)],
                          "K_enter_values": ent,
                          "folds_sign_unidentified_at_all_K": int(sum(x["K_sign_unidentified_from"] == 0.0 for x in v))}
out["summary"] = summ
dump(out, "calibration_spatial.json")
print("K95 (random pairs) across folds:", [round(x, 3) for x in summ["K95_range"]],
      "| K95 (close pairs):", [round(x, 3) for x in summ["K95_close_range"]], "| tau:", [round(x, 2) for x in summ["tau_range"]])
for r, v in summ["regions"].items():
    print(f"  {r:11s} in-support {[round(100 * x, 1) for x in v['share_in_support_range']]}%  outside set at K95 in "
          f"{v['folds_outside_at_K95']}/5 folds  K where gap enters set: {v['K_enter_values']}  sign unidentified at all K: {v['folds_sign_unidentified_at_all_K']}/5")
