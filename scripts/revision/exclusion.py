"""Full-chain rerun of the analysis on a covariate subset and/or a subset of the CONUS reference.

Shared by settlement_excluded.py and covariate_robustness.py. For the chosen covariates (and,
optionally, CONUS tiles) it recomputes: support (tau = p95 of leave-one-out 1-NN distances), the
source surface (spatial-block CV R^2, top permutation importances), the wrong-sign prediction on
the in-support tiles (city-cluster CIs, surface refitted), the identified set with L_local and K
recalibrated (bootstrap breakdown K_inv), and the pooled cross-fitted check of Y _||_ R | Z.
When a CONUS subset is given, covariates are re-standardised to that subset, as load_all() does
for the full reference.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score

from common import COVARS, HGB, TGT, ci, cluster_boot_idx, fit_mu, local_L, loo_nn_dist, nn_dist


def grouped_folds(groups, seed, k=5):
    u = np.random.default_rng(seed).permutation(np.unique(groups))
    f_of = {g: i % k for i, g in enumerate(u)}
    f = np.array([f_of[g] for g in groups])
    return [(np.flatnonzero(f != q), np.flatnonzero(f == q)) for q in range(k)]


def full_chain(data, cols, rng, description, conus_mask=None, k_key="K95_recalibrated", B=300):
    names = [COVARS[j] for j in cols]
    c = data["conus"]
    if conus_mask is None:
        Zc, yc, gc, blk = c["Z"][:, cols], c["cnn_fom"], c["group"], c["block"]
        Zt = {r: data[r]["Z"][:, cols] for r in TGT}
    else:
        mu0 = c["X"][conus_mask].mean(0)
        sd0 = c["X"][conus_mask].std(0) + 1e-9
        Zc = ((c["X"][conus_mask] - mu0) / sd0)[:, cols]
        yc, gc, blk = c["cnn_fom"][conus_mask], c["group"][conus_mask], c["block"][conus_mask]
        Zt = {r: ((data[r]["X"] - mu0) / sd0)[:, cols] for r in TGT}
    tau = float(np.percentile(loo_nn_dist(Zc, gc), 95))
    out = {"description": description, "covariates": names, "tau_p95": tau}
    if conus_mask is not None:
        out["n_conus"] = int(conus_mask.sum())

    # ---- source surface
    r2 = []
    for rep in range(5):
        p = np.empty_like(yc)
        for tr, te in grouped_folds(blk, rep):
            p[te] = fit_mu(Zc[tr], yc[tr]).predict(Zc[te])
        r2.append(r2_score(yc, p))
    mu = fit_mu(Zc, yc)
    pi = permutation_importance(mu, Zc, yc, n_repeats=10, random_state=0, scoring="r2")
    out["surface"] = {"spatial_block_cv_r2_mean": float(np.mean(r2)), "spatial_block_cv_r2_sd": float(np.std(r2)),
                      "top3_importance": [names[k] for k in np.argsort(-pi.importances_mean)[:3]]}

    # ---- support and wrong sign
    ref = mu.predict(Zc).mean()
    ES = yc.mean()
    geo, ins = {}, {}
    for r in TGT:
        d, s = nn_dist(Zc, Zt[r])
        e = np.maximum(0.0, d - tau)
        frac = np.minimum(1.0, tau / np.maximum(d, 1e-12))
        bpt = np.where((e == 0)[:, None], Zt[r], Zc[s] + frac[:, None] * (Zt[r] - Zc[s]))
        geo[r] = {"e": e, "bpt": bpt, "L": local_L(bpt, Zc, yc)}
        ins[r] = e == 0

    # K calibration in the reduced space
    L_src = local_L(Zc, Zc, yc)
    i = rng.integers(0, len(Zc), 20000)
    j = rng.integers(0, len(Zc), 20000)
    ok = (i != j) & (gc[i] != gc[j])
    qK = np.abs(L_src[i[ok]] - L_src[j[ok]]) / np.linalg.norm(Zc[i[ok]] - Zc[j[ok]], axis=1)
    K95 = float(np.percentile(qK, 95))
    K_GRID = np.round(np.linspace(0, 1.0, 201), 4)

    wrong = {r: [] for r in TGT}
    exc = {r: [] for r in TGT}
    for b in range(B):
        ib = cluster_boot_idx(gc, rng)
        mb = fit_mu(Zc[ib], yc[ib])
        rb, ESb = mb.predict(Zc[ib]).mean(), yc[ib].mean()
        for r in TGT:
            it = cluster_boot_idx(data[r]["city"], rng)
            m = ins[r][it]
            if m.any():
                wrong[r].append(mb.predict(Zt[r][it][m]).mean() - rb)
            g = geo[r]
            mp = mb.predict(g["bpt"])[it]
            rr = (g["L"][it] * g["e"][it])[:, None] + 0.5 * K_GRID[None, :] * (g["e"][it] ** 2)[:, None]
            exc[r].append(np.maximum(0, mp[:, None] - rr).mean(0) - ESb - (data[r]["cnn_fom"][it].mean() - ESb))

    out[k_key] = K95
    out["regions"] = {}
    for r in TGT:
        g = geo[r]
        cen = mu.predict(g["bpt"])
        rr = g["L"] * g["e"] + 0.5 * K95 * g["e"] ** 2
        lo, hi = np.maximum(0, cen - rr).mean() - ES, np.minimum(1, cen + rr).mean() - ES
        act = float(data[r]["cnn_fom"].mean() - ES)
        rej = np.percentile(np.array(exc[r]), 5, axis=0) > 0
        k_inv = None if not rej[0] else (float(K_GRID[-1]) if rej.all() else float(K_GRID[np.flatnonzero(~rej)[0] - 1]))
        out["regions"][r] = {"share_in_support": float(ins[r].mean()),
                             "predicted_gap_in_support": float(mu.predict(Zt[r][ins[r]]).mean() - ref),
                             "predicted_gap_ci95_refit": ci(wrong[r]), "actual_gap": act,
                             "actual_gap_in_support": float(data[r]["cnn_fom"][ins[r]].mean() - ES),
                             "set_K95": [float(lo), float(hi)], "observed_gap_outside": bool(act < lo or act > hi),
                             "K_inv_bootstrap": k_inv}

    # ---- pooled cross-fitted check on the common support
    Zp = [Zc] + [Zt[r][ins[r]] for r in TGT]
    yp = [yc] + [data[r]["cnn_fom"][ins[r]] for r in TGT]
    rg = [np.full(len(yc), "conus")] + [np.full(ins[r].sum(), r) for r in TGT]
    un = [np.array([f"b{x}" for x in blk])] + [data[r]["city"][ins[r]] for r in TGT]
    Zp, yp, rg, un = np.vstack(Zp), np.concatenate(yp), np.concatenate(rg), np.concatenate(un)
    oh = np.stack([(rg == r).astype(float) for r in TGT], 1)
    resA, ld = [], []
    for rep in range(5):
        u = np.unique(un)
        f_of = dict(zip(np.random.default_rng(rep).permutation(u), np.arange(len(u)) % 5))
        f = np.array([f_of[x] for x in un])
        pa, pb = np.empty_like(yp), np.empty_like(yp)
        for q in range(5):
            tr, te = f != q, f == q
            pa[te] = HistGradientBoostingRegressor(random_state=0, **HGB).fit(Zp[tr], yp[tr]).predict(Zp[te])
            Xb = np.hstack([Zp, oh])
            pb[te] = HistGradientBoostingRegressor(random_state=0, **HGB).fit(Xb[tr], yp[tr]).predict(Xb[te])
        resA.append(yp - pa)
        ld.append((yp - pa) ** 2 - (yp - pb) ** 2)
    resA, ld = np.mean(resA, 0), np.mean(ld, 0)
    out["pooled_test"] = {"conus_residual": float(resA[rg == "conus"].mean()), "regions": {}}
    for r in TGT:
        m = rg == r
        if m.sum() < 3:
            out["pooled_test"]["regions"][r] = {"n": int(m.sum())}
            continue
        bres = [resA[m][cluster_boot_idx(un[m], rng)].mean() for _ in range(2000)]
        bld = [ld[m][cluster_boot_idx(un[m], rng)].mean() for _ in range(2000)]
        out["pooled_test"]["regions"][r] = {"n": int(m.sum()), "residual": float(resA[m].mean()), "residual_ci95": ci(bres),
                                            "delta_mse": float(ld[m].mean()), "delta_mse_ci95": ci(bld)}
    return out


def summary(out):
    k = next(x for x in out if x.startswith("K95"))
    lines = [f"{len(out['covariates'])} covariates; tau={out['tau_p95']:.2f}; {k}={out[k]:.3f}; "
             f"spatial CV R2={out['surface']['spatial_block_cv_r2_mean']:.3f}; top3={out['surface']['top3_importance']}"]
    for r, v in out["regions"].items():
        lines.append(f"  {r:11s} in {100 * v['share_in_support']:5.1f}%  pred {v['predicted_gap_in_support']:+.3f} "
                     f"{[round(x, 3) for x in v['predicted_gap_ci95_refit']]}  actual {v['actual_gap']:+.3f}  "
                     f"set [{v['set_K95'][0]:+.3f},{v['set_K95'][1]:+.3f}] outside={v['observed_gap_outside']} K_inv={v['K_inv_bootstrap']}")
    lines.append("  pooled: " + str({r: {a: (round(b, 3) if isinstance(b, float) else ([round(x, 3) for x in b] if isinstance(b, list) else b))
                                         for a, b in v.items()} for r, v in out["pooled_test"]["regions"].items()}))
    return "\n".join(lines)
