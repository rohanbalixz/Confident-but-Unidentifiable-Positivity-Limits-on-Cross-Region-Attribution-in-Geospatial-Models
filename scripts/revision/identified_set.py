"""The identified set for the covariate-attributable gap.

Under A1 (||grad mu|| <= L_local), A2 (L_local is K-Lipschitz) and
0 <= mu <= 1, with support S_tau = {z : d(z, source cloud) <= tau},
    g = E_T[mu(Z)] - E_S[mu(Z)]  in  [ E_T[lo(Z)] - E_S[mu],  E_T[hi(Z)] - E_S[mu] ],
    lo(z) = max(0, mu(b_z) - r(z)),  hi(z) = min(1, mu(b_z) + r(z)),
    r(z)  = L_local(b_z) e(z) + (K/2) e(z)^2,   e(z) = (d(z) - tau)_+ ,
where b_z is the point of S_tau nearest to z (b_z = z in support, so r = 0 there).
K is a sensitivity parameter (not identified): we sweep it and report breakdown values.

Population decomposition: E[Y|T] = P(in) E[Y|T,in] + P(out) E[Y|T,out].
Invariance check: under Y _||_ R | Z the observed gap must lie in the interval;
'excess' = lo-endpoint minus observed gap (> 0: observed gap below the identified set).

Inference: B bootstrap draws resampling target cities and CONUS footprint groups, refitting
mu_hat on each CONUS draw; the support geometry and L_local are held at full-sample values.
Writes results/metrics/revision/identified_set.json.
"""
import numpy as np

from common import TGT, ci, cluster_boot_idx, dump, fit_mu, load_all, local_L, loo_nn_dist, nn_dist

rng = np.random.default_rng(20261020)
B = 400
data = load_all()
c = data["conus"]
Zc, yc, gc = c["Z"], c["cnn_fom"], c["group"]
loo = loo_nn_dist(Zc, gc)
TAUS = {"0": 0.0, "p95": float(np.percentile(loo, 95)), "p99": float(np.percentile(loo, 99))}

# K calibration points: random-pair quantiles (slope_bounded_partial_id.json) and close-pair quantile
L_src = local_L(Zc, Zc, yc)
pairs_i, pairs_j = np.triu_indices(len(Zc), 1)
dz = np.linalg.norm(Zc[pairs_i] - Zc[pairs_j], axis=1)
ok = gc[pairs_i] != gc[pairs_j]
q_all = np.abs(L_src[pairs_i] - L_src[pairs_j])[ok] / dz[ok]
close = np.argsort(dz[ok])[:2000]
K_CAL = {"K50": 0.0217, "K90": 0.0671, "K95": 0.0920, "K99": 0.1626,
         "K95_close_pairs": float(np.percentile(q_all[close], 95)), "K_max_close_pairs": float(q_all[close].max())}
K_MAIN = {"0": 0.0, "K95": 0.0920, "K99": 0.1626, "K95_close": K_CAL["K95_close_pairs"]}
K_GRID = np.round(np.linspace(0, 1.0, 201), 4)

mu_full = fit_mu(Zc, yc)
geo = {}
for r in TGT:
    Zt = data[r]["Z"]
    d, s = nn_dist(Zc, Zt)
    geo[r] = {}
    for tname, tau in TAUS.items():
        e = np.maximum(0.0, d - tau)
        frac = np.where(d > 0, np.minimum(1.0, tau / np.maximum(d, 1e-12)), 1.0)
        bpt = Zc[s] + frac[:, None] * (Zt - Zc[s])
        bpt[e == 0] = Zt[e == 0]
        geo[r][tname] = {"e": e, "bpt": bpt, "L": local_L(bpt, Zc, yc), "in": e == 0}


def interval(centre, L, e, K, clip=True):
    rr = L * e + 0.5 * K * e ** 2
    lo, hi = centre - rr, centre + rr
    if clip:
        lo, hi = np.maximum(0.0, lo), np.minimum(1.0, hi)
    return lo, hi, rr


def summarise(r, tname, K, mu_pred, ES, yt, idx=None):
    gm = geo[r][tname]
    sel = slice(None) if idx is None else idx
    centre = mu_pred[sel]
    lo, hi, rr = interval(centre, gm["L"][sel], gm["e"][sel], K)
    return {"g0": centre.mean() - ES, "B": rr.mean(), "lo": lo.mean() - ES, "hi": hi.mean() - ES,
            "lo_raw": (centre - rr).mean() - ES, "hi_raw": (centre + rr).mean() - ES,
            "actual": yt[sel].mean() - ES}


ES = yc.mean()
pred = {r: {t: mu_full.predict(geo[r][t]["bpt"]) for t in TAUS} for r in TGT}
out = {"description": __doc__.strip().splitlines()[0], "source_mean": float(ES),
       "source_mean_heldout85": float(yc[c["heldout"]].mean()),
       "tau": TAUS, "K_calibration": K_CAL, "B": B, "regions": {}}

# ---- bootstrap draws (refit mu_hat on resampled CONUS footprint groups)
boot = {r: {t: {k: [] for k in K_MAIN} for t in TAUS} for r in TGT}
boot_grid = {r: {t: [] for t in TAUS} for r in TGT}
for b in range(B):
    ib = cluster_boot_idx(gc, rng)
    mu_b = fit_mu(Zc[ib], yc[ib])
    ES_b = yc[ib].mean()
    for r in TGT:
        it = cluster_boot_idx(data[r]["city"], rng)
        yt = data[r]["cnn_fom"]
        for t in TAUS:
            mp = mu_b.predict(geo[r][t]["bpt"])
            for k, K in K_MAIN.items():
                boot[r][t][k].append(summarise(r, t, K, mp, ES_b, yt, it))
            gm = geo[r][t]
            lo_grid = [np.maximum(0, mp[it] - (gm["L"][it] * gm["e"][it] + 0.5 * K * gm["e"][it] ** 2)).mean() - ES_b
                       for K in K_GRID]
            boot_grid[r][t].append(np.array(lo_grid) - (yt[it].mean() - ES_b))   # excess(K)

for r in TGT:
    yt = data[r]["cnn_fom"]
    rec = {"n_tiles": int(len(yt)), "actual_gap": float(yt.mean() - ES), "by_tau": {}}
    for t in TAUS:
        gm = geo[r][t]
        pin = float(gm["in"].mean())
        trec = {"share_in_support": pin, "n_in": int(gm["in"].sum()),
                "n_cities_in": int(len(np.unique(data[r]["city"][gm["in"]]))),
                "decomposition": {"P_in": pin,
                                  "E_Y_T": float(yt.mean()),
                                  "E_Y_T_in": float(yt[gm["in"]].mean()) if gm["in"].any() else None,
                                  "E_Y_T_out": float(yt[~gm["in"]].mean()) if (~gm["in"]).any() else None,
                                  "E_muhat_T_in": float(pred[r][t][gm["in"]].mean()) if gm["in"].any() else None,
                                  "E_muhat_projection_T_out": float(pred[r][t][~gm["in"]].mean()) if (~gm["in"]).any() else None},
                "K": {}}
        for k, K in K_MAIN.items():
            pt = summarise(r, t, K, pred[r][t], ES, yt)
            bs = boot[r][t][k]
            exc = np.array([x["lo"] - x["actual"] for x in bs])
            sign = "unidentified" if pt["lo"] <= 0 <= pt["hi"] else ("identified_positive" if pt["lo"] > 0 else "identified_negative")
            trec["K"][k] = {**{kk: float(v) for kk, v in pt.items()},
                            "lo_ci95": ci([x["lo"] for x in bs]), "hi_ci95": ci([x["hi"] for x in bs]),
                            "g0_ci95": ci([x["g0"] for x in bs]), "actual_ci95": ci([x["actual"] for x in bs]),
                            "sign_of_g": sign,
                            "share_boot_sign_identified": float(np.mean([(x["lo"] > 0) or (x["hi"] < 0) for x in bs])),
                            "excess": float(pt["lo"] - pt["actual"]), "excess_ci95": ci(exc),
                            "observed_gap_outside_set": bool(pt["actual"] < pt["lo"] or pt["actual"] > pt["hi"]),
                            "reject_transport_one_sided_5pct": bool(np.percentile(exc, 5) > 0)}
        # breakdown values on the fine K grid
        lo_g, hi_g = [], []
        for K in K_GRID:
            p = summarise(r, t, K, pred[r][t], ES, yt)
            lo_g.append(p["lo"]); hi_g.append(p["hi"])
        lo_g, hi_g = np.array(lo_g), np.array(hi_g)
        act = yt.mean() - ES
        straddle = np.flatnonzero((lo_g <= 0) & (hi_g >= 0))
        contains = np.flatnonzero(lo_g <= act)
        excess_boot = np.array(boot_grid[r][t])                      # (B, len(K_GRID))
        rejected = np.percentile(excess_boot, 5, axis=0) > 0
        trec["breakdown"] = {
            "K_sign_unidentified_from": float(K_GRID[straddle[0]]) if straddle.size else None,
            "K_observed_gap_enters_set": float(K_GRID[contains[0]]) if contains.size else None,
            "K_transport_rejected_up_to_5pct": float(K_GRID[np.flatnonzero(~rejected)[0] - 1])
            if (~rejected).any() and np.flatnonzero(~rejected)[0] > 0 else (None if (~rejected).any() else float(K_GRID[-1])),
            "lo_limit_K_inf": float(summarise(r, t, 1e6, pred[r][t], ES, yt)["lo"]),
            "curve": {"K": K_GRID[::5].tolist(), "lo": lo_g[::5].tolist(), "hi": hi_g[::5].tolist()}}
        rec["by_tau"][t] = trec
    out["regions"][r] = rec

# ---- sensitivity to the local-slope quantile (point estimates, tau = p95)
out["L_quantile_sensitivity"] = {}
for qL in (75, 90, 95):
    rec = {}
    for r in TGT:
        gm = geo[r]["p95"]
        Lq = local_L(gm["bpt"], Zc, yc, q=qL)
        yt = data[r]["cnn_fom"]
        rec[r] = {}
        for k in ("0", "K95"):
            lo, hi, _ = interval(pred[r]["p95"], Lq, gm["e"], K_MAIN[k])
            rec[r][k] = {"lo": float(lo.mean() - ES), "hi": float(hi.mean() - ES),
                         "observed_gap_outside_set": bool(yt.mean() - ES < lo.mean() - ES)}
    out["L_quantile_sensitivity"][f"q{qL}"] = rec

# ---- comparison bounds (point estimates)
import json, os
ot = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "results", "metrics", "ot_bound.json")))
out["comparison_bounds"] = {}
for r in TGT:
    act = out["regions"][r]["actual_gap"]
    t0 = out["regions"][r]["by_tau"]["0"]["K"]["K95"]
    tp = out["regions"][r]["by_tau"]["p95"]["K"]["K95"]
    W = ot["per_region"][r]["L90_W1"]
    out["comparison_bounds"][r] = {
        "outcome_range_only": [float(-ES), float(1 - ES)],
        "global_lipschitz_W1_L90": [float(-W), float(W)],
        "slope_bounded_tau0_unclipped": [t0["lo_raw"], t0["hi_raw"]],
        "slope_bounded_tau0_clipped": [t0["lo"], t0["hi"]],
        "slope_bounded_tau_p95_clipped": [tp["lo"], tp["hi"]],
        "actual_gap": act}
dump(out, "identified_set.json")

print("tau:", {k: round(v, 3) for k, v in TAUS.items()}, " K calibration:", {k: round(v, 3) for k, v in K_CAL.items()})
for r in TGT:
    print(f"\n{r}  actual gap {out['regions'][r]['actual_gap']:+.3f}")
    for t, tr in out["regions"][r]["by_tau"].items():
        bd = tr["breakdown"]
        print(f"  tau={t:15s} in-support {100 * tr['share_in_support']:5.1f}% (cities {tr['n_cities_in']})  "
              f"K_sign*={bd['K_sign_unidentified_from']}  K_enter*={bd['K_observed_gap_enters_set']}  "
              f"K_reject<= {bd['K_transport_rejected_up_to_5pct']}  lo(K=inf)={bd['lo_limit_K_inf']:+.3f}")
        for k, v in tr["K"].items():
            print(f"     K={k:9s} g0={v['g0']:+.3f}  B={v['B']:.3f}  set=[{v['lo']:+.3f},{v['hi']:+.3f}] "
                  f"CI_lo={[round(x, 3) for x in v['lo_ci95']]}  {v['sign_of_g']:20s} "
                  f"outside={v['observed_gap_outside_set']}  reject5%={v['reject_transport_one_sided_5pct']}")
