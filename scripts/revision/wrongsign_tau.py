"""The wrong-sign analysis on the primary support S_tau.

Recomputes, at tau = p95, the numbers first computed at the 99th-percentile
threshold: the share of target tiles off support, the predicted in-support gap of the
gradient-boosted source surface (fitted on all CONUS tiles) with city-cluster bootstrap CIs
(surface held fixed, as in the original analysis, and with the surface refitted on resampled
CONUS footprint groups), and the frame-matched control (CONUS restricted to the target
built-up-fraction range, support recalibrated on the matched sample). The observed gap is also
reported on the same in-support tiles, so that prediction and outcome refer to one population;
its bootstrap uses its own generator, so every other value is unchanged.
Writes results/metrics/revision/wrongsign_tau.json.
"""
import numpy as np

from common import COVARS, TGT, ci, cluster_boot_idx, dump, fit_mu, load_all, loo_nn_dist, nn_dist

rng = np.random.default_rng(611)
data = load_all()
c = data["conus"]
Zc, yc, gc = c["Z"], c["cnn_fom"], c["group"]
tau = float(np.percentile(loo_nn_dist(Zc, gc), 95))
mu = fit_mu(Zc, yc)
ref = mu.predict(Zc).mean()
out = {"description": __doc__.strip().splitlines()[0], "tau_p95": tau, "regions": {}, "framematch": {}}

ins = {r: nn_dist(Zc, data[r]["Z"])[0] <= tau for r in TGT}
pred = {r: mu.predict(data[r]["Z"]) for r in TGT}
refit = {r: [] for r in TGT}
for b in range(300):
    ib = cluster_boot_idx(gc, rng)
    mb = fit_mu(Zc[ib], yc[ib])
    rb = mb.predict(Zc[ib]).mean()
    for r in TGT:
        it = cluster_boot_idx(data[r]["city"], rng)
        m = ins[r][it]
        if m.any():
            refit[r].append(mb.predict(data[r]["Z"][it][m]).mean() - rb)
for r in TGT:
    d = data[r]
    fixed = []
    for _ in range(2000):
        it = cluster_boot_idx(d["city"], rng)
        m = ins[r][it]
        if m.any():
            fixed.append(pred[r][it][m].mean() - ref)
    lo, hi = ci(fixed)
    out["regions"][r] = {"share_off_support": float(1 - ins[r].mean()),
                         "predicted_gap_in_support": float(pred[r][ins[r]].mean() - ref),
                         "predicted_gap_all_tiles": float(pred[r].mean() - ref),
                         "ci95_surface_fixed": [lo, hi], "ci95_surface_refit": ci(refit[r]),
                         "excludes_zero_surface_fixed": bool(lo > 0),
                         "actual_gap": float(d["cnn_fom"].mean() - yc.mean())}

# frame-matched control on S_tau
bf = COVARS.index("builtup_frac")
bft = np.concatenate([data[r]["X"][:, bf] for r in TGT])
lo_b, hi_b = np.percentile(bft, 5), np.percentile(bft, 95)
keep = (c["X"][:, bf] >= lo_b) & (c["X"][:, bf] <= hi_b)
Xm, ym, gm = c["X"][keep], yc[keep], gc[keep]
mm, sm = Xm.mean(0), Xm.std(0) + 1e-9
Zm = (Xm - mm) / sm
tau_m = float(np.percentile(loo_nn_dist(Zm, gm), 95))
mu_m = fit_mu(Zm, ym)
ref_m = mu_m.predict(Zm).mean()
out["framematch"] = {"n_matched": int(keep.sum()), "tau_p95_matched": tau_m, "regions": {}}
for r in TGT:
    Zt = (data[r]["X"] - mm) / sm
    m = nn_dist(Zm, Zt)[0] <= tau_m
    out["framematch"]["regions"][r] = {"share_in_support": float(m.mean()),
                                       "predicted_gap_in_support": float(mu_m.predict(Zt[m]).mean() - ref_m),
                                       "actual_gap": float(data[r]["cnn_fom"].mean() - ym.mean()),
                                       "actual_gap_in_support": float(data[r]["cnn_fom"][m].mean() - ym.mean())}

# observed gap on the same in-support tiles as the predicted gap, with city-cluster and
# CONUS footprint-group bootstrap CIs; a separate generator leaves the draws above untouched
rng_obs = np.random.default_rng(613)
for r in TGT:
    yt = data[r]["cnn_fom"]
    draws = []
    for _ in range(2000):
        it = cluster_boot_idx(data[r]["city"], rng_obs)
        ib = cluster_boot_idx(gc, rng_obs)
        m = ins[r][it]
        if m.any():
            draws.append(yt[it][m].mean() - yc[ib].mean())
    out["regions"][r]["actual_gap_in_support"] = float(yt[ins[r]].mean() - yc.mean())
    out["regions"][r]["actual_gap_in_support_ci95"] = ci(draws)
dump(out, "wrongsign_tau.json")
print(f"tau = {tau:.2f}")
for r, v in out["regions"].items():
    print(f"  {r:11s} off-support {100 * v['share_off_support']:5.1f}%  predicted in-support {v['predicted_gap_in_support']:+.3f} "
          f"CI fixed {[round(x, 3) for x in v['ci95_surface_fixed']]} refit {[round(x, 3) for x in v['ci95_surface_refit']]}  "
          f"all tiles {v['predicted_gap_all_tiles']:+.3f}  actual {v['actual_gap']:+.3f}  "
          f"actual in-support {v['actual_gap_in_support']:+.3f} {[round(x, 3) for x in v['actual_gap_in_support_ci95']]}")
print("frame-matched:", out["framematch"]["n_matched"], "tiles, tau", round(tau_m, 2),
      {r: (round(100 * v["share_in_support"], 1), round(v["predicted_gap_in_support"], 3), round(v["actual_gap"], 3))
       for r, v in out["framematch"]["regions"].items()})
