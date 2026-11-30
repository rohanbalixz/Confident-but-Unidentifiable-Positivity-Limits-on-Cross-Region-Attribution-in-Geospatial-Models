"""Supporting analyses: performance levels, MSE ratios, covariate drivers, learners and architectures.

  1. absolute source/target FoM and MSE for all five architectures (are the non-degrading
     'controls' functional on the source?);
  2. relative MSE degradation (target / held-out CONUS), city-cluster bootstrap CIs;
     the same for a scale-free error, RMSE over the mean reference built-up fraction;
  3. which covariates push the source surface's prediction up: partial-dependence slope of
     every covariate on the CONUS surface x the region's standardised mean shift;
  4. learner robustness of the wrong-sign prediction on the common support (HGB, random
     forest, ridge), each with spatial-block cross-validated R^2;
Writes results/metrics/revision/mechanisms.json.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import partial_dependence
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

from common import COVARS, MODELS, TGT, ci, cluster_boot_idx, dump, fit_mu, load_all, loo_nn_dist, nn_dist

rng = np.random.default_rng(5)
B = 2000
data = load_all()
c = data["conus"]
ho = c["heldout"]
out = {"description": __doc__.strip().splitlines()[0]}

# ---- 1. absolute levels
lev = {}
for m in MODELS:
    lev[m] = {"conus_all500": {"fom": float(np.nanmean(c[f"{m}_fom"])), "mse": float(np.nanmean(c[f"{m}_mse"]))},
              "conus_heldout85": {"fom": float(np.nanmean(c[f"{m}_fom"][ho])), "mse": float(np.nanmean(c[f"{m}_mse"][ho]))}}
    for r in TGT:
        lev[m][r] = {"fom": float(np.nanmean(data[r][f"{m}_fom"])), "mse": float(np.nanmean(data[r][f"{m}_mse"]))}
out["absolute_levels"] = lev

# ---- 2. relative MSE degradation vs held-out CONUS
rel = {}
for m in ["cnn", "unet", "convlstm"]:
    base = c[f"{m}_mse"][ho]
    rel[m] = {}
    for r in TGT:
        t = data[r][f"{m}_mse"]
        bs = [np.nanmean(t[cluster_boot_idx(data[r]["city"], rng)]) /
              np.nanmean(base[cluster_boot_idx(c["group"][ho], rng)]) for _ in range(B)]
        rel[m][r] = {"ratio": float(np.nanmean(t) / np.nanmean(base)), "ci95": ci(bs)}
out["mse_ratio_target_over_heldout_conus"] = rel

# ---- 3. drivers of the positive prediction
Zc, yc = c["Z"], c["cnn_fom"]
mu = fit_mu(Zc, yc)
drivers = {}
for j, cov in enumerate(COVARS):
    pdr = partial_dependence(mu, Zc, [j], grid_resolution=20)
    slope = float(np.polyfit(pdr["grid_values"][0], pdr["average"][0], 1)[0])
    shifts = {r: float(data[r]["Z"][:, j].mean()) for r in TGT}
    drivers[cov] = {"pd_slope_per_sd": slope, "mean_shift_sd": shifts,
                    "pd_slope_x_shift": {r: slope * s for r, s in shifts.items()}}
out["drivers"] = drivers

# ---- 4. learner robustness on the common support, spatial-block CV
tau = np.percentile(loo_nn_dist(Zc, c["group"]), 95)
blocks = c["block"]
ub = np.unique(blocks)
fold_of = dict(zip(np.random.default_rng(0).permutation(ub), np.arange(len(ub)) % 5))
fold = np.array([fold_of[b] for b in blocks])
learners = {"gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=400, max_depth=3, learning_rate=0.05),
            "random_forest": lambda: RandomForestRegressor(n_estimators=400, max_depth=8, random_state=0, n_jobs=1),  # single thread: byte-reproducible
            "ridge_linear": lambda: RidgeCV(alphas=np.logspace(-3, 3, 13))}
lrn = {}
for name, make in learners.items():
    pred = np.empty_like(yc)
    for q in range(5):
        tr, te = fold != q, fold == q
        pred[te] = make().fit(Zc[tr], yc[tr]).predict(Zc[te])
    full = make().fit(Zc, yc)
    ref = full.predict(Zc).mean()
    g = {}
    for r in TGT:
        Zt = data[r]["Z"]
        ins = nn_dist(Zc, Zt)[0] <= tau
        p = full.predict(Zt)
        g[r] = {"predicted_gap_in_support": float(p[ins].mean() - ref), "predicted_gap_all": float(p.mean() - ref),
                "actual_gap": float(data[r]["cnn_fom"].mean() - yc.mean())}
    lrn[name] = {"spatial_block_cv_r2": float(r2_score(yc, pred)), "gaps": g,
                 "wrong_sign_regions_in_support": int(sum(v["predicted_gap_in_support"] > 0 > v["actual_gap"] for v in g.values()))}
out["learners_on_common_support"] = lrn
# wrong-sign check on the common support for every architecture (HGB surface per model)
arch = {}
for m in MODELS:
    yy = c[f"{m}_fom"]
    ok = np.isfinite(yy)
    fm = fit_mu(Zc[ok], yy[ok])
    pred = np.empty(ok.sum())
    for q in range(5):
        tr, te = fold[ok] != q, fold[ok] == q
        pred[te] = fit_mu(Zc[ok][tr], yy[ok][tr]).predict(Zc[ok][te])
    ref = fm.predict(Zc[ok]).mean()
    g = {}
    for r in TGT:
        Zt = data[r]["Z"]
        ins = nn_dist(Zc, Zt)[0] <= tau
        g[r] = {"predicted_gap_in_support": float(fm.predict(Zt[ins]).mean() - ref),
                "actual_gap": float(np.nanmean(data[r][f"{m}_fom"]) - np.nanmean(yy))}
    arch[m] = {"spatial_block_cv_r2": float(r2_score(yy[ok], pred)), "gaps": g,
               "degrades_in_all_regions": bool(all(v["actual_gap"] < 0 for v in g.values())),
               "wrong_sign_regions_in_support": int(sum(v["predicted_gap_in_support"] > 0 > v["actual_gap"] for v in g.values()))}
out["architectures_on_common_support"] = arch
# collinearity of the two terrain covariates that dominated the old linear attribution
cc = np.corrcoef(Zc[:, COVARS.index("slope_mean")], Zc[:, COVARS.index("tri")])[0, 1]
out["corr_slope_mean_tri_conus"] = float(cc)

# ---- scale-free error: RMSE over the mean reference built-up fraction, targets vs held-out CONUS
# (raw MSE grows with the amount of built-up land, which is larger in the dense target cities);
# its bootstrap has its own generator, so every value above is unchanged
import glob, json, os
from common import DATA
gt = {}
for f in glob.glob(os.path.join(DATA, "*", "*", "eval_metrics.json")):
    for rec in json.load(open(f)):
        gt[rec["tile_id"]] = rec["gt_mean"]
rng_n = np.random.default_rng(55)


def nrmse(mse, g):
    ok = np.isfinite(mse)
    return float(np.sqrt(np.mean(mse[ok])) / np.mean(g[ok]))


nrel = {}
for m in ["cnn", "unet", "convlstm"]:
    bm, bg = c[f"{m}_mse"][ho], np.array([gt[t] for t in c["tile_id"][ho]])
    nrel[m] = {"heldout_conus_nrmse": nrmse(bm, bg)}
    for r in TGT:
        tm, tg = data[r][f"{m}_mse"], np.array([gt[t] for t in data[r]["tile_id"]])
        bs = []
        for _ in range(B):
            it, ib = cluster_boot_idx(data[r]["city"], rng_n), cluster_boot_idx(c["group"][ho], rng_n)
            bs.append(nrmse(tm[it], tg[it]) / nrmse(bm[ib], bg[ib]))
        nrel[m][r] = {"nrmse": nrmse(tm, tg), "ratio": nrmse(tm, tg) / nrmse(bm, bg), "ci95": ci(bs)}
out["nrmse_ratio_target_over_heldout_conus"] = nrel

dump(out, "mechanisms.json")

print("absolute FoM / MSE (CONUS held-out | Andes ... East Asia):")
for m in MODELS:
    print(f"  {m:11s} FoM {lev[m]['conus_heldout85']['fom']:.3f} | " + " ".join(f"{lev[m][r]['fom']:.3f}" for r in TGT)
          + f"   MSE {lev[m]['conus_heldout85']['mse']:.5f} | " + " ".join(f"{lev[m][r]['mse']:.5f}" for r in TGT))
print("MSE ratio target/held-out CONUS:", {m: {r: round(v['ratio'], 1) for r, v in d.items()} for m, d in rel.items()})
top = sorted(COVARS, key=lambda k: -max(drivers[k]["pd_slope_x_shift"].values()))[:4]
print("largest positive pd_slope x shift:", {k: {r: round(v, 3) for r, v in drivers[k]['pd_slope_x_shift'].items()} for k in top})
print("road_density:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in drivers['road_density'].items() if k == 'pd_slope_per_sd'})
for n, v in lrn.items():
    print(f"  {n:18s} spatial-CV R2={v['spatial_block_cv_r2']:.3f} wrong-sign in support {v['wrong_sign_regions_in_support']}/4 ",
          {r: round(g['predicted_gap_in_support'], 3) for r, g in v['gaps'].items()})
print("corr(slope_mean, tri) =", round(cc, 3))
