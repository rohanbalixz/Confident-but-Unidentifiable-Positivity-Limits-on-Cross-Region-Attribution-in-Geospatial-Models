"""Separate model-training tiles from source-evaluation tiles.

The 500 CONUS reference tiles were drawn at random from the full CONUS tile grid. The
upstream models were trained on that grid (target epoch 2015) with every fifth 1280-px block
held out (821 tiles). This script
  1. classifies each reference tile as model-training (in-sample) or held-out;
  2. compares per-tile FoM/MSE on the two subsets for every architecture;
  3. recomputes every cross-region gap against (a) all 500 tiles, (b) the 85 held-out
     reference tiles, (c) all 821 upstream held-out tiles;
  4. checks whether the source surface mu_hat is distorted by in-sample tiles: fit on the
     training subset, predict the held-out subset, compare with the cross-fitted residual;
  5. confirms the deployed CNN/U-Net/ConvLSTM are the upstream seed-42 checkpoints
     (per-tile FoM on shared tiles must match).
Writes results/metrics/revision/point7_split.json.
"""
import json
import os

import numpy as np
from sklearn.model_selection import GroupKFold

from common import EXT, MODELS, TGT, ci, cluster_boot_idx, dump, fit_mu, load_all

rng = np.random.default_rng(20261019)
B = 2000
data = load_all()
c = data["conus"]
ho = c["heldout"]
out = {"n_reference": int(len(ho)), "n_model_training": int((~ho).sum()), "n_heldout": int(ho.sum()),
       "rule": "upstream split: 1280-px blocks, block_id % 5 == 0 held out; target epoch 2015"}

# ---- 5. identity of the deployed checkpoints
up = json.load(open(os.path.join(EXT, "upstream_heldout_pertile_fom.json")))
val = [tuple(t) for t in json.load(open(os.path.join(EXT, "val_tile_indices.json")))]
pos = {t: k for k, t in enumerate(val)}
match = {}
for m in ["cnn", "unet", "convlstm"]:
    arr = np.array(up["per_tile_fom_arrays"][f"{m}_seed42"])
    k = [pos[(int(a), int(b))] for a, b in zip(c["i"][ho], c["j"][ho])]
    diff = np.abs(arr[k] - c[f"{m}_fom"][ho])
    match[m] = {"n_shared_tiles": int(len(k)), "max_abs_diff": float(np.nanmax(diff)),
                "identical": bool(np.nanmax(diff) < 1e-6)}
out["deployed_equals_upstream_seed42"] = match
out["upstream_heldout_821_mean_fom"] = up["per_tile_mean_fom"]
out["upstream_heldout_821_ci95"] = up["bootstrap_ci_95"]

# ---- 2. in-sample vs held-out performance, overlap-group bootstrap
perf = {}
for m in MODELS:
    for met in ("fom", "mse"):
        y = c[f"{m}_{met}"]
        tr, hv = y[~ho], y[ho]
        gtr, ghv = c["group"][~ho], c["group"][ho]
        diffs = []
        for _ in range(B):
            a = tr[cluster_boot_idx(gtr, rng)]
            b = hv[cluster_boot_idx(ghv, rng)]
            diffs.append(np.nanmean(b) - np.nanmean(a))
        perf[f"{m}_{met}"] = {"in_sample": float(np.nanmean(tr)), "heldout": float(np.nanmean(hv)),
                              "all_500": float(np.nanmean(y)),
                              "heldout_minus_in_sample": float(np.nanmean(hv) - np.nanmean(tr)),
                              "diff_ci95": ci(diffs)}
out["performance_by_split"] = perf

# ---- 3. gaps against three references
gaps = {}
for m in MODELS:
    yref_all = np.nanmean(c[f"{m}_fom"])
    yref_ho = np.nanmean(c[f"{m}_fom"][ho])
    yref_821 = up["per_tile_mean_fom"].get(f"{m}_seed42")
    gaps[m] = {}
    for r in TGT:
        t = np.nanmean(data[r][f"{m}_fom"])
        gaps[m][r] = {"target_fom": float(t), "gap_vs_all500": float(t - yref_all),
                      "gap_vs_heldout85": float(t - yref_ho),
                      "gap_vs_heldout821": (float(t - yref_821) if yref_821 is not None else None)}
out["gaps"] = gaps

# ---- 4. is mu_hat distorted by in-sample tiles?
Z, y = c["Z"], c["cnn_fom"]
res_ho, res_cf = [], []
for s in range(10):
    mu = fit_mu(Z[~ho], y[~ho], s)
    res_ho.append(float(np.mean(y[ho] - mu.predict(Z[ho]))))
    cf = np.empty((~ho).sum())
    Ztr, ytr, gtr = Z[~ho], y[~ho], c["block"][~ho]
    for a, b in GroupKFold(5).split(Ztr, ytr, gtr):
        cf[b] = ytr[b] - fit_mu(Ztr[a], ytr[a], s).predict(Ztr[b])
    res_cf.append(float(cf.mean()))
out["mu_hat_check"] = {
    "description": "mu_hat fit on the 415 model-training tiles; mean residual on the 85 held-out tiles "
                   "vs the spatial-block cross-fitted mean residual within the training tiles (10 seeds)",
    "heldout_mean_residual": float(np.mean(res_ho)), "heldout_mean_residual_sd_over_seeds": float(np.std(res_ho)),
    "crossfit_training_mean_residual": float(np.mean(res_cf))}
# ---- 6. the design with an independent source sample: surfaces fitted on the 85 held-out
#         tiles only, source level = held-out mean, prediction on in-support target tiles
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from common import loo_nn_dist, nn_dist
tau = np.percentile(loo_nn_dist(Z, c["group"]), 95)
Zh, yh, bh = Z[ho], y[ho], c["block"][ho]
learners = {"gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=400, max_depth=3, learning_rate=0.05, min_samples_leaf=5),
            "random_forest": lambda: RandomForestRegressor(n_estimators=400, min_samples_leaf=3, random_state=0, n_jobs=1),
            "ridge_linear": lambda: RidgeCV(alphas=np.logspace(-3, 3, 13))}
hos = {"n_heldout_tiles": int(ho.sum()), "n_heldout_blocks": int(len(np.unique(bh))), "learners": {}}
for name, make in learners.items():
    cv = np.empty_like(yh)
    for a, b in GroupKFold(5).split(Zh, yh, bh):
        cv[b] = make().fit(Zh[a], yh[a]).predict(Zh[b])
    m = make().fit(Zh, yh)
    hg = {}
    for r in TGT:
        ins = nn_dist(Z, data[r]["Z"])[0] <= tau
        hg[r] = {"predicted_gap_in_support": float(m.predict(data[r]["Z"][ins]).mean() - yh.mean()),
                   "actual_gap_vs_heldout": float(data[r]["cnn_fom"].mean() - yh.mean())}
    hos["learners"][name] = {"block_cv_r2": float(r2_score(yh, cv)), "gaps": hg,
                             "wrong_sign_regions": int(sum(g["predicted_gap_in_support"] > 0 > g["actual_gap_vs_heldout"] for g in hg.values()))}
out["heldout_only_surface"] = hos
# ---- 7. is the source surface the same on model-training and held-out tiles, not only in the mean?
#      (a) cross-fitted test: does a held-out indicator predict FoM beyond Z? Folds are whole spatial
#          blocks; intervals resample the 15 held-out blocks.
#      (b) calibration: held-out FoM regressed on the surface fitted to the training tiles alone
#          (slope 1 and intercept 0 if the two surfaces agree).
#      Own generator, so every value above is unchanged.
rng_s = np.random.default_rng(7)
blk = c["block"]
XH = np.hstack([Z, ho.astype(float)[:, None]])
resA, lossd = np.zeros((10, len(y))), np.zeros((10, len(y)))
for rep in range(10):
    ub = np.unique(blk)
    fold_of = dict(zip(np.random.default_rng(rep).permutation(ub), np.arange(len(ub)) % 5))
    f = np.array([fold_of[b] for b in blk])
    pa, pb = np.empty_like(y), np.empty_like(y)
    for q in range(5):
        tr, te = f != q, f == q
        pa[te] = fit_mu(Z[tr], y[tr]).predict(Z[te])
        pb[te] = fit_mu(XH[tr], y[tr]).predict(XH[te])
    resA[rep], lossd[rep] = y - pa, (y - pa) ** 2 - (y - pb) ** 2
rA, ldm, hb = resA.mean(0), lossd.mean(0), blk[ho]
m_tr = fit_mu(Z[~ho], y[~ho])
ph, yh_ = m_tr.predict(Z[ho]), y[ho]


def calib(idx):
    s, i = np.polyfit(ph[idx], yh_[idx], 1)
    return float(s), float(i)


slope, icpt = calib(np.arange(ho.sum()))
bsl, bic, bres, bld = [], [], [], []
for _ in range(2000):
    ib = cluster_boot_idx(hb, rng_s)
    s, i = calib(ib)
    bsl.append(s); bic.append(i)
    bres.append(rA[ho][ib].mean()); bld.append(ldm[ho][ib].mean())
terc = np.quantile(ph, [1 / 3, 2 / 3])
grp = np.digitize(ph, terc)
out["surface_stability_training_vs_heldout"] = {
    "n_training": int((~ho).sum()), "n_heldout": int(ho.sum()), "n_heldout_blocks": int(len(np.unique(hb))),
    "crossfit_heldout_mean_residual": float(rA[ho].mean()), "crossfit_heldout_mean_residual_ci95": ci(bres),
    "crossfit_training_mean_residual": float(rA[~ho].mean()),
    "delta_mse_heldout_indicator": float(ldm[ho].mean()), "delta_mse_heldout_indicator_ci95": ci(bld),
    "calibration_slope": slope, "calibration_slope_ci95": ci(bsl),
    "calibration_intercept": icpt, "calibration_intercept_ci95": ci(bic),
    "heldout_residual_by_prediction_tercile": [float((yh_ - ph)[grp == k].mean()) for k in range(3)],
    # benchmark: the same calibration on the training tiles' own spatially cross-fitted predictions,
    # i.e. what out-of-sample prediction from the same population gives
    "crossfit_training_calibration_slope": float(np.polyfit((y - rA)[~ho], y[~ho], 1)[0]),
    "crossfit_training_calibration_intercept": float(np.polyfit((y - rA)[~ho], y[~ho], 1)[1])}

dump(out, "point7_split.json")

print(f"reference: {out['n_model_training']} model-training + {out['n_heldout']} held-out tiles")
print("deployed == upstream seed42:", {m: v["identical"] for m, v in match.items()})
for m in ["cnn", "unet", "convlstm"]:
    p = perf[f"{m}_fom"]
    print(f"{m:9s} FoM in-sample {p['in_sample']:.3f}  held-out {p['heldout']:.3f}  "
          f"diff {p['heldout_minus_in_sample']:+.3f} CI{[round(v, 3) for v in p['diff_ci95']]}  "
          f"upstream-821 {up['per_tile_mean_fom'][m + '_seed42']:.3f}")
print("CNN gaps (all500 | held-out85 | held-out821):",
      {r: [round(gaps['cnn'][r][k], 3) for k in ('gap_vs_all500', 'gap_vs_heldout85', 'gap_vs_heldout821')] for r in TGT})
print("surface stability:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["surface_stability_training_vs_heldout"].items()})
print("mu_hat check:", {k: round(v, 4) for k, v in out["mu_hat_check"].items() if isinstance(v, float)})
