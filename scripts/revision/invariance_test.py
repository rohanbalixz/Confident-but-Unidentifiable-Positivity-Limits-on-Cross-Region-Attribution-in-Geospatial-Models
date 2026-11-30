"""A direct, cross-fitted check of Y _||_ R | Z on the common support.

Pooled sample: all CONUS reference tiles + the target tiles inside the primary support
(1-NN distance <= p95 of CONUS leave-one-out distances; the box support is a sensitivity).
  model A: HGB on Z            model B: HGB on Z + region indicators
Cross-fitting: 5 folds whose units are CONUS spatial blocks and target cities (a whole city is
always held out together), 10 random fold assignments. Reported per target region:
  * mean out-of-fold residual of model A (the region effect left after conditioning on Z);
  * Delta = MSE_A - MSE_B on that region's held-out tiles (> 0: region carries predictive
    information about performance beyond Z, out of sample and out of city);
with city-cluster bootstrap 95% CIs, and the CONUS out-of-fold residual as the benchmark (~0).
Writes results/metrics/revision/invariance_test.json.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from common import HGB, TGT, box_mask, ci, cluster_boot_idx, dump, load_all, loo_nn_dist, nn_dist

rng = np.random.default_rng(88)
REPS, B = 10, 2000
data = load_all()
c = data["conus"]
tau = np.percentile(loo_nn_dist(c["Z"], c["group"]), 95)


def build(support):
    Z, y, reg, unit = [c["Z"]], [c["cnn_fom"]], [np.full(len(c["Z"]), "conus")], [np.array([f"b{b}" for b in c["block"]])]
    for r in TGT:
        d = data[r]
        m = support(d["Z"])
        Z.append(d["Z"][m]); y.append(d["cnn_fom"][m]); reg.append(np.full(m.sum(), r)); unit.append(d["city"][m])
    return np.vstack(Z), np.concatenate(y), np.concatenate(reg), np.concatenate(unit)


def run(name, support):
    Z, y, reg, unit = build(support)
    onehot = np.stack([(reg == r).astype(float) for r in TGT], axis=1)
    resA = np.zeros((REPS, len(y)))
    lossdiff = np.zeros((REPS, len(y)))
    for rep in range(REPS):
        u = np.unique(unit)
        fold_of = dict(zip(np.random.default_rng(rep).permutation(u), np.arange(len(u)) % 5))
        f = np.array([fold_of[x] for x in unit])
        pa, pb = np.empty_like(y), np.empty_like(y)
        for q in range(5):
            tr, te = f != q, f == q
            pa[te] = HistGradientBoostingRegressor(random_state=0, **HGB).fit(Z[tr], y[tr]).predict(Z[te])
            Xb = np.hstack([Z, onehot])
            pb[te] = HistGradientBoostingRegressor(random_state=0, **HGB).fit(Xb[tr], y[tr]).predict(Xb[te])
        resA[rep] = y - pa
        lossdiff[rep] = (y - pa) ** 2 - (y - pb) ** 2
    rA, ld = resA.mean(0), lossdiff.mean(0)
    rec = {"n_conus": int((reg == "conus").sum()), "regions": {}}
    cm = reg == "conus"
    rec["conus_benchmark_mean_residual"] = float(rA[cm].mean())
    for r in TGT:
        m = reg == r
        if m.sum() < 3:
            rec["regions"][r] = {"n_in_support": int(m.sum()), "note": "too few in-support tiles"}
            continue
        uu = unit[m]
        bres = [rA[m][cluster_boot_idx(uu, rng)].mean() for _ in range(B)]
        bld = [ld[m][cluster_boot_idx(uu, rng)].mean() for _ in range(B)]
        rec["regions"][r] = {"n_in_support": int(m.sum()), "n_cities": int(len(np.unique(uu))),
                             "mean_residual_given_Z": float(rA[m].mean()), "mean_residual_ci95": ci(bres),
                             "delta_mse_region_info": float(ld[m].mean()), "delta_mse_ci95": ci(bld),
                             "mse_A": float((resA[:, m] ** 2).mean())}
    return rec


out = {"description": __doc__.strip().splitlines()[0], "tau_p95": float(tau), "reps": REPS,
       "nn_p95_support": run("nn_p95", lambda Zt: nn_dist(c["Z"], Zt)[0] <= tau),
       "box_2.5_support": run("box", lambda Zt: box_mask(c["Z"], Zt, 2.5))}
dump(out, "invariance_test.json")
for k in ("nn_p95_support", "box_2.5_support"):
    print(k, "CONUS benchmark residual:", round(out[k]["conus_benchmark_mean_residual"], 4))
    for r, v in out[k]["regions"].items():
        if "mean_residual_given_Z" in v:
            print(f"   {r:11s} n={v['n_in_support']:3d} ({v['n_cities']} cities)  residual|Z = {v['mean_residual_given_Z']:+.3f} "
                  f"{[round(x, 3) for x in v['mean_residual_ci95']]}   dMSE = {v['delta_mse_region_info']:+.4f} "
                  f"{[round(x, 4) for x in v['delta_mse_ci95']]}")
        else:
            print(f"   {r:11s} n={v['n_in_support']}  {v['note']}")
