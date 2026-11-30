"""Sensitivity of the positivity diagnostic to the support estimator.

Nine estimators of the empirical source support in the standardised 12-D covariate space:
  box(trim)   all 12 covariates inside the [trim, 100-trim] percentile box of CONUS
              (trim = 1, 2.5 [primary], 5)
  nn(q)       1-NN distance to the CONUS cloud <= q-th percentile of CONUS leave-one-out 1-NN
              distances, excluding footprint-overlapping neighbours (q = 95, 99)
  maha(p)     inside the chi-square_p Mahalanobis ellipsoid of CONUS (p = 0.95, 0.99)
  kde(q)      Gaussian-kernel density at least the level holding q% of held-out reference
              density (leave-one-out, overlapping neighbours excluded; q = 95, 99)
For each: held-out CONUS calibration (20 splits that keep overlapping tiles together; the
support is estimated on one half and evaluated on the other), the target-region in-support
share with a city-cluster bootstrap CI, the Andes-to-held-out ratio, and how many cities and
distinct (non-overlapping) footprint groups the in-support Andes tiles come from.
Writes results/metrics/revision/support_sensitivity.json.
"""
import numpy as np

from common import AXES, COVARS, TGT, box_mask, ci, cluster_boot_idx, dump, load_all, loo_nn_dist, maha_mask, nn_dist

rng = np.random.default_rng(7)
B = 2000
data = load_all()
c = data["conus"]
Zc, gc = c["Z"], c["group"]


def nn_mask(ref, tst, q, ref_groups):
    tau = np.percentile(loo_nn_dist(ref, ref_groups), q)
    return nn_dist(ref, tst)[0] <= tau


def kde_mask(ref, tst, q, ref_groups):
    """Density-based support: Gaussian kernel density of the reference (Scott's-rule bandwidth,
    full covariance); a point is in support if its density is at least the (100-q)th percentile
    of leave-one-out reference densities, excluding footprint-overlapping neighbours, so the
    level set holds about q% of same-distribution data."""
    n, d = ref.shape
    H = np.cov(ref, rowvar=False) * n ** (-2.0 / (d + 4))
    Hi = np.linalg.pinv(H)

    def kern(A, B):
        diff = A[:, None, :] - B[None, :, :]
        return np.exp(-0.5 * np.einsum("ijk,kl,ijl->ij", diff, Hi, diff))

    Kr = kern(ref, ref)
    same = ref_groups[:, None] == ref_groups[None, :]
    loo = np.where(same, 0.0, Kr).sum(1) / np.maximum((~same).sum(1), 1)
    thr = np.percentile(loo, 100 - q)
    return kern(tst, ref).mean(1) >= thr


DEFS = {"box_1": lambda R, T, g: box_mask(R, T, 1.0),
        "box_2.5 (primary)": lambda R, T, g: box_mask(R, T, 2.5),
        "box_5": lambda R, T, g: box_mask(R, T, 5.0),
        "nn_p95": lambda R, T, g: nn_mask(R, T, 95, g),
        "nn_p99": lambda R, T, g: nn_mask(R, T, 99, g),
        "maha_95": lambda R, T, g: maha_mask(R, T, 0.95),
        "maha_99": lambda R, T, g: maha_mask(R, T, 0.99),
        "kde_95": lambda R, T, g: kde_mask(R, T, 95, g),
        "kde_99": lambda R, T, g: kde_mask(R, T, 99, g)}


def group_halves(seed):
    u = np.random.default_rng(seed).permutation(np.unique(gc))
    A, n = [], 0
    for g in u:
        if n >= len(gc) / 2:
            break
        A.append(g)
        n += (gc == g).sum()
    a = np.isin(gc, A)
    return np.flatnonzero(a), np.flatnonzero(~a)


out = {"description": __doc__.strip().splitlines()[0], "definitions": {}}
for name, f in DEFS.items():
    held = []
    for s in range(20):
        a, b = group_halves(s)
        held.append(float(f(Zc[a], Zc[b], gc[a]).mean()))
    rec = {"heldout_conus_mean": float(np.mean(held)), "heldout_conus_sd": float(np.std(held)), "regions": {}}
    for r in TGT:
        d = data[r]
        m = f(Zc, d["Z"], gc)
        boots = [m[cluster_boot_idx(d["city"], rng)].mean() for _ in range(B)]
        rec["regions"][r] = {"share": float(m.mean()), "ci95_city_cluster": ci(boots), "n_in": int(m.sum()),
                             "n_tiles": int(len(m)), "n_cities_in": int(len(np.unique(d["city"][m]))),
                             "n_distinct_footprint_groups_in": int(len(np.unique(d["group"][m]))),
                             "ratio_to_heldout": float(m.mean() / np.mean(held))}
    rec["andes_lowest_ratio"] = min(rec["regions"], key=lambda r: rec["regions"][r]["ratio_to_heldout"]) == "andes"
    out["definitions"][name] = rec

# per-axis box overlap (primary trim)
idx = {ax: [COVARS.index(v) for v in cols] for ax, cols in AXES.items()}
out["per_axis_box_2.5"] = {}
for ax, cols in idx.items():
    held = []
    for s in range(20):
        a, b = group_halves(s)
        held.append(float(box_mask(Zc[a][:, cols], Zc[b][:, cols]).mean()))
    out["per_axis_box_2.5"][ax] = {"heldout_conus_mean": float(np.mean(held)),
                                   **{r: float(box_mask(Zc[:, cols], data[r]["Z"][:, cols]).mean()) for r in TGT}}
out["andes_lowest_under_every_definition"] = all(v["andes_lowest_ratio"] for v in out["definitions"].values())
dump(out, "support_sensitivity.json")

print(f"{'definition':18s} {'held-out':>10s} " + " ".join(f"{r:>18s}" for r in TGT))
for name, rec in out["definitions"].items():
    cells = " ".join(f"{100 * v['share']:5.1f} [{100 * v['ci95_city_cluster'][0]:4.1f},{100 * v['ci95_city_cluster'][1]:4.1f}]"
                     for v in rec["regions"].values())
    print(f"{name:18s} {100 * rec['heldout_conus_mean']:6.1f}±{100 * rec['heldout_conus_sd']:3.1f} {cells}")
print("Andes lowest relative to held-out under every definition:", out["andes_lowest_under_every_definition"])
print("Andes in-support provenance (cities / distinct footprint groups):",
      {n: (v["regions"]["andes"]["n_in"], v["regions"]["andes"]["n_cities_in"], v["regions"]["andes"]["n_distinct_footprint_groups_in"])
       for n, v in out["definitions"].items()})
print("per-axis box:", {ax: {k: round(v, 3) for k, v in d.items()} for ax, d in out["per_axis_box_2.5"].items()})
