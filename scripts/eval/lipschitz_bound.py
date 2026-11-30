"""Lipschitz partial-identification bound on cross-region transfer gap.

Implements the load-bearing computation behind `docs/theorem_sketch.md`:

  1. Estimates empirical Lipschitz percentiles of E[Y|Z] on CONUS from random
     covariate pairs: L_q := q-th percentile of |Y_i - Y_j| / ||Z_i - Z_j||
     with Z standardized by CONUS per-axis mean/std.
  2. Computes mean distance to nearest CONUS support point for each target
     region in standardized covariate space.
  3. Reports per-region critical Lipschitz constant L* := |gap| / E[d] and
     the smallest L percentile at which the bound covers the observed gap
     (Lipschitz-coverage threshold).
  4. Writes a JSON receipt at results/metrics/lipschitz_bound.json.

No single L is privileged; output is sensitivity-aware. See the theorem
sketch for the full statement and caveats.

Run:
    python -m scripts.eval.lipschitz_bound
"""

from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


REPO = Path(__file__).resolve().parents[2]
COVAR_AXES = {
    "terrain":    ["slope_mean", "slope_var", "tri", "elev_mean"],
    "transport":  ["road_density", "intersection_density",
                   "grid_entropy", "osm_completeness"],
    "settlement": ["builtup_frac", "fragmentation", "compactness", "contiguity"],
}
COVARS = [c for axis in COVAR_AXES.values() for c in axis]
PRIMARY_FOM_T = "t=0.01"
DEFAULT_REGIONS = ("andes", "east_asia", "south_asia", "ssa")
DEFAULT_PERCENTILES = (50, 75, 90, 95, 99)
DEFAULT_METRICS = ("std_euclidean", "mahalanobis")


def _load_region(region: str, processed_root: Path, model: str = "cnn"):
    base = processed_root / region
    rows = []
    if not base.is_dir():
        return rows
    for city in sorted(os.listdir(base)):
        cd = base / city
        if not cd.is_dir():
            continue
        try:
            te = {r["tile_id"]: r for r in json.load(open(cd / "terrain.json"))}
            tr = {r["tile_id"]: r for r in json.load(open(cd / "transport.json"))}
            se = {r["tile_id"]: r for r in json.load(open(cd / "settlement.json"))}
            ev = {r["tile_id"]: r for r in json.load(open(cd / "eval_metrics.json"))}
        except FileNotFoundError:
            continue
        for tid in ev:
            if tid not in te or tid not in tr or tid not in se:
                continue
            z = {**te[tid], **tr[tid], **se[tid]}
            if any(z.get(c) is None for c in COVARS):
                continue
            cell = (ev[tid]["models"][model].get("fom") or {}).get(PRIMARY_FOM_T)
            fom = (cell or {}).get("fom")
            if fom is None:
                continue
            rows.append(([float(z[c]) for c in COVARS], float(fom), te[tid]["city"]))
    return rows


def _pairwise_distances(Z, Z_other, metric: str, mu, sd, inv_cov):
    """Compute pairwise distances under a chosen metric.
    metric:
      std_euclidean : || (z - mu)/sd - (z'-mu)/sd ||_2
      mahalanobis   : sqrt((z-z')^T inv_cov_std (z-z'))  in standardized space
    """
    Zs = (Z - mu) / sd
    Zos = (Z_other - mu) / sd
    if metric == "std_euclidean":
        return np.linalg.norm(Zs - Zos, axis=1)
    if metric == "mahalanobis":
        diff = Zs - Zos
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff, inv_cov, diff),
                                   0.0))
    raise ValueError(metric)


def empirical_lipschitz(Z, Y, mu, sd, inv_cov, metric: str, n_pairs: int,
                        seed: int, percentiles=DEFAULT_PERCENTILES):
    """Empirical L_q percentiles of |dY|/d(Z_i, Z_j) under the chosen metric."""
    rng = np.random.default_rng(seed)
    n = len(Z)
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    dy = np.abs(Y[i] - Y[j])
    dz = _pairwise_distances(Z[i], Z[j], metric, mu, sd, inv_cov)
    ratio = dy / (dz + 1e-9)
    ratio = ratio[np.isfinite(ratio)]
    return {int(q): float(np.percentile(ratio, q)) for q in percentiles}


def _mean_distance_to_support(Z_tgt, Z_src, metric: str, mu, sd, inv_cov):
    """E[d(Z, S_S)] estimated as 1-NN distance under the chosen metric."""
    Zs_src = (Z_src - mu) / sd
    Zs_tgt = (Z_tgt - mu) / sd
    if metric == "std_euclidean":
        nbr = NearestNeighbors(n_neighbors=1).fit(Zs_src)
        d, _ = nbr.kneighbors(Zs_tgt)
        return d[:, 0]
    if metric == "mahalanobis":
        # use whitening transform so Euclidean in whitened space = Mahalanobis
        # in standardized space. inv_cov is symmetric PSD; Cholesky of inv_cov
        # gives a whitening transform W with W^T W = inv_cov, then
        # ||W (z - z')||^2 = (z-z')^T inv_cov (z-z') = squared Mahalanobis dist.
        # If inv_cov is not strictly PD (pinv), add tiny ridge then Cholesky.
        ic = inv_cov + 1e-9 * np.eye(inv_cov.shape[0])
        try:
            W = np.linalg.cholesky(ic).T  # upper-tri so that W^T W = ic
        except np.linalg.LinAlgError:
            # fall back via eigendecomp
            vals, vecs = np.linalg.eigh(ic)
            vals = np.maximum(vals, 1e-9)
            W = (vecs * np.sqrt(vals)).T
        Zs_src_w = Zs_src @ W.T
        Zs_tgt_w = Zs_tgt @ W.T
        nbr = NearestNeighbors(n_neighbors=1).fit(Zs_src_w)
        d, _ = nbr.kneighbors(Zs_tgt_w)
        return d[:, 0]
    raise ValueError(metric)


def _decompose(Z_src, Y_src, Z_tgt, Y_tgt, metric: str, n_pairs: int,
               seed: int):
    """Compute (L_percentiles_src, gap, mean_dist, L_star, coverage) for one
    (source, target, metric, axis-or-all) cell."""
    mu, sd = Z_src.mean(0), Z_src.std(0) + 1e-9
    Z_src_std = (Z_src - mu) / sd
    cov_std = np.cov(Z_src_std.T) if Z_src.shape[1] > 1 else np.atleast_2d(
        np.array([[Z_src_std.var() + 1e-9]]))
    inv_cov = np.linalg.pinv(cov_std)
    Lp = empirical_lipschitz(Z_src, Y_src, mu, sd, inv_cov, metric,
                             n_pairs=n_pairs, seed=seed)
    d = _mean_distance_to_support(Z_tgt, Z_src, metric, mu, sd, inv_cov)
    mean_d = float(d.mean())
    gap = float(Y_tgt.mean() - Y_src.mean())
    Lstar = abs(gap) / mean_d if mean_d > 0 else float("nan")
    cov_at = sorted(q for q, L in Lp.items() if L * mean_d >= abs(gap))
    return {
        "L_percentiles_src": Lp,
        "gap": gap,
        "mean_dist": mean_d,
        "L_critical": Lstar,
        "covered_at": (cov_at[0] if cov_at else None),
    }


def main(processed_root: Path, out_path: Path, model: str,
         n_pairs: int, seed: int) -> None:
    conus = _load_region("conus", processed_root, model=model)
    if not conus:
        raise SystemExit(f"no CONUS tiles under {processed_root}/conus")
    Zc_all = np.array([r[0] for r in conus], dtype=np.float64)
    Yc = np.array([r[1] for r in conus], dtype=np.float64)
    ref_mean = float(Yc.mean())

    # Per (region, axis, metric) decomposition.
    axes = [("all_Z", COVARS)] + list(COVAR_AXES.items())
    per_region = {}
    for r in DEFAULT_REGIONS:
        rows = _load_region(r, processed_root, model=model)
        if not rows:
            continue
        Z_all = np.array([x[0] for x in rows], dtype=np.float64)
        Y_t = np.array([x[1] for x in rows], dtype=np.float64)
        per_axis = {}
        for axis_name, covars in axes:
            idx = [COVARS.index(c) for c in covars]
            Zc = Zc_all[:, idx]
            Zt = Z_all[:, idx]
            per_metric = {m: _decompose(Zc, Yc, Zt, Y_t, m, n_pairs, seed)
                          for m in DEFAULT_METRICS}
            per_axis[axis_name] = per_metric
        per_region[r] = {
            "n_tiles": int(len(Y_t)),
            "mean_fom": float(Y_t.mean()),
            "axes": per_axis,
        }

    out = {
        "model": model,
        "metric": "fom_t=0.01",
        "distance_metrics_evaluated": list(DEFAULT_METRICS),
        "axes_evaluated": [a for a, _ in axes],
        "conus_mean_fom": ref_mean,
        "per_region": per_region,
        "interpretation_note": (
            "Per (region, axis, distance metric): L_critical is the smallest "
            "Lipschitz constant under which the observed transfer gap is "
            "consistent with smooth extrapolation from CONUS support. Compare "
            "to L_percentiles_src for a sensitivity-aware reading. "
            "See docs/theorem_sketch.md."
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(out, f, indent=2)

    # Compact print
    print(f"CONUS n={len(Yc)} mean FoM={ref_mean:.3f}\n")
    print(f"{'region':11} {'axis':10} {'metric':14} {'gap':>7} {'E[d]':>6} "
          f"{'L*':>7} {'L50':>7} {'L90':>7} {'L95':>7}  cov_at")
    for r, info in per_region.items():
        for axis_name, _ in axes:
            for m in DEFAULT_METRICS:
                d = info["axes"][axis_name][m]
                Lp = d["L_percentiles_src"]
                cov = (f"L_{d['covered_at']}+"
                       if d["covered_at"] is not None else "not covered")
                print(f"{r:11} {axis_name:10} {m:14} "
                      f"{d['gap']:+7.3f} {d['mean_dist']:6.2f} "
                      f"{d['L_critical']:7.4f} {Lp[50]:7.3f} {Lp[90]:7.3f} "
                      f"{Lp[95]:7.3f}  {cov}")
        print()
    print(f"wrote {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path,
                   default=Path("results/metrics/lipschitz_bound.json"))
    p.add_argument("--model", type=str, default="cnn")
    p.add_argument("--n-pairs", type=int, default=20000)
    p.add_argument("--seed", type=int, default=20260530)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(REPO / args.processed, REPO / args.out,
         args.model, args.n_pairs, args.seed)
