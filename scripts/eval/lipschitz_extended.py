"""Extended Lipschitz/partial-id analyses on top of `lipschitz_bound.py`.

Writes four receipts (all into `results/metrics/`):

  - `local_lipschitz.json`       per-region mean(L_local * d) bound and the
                                 (incorrect) mean(L)*mean(d) bound, side by
                                 side; the correct one is flagged.
  - `slope_bounded_partial_id.json` K_local distribution + slope-bounded
                                 bound E[L_local*d] + (K/2)*E[d^2] per region.
  - `lipschitz_bootstrap.json`   cluster-bootstrap by city on the corrected
                                 mean(L_local * d) bound; reports coverage
                                 probability + 95% CI per region.
  - `ot_bound.json`              global-L * W1(P_S, P_T) Wasserstein bound.

Uses the same per-tile load + 12-D standardized covariate space as
`scripts.eval.lipschitz_bound`. Run as:

    python -m scripts.eval.lipschitz_extended
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.eval.lipschitz_bound import (
    COVARS,
    DEFAULT_REGIONS,
    _load_region,
    empirical_lipschitz,
)

REPO = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
#                              core utilities                                  #
# --------------------------------------------------------------------------- #


def _load_all(processed_root: Path, model: str = "cnn"):
    """Returns (per-region dict {city: {Z, Y}}, conus {Z, Y}, conus mean FoM)."""
    conus_rows = _load_region("conus", processed_root, model)
    if not conus_rows:
        raise SystemExit("no CONUS records found")
    conus_Z = np.array([r[0] for r in conus_rows], dtype=float)
    conus_Y = np.array([r[1] for r in conus_rows], dtype=float)

    per_region: dict[str, dict[str, dict]] = {}
    for region in DEFAULT_REGIONS:
        rows = _load_region(region, processed_root, model)
        cities: dict[str, list] = {}
        for z, y, c in rows:
            cities.setdefault(c, []).append((z, y))
        if not cities:
            continue
        per_region[region] = {
            city: {
                "Z": np.array([t[0] for t in vs], dtype=float),
                "Y": np.array([t[1] for t in vs], dtype=float),
            }
            for city, vs in cities.items()
        }
    return per_region, conus_Z, conus_Y, float(conus_Y.mean())


def _local_lipschitz_per_target(
    Z_tgt: np.ndarray,
    Z_src_std: np.ndarray,
    Y_src: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    k: int,
    percentile: int = 90,
) -> np.ndarray:
    """Return L_local(z) for each target tile: q-th percentile of
    |Y_i - Y_j|/||Z_i - Z_j|| over the k source neighbors of z.
    """
    Zt_std = (Z_tgt - mu) / sd
    nn = NearestNeighbors(n_neighbors=k).fit(Z_src_std)
    _, idx = nn.kneighbors(Zt_std)
    out = np.zeros(len(Z_tgt))
    for i, row in enumerate(idx):
        zs = Z_src_std[row]
        ys = Y_src[row]
        # pairwise within the k neighbors
        K = len(zs)
        di = zs[:, None, :] - zs[None, :, :]
        dz = np.linalg.norm(di, axis=-1)
        dy = np.abs(ys[:, None] - ys[None, :])
        mask = np.triu(np.ones_like(dz, dtype=bool), k=1)
        ratio = dy[mask] / (dz[mask] + 1e-9)
        ratio = ratio[np.isfinite(ratio)]
        out[i] = float(np.percentile(ratio, percentile)) if len(ratio) else 0.0
    return out


def _distance_to_support(
    Z_tgt: np.ndarray,
    Z_src_std: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    """1-NN distance from each target to source support, std_euclidean."""
    Zt_std = (Z_tgt - mu) / sd
    nn = NearestNeighbors(n_neighbors=1).fit(Z_src_std)
    d, _ = nn.kneighbors(Zt_std)
    return d.ravel()


# --------------------------------------------------------------------------- #
#                                  receipts                                    #
# --------------------------------------------------------------------------- #


def write_local_lipschitz(
    per_region, conus_Z, conus_Y, conus_fom, k: int, percentile: int, out_path: Path
):
    mu = conus_Z.mean(axis=0)
    sd = conus_Z.std(axis=0) + 1e-9
    conus_Z_std = (conus_Z - mu) / sd

    out = {
        "description": (
            "Per-region bounds under two formulas: (correct) E[L_local(z)*d(z)] "
            "and (incorrect) mean(L_local)*mean(d). Local-L is k=%d nearest-src "
            "%dth-percentile of |dY|/||dZ||." % (k, percentile)
        ),
        "k": k,
        "percentile": percentile,
        "conus_fom": conus_fom,
        "per_region": {},
    }

    for region, cities in per_region.items():
        Z_tgt = np.concatenate([c["Z"] for c in cities.values()], axis=0)
        L_local = _local_lipschitz_per_target(
            Z_tgt, conus_Z_std, conus_Y, mu, sd, k=k, percentile=percentile
        )
        d_tgt = _distance_to_support(Z_tgt, conus_Z_std, mu, sd)
        Y_tgt = np.concatenate([c["Y"] for c in cities.values()])
        gap = float(Y_tgt.mean() - conus_fom)

        bound_correct = float(np.mean(L_local * d_tgt))
        bound_wrong = float(np.mean(L_local) * np.mean(d_tgt))
        rho_Ld = float(np.corrcoef(L_local, d_tgt)[0, 1])

        out["per_region"][region] = {
            "n_tiles": int(len(Z_tgt)),
            "observed_gap": gap,
            "bound_correct": bound_correct,
            "bound_wrong_meanLmeand": bound_wrong,
            "mean_L_local": float(np.mean(L_local)),
            "mean_d": float(np.mean(d_tgt)),
            "rho_L_d": rho_Ld,
            "excess_correct": abs(gap) - bound_correct,
            "covered_correct": abs(gap) <= bound_correct,
        }
        out["per_region"][region]["correct_formula"] = "E[L_local(z) * d(z)]"

    out_path.write_text(json.dumps(out, indent=2))


def write_slope_bounded(
    per_region, conus_Z, conus_Y, conus_fom, k: int, n_K_pairs: int, seed: int,
    out_path: Path,
):
    """Slope-bounded partial-id bound: E[L*d] + (K/2)*E[d^2]."""
    mu = conus_Z.mean(axis=0)
    sd = conus_Z.std(axis=0) + 1e-9
    conus_Z_std = (conus_Z - mu) / sd

    # 1) Estimate K = Lipschitz constant of L_local, on source side.
    #    For random source pairs, compute |L_local(z_i)-L_local(z_j)|/||z_i-z_j||
    #    Percentiles of this distribution are K candidates.
    L_src = _local_lipschitz_per_target(
        conus_Z, conus_Z_std, conus_Y, mu, sd, k=k, percentile=90
    )
    rng = np.random.default_rng(seed)
    n = len(conus_Z)
    i = rng.integers(0, n, n_K_pairs)
    j = rng.integers(0, n, n_K_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    dz = np.linalg.norm(conus_Z_std[i] - conus_Z_std[j], axis=1)
    dL = np.abs(L_src[i] - L_src[j])
    K_ratio = dL / (dz + 1e-9)
    K_ratio = K_ratio[np.isfinite(K_ratio)]
    K_pct = {int(q): float(np.percentile(K_ratio, q)) for q in (50, 75, 90, 95, 99)}

    out = {
        "description": (
            "Slope-bounded partial-id bound under (A1) ||grad mu*|| <= L_local "
            "and (A2) L_local is K-Lipschitz. Bound = E[L_local(z)*d(z)] + "
            "(K/2)*E[d(z)^2]."
        ),
        "k": k,
        "n_K_pairs": int(len(K_ratio)),
        "K_estimates": {
            "K_90": K_pct[90],
            "K_95": K_pct[95],
        },
        "K_distribution_percentiles": {str(q): v for q, v in K_pct.items()},
        "per_region": {},
    }

    for region, cities in per_region.items():
        Z_tgt = np.concatenate([c["Z"] for c in cities.values()], axis=0)
        Y_tgt = np.concatenate([c["Y"] for c in cities.values()])
        L_local = _local_lipschitz_per_target(
            Z_tgt, conus_Z_std, conus_Y, mu, sd, k=k, percentile=90
        )
        d_tgt = _distance_to_support(Z_tgt, conus_Z_std, mu, sd)
        first_order = float(np.mean(L_local * d_tgt))
        correction_90 = 0.5 * K_pct[90] * float(np.mean(d_tgt ** 2))
        correction_95 = 0.5 * K_pct[95] * float(np.mean(d_tgt ** 2))
        bound_90 = first_order + correction_90
        bound_95 = first_order + correction_95
        gap = float(Y_tgt.mean() - conus_fom)

        out["per_region"][region] = {
            "first_order": first_order,
            "correction_K_90": correction_90,
            "correction_K_95": correction_95,
            "bound_K_90": bound_90,
            "bound_K_95": bound_95,
            "observed_gap": gap,
            "covered_K_90": abs(gap) <= bound_90,
            "covered_K_95": abs(gap) <= bound_95,
            "excess_K_95": abs(gap) - bound_95,
        }

    out_path.write_text(json.dumps(out, indent=2))


def write_cluster_bootstrap(
    per_region, conus_Z, conus_Y, conus_fom, k: int, percentile: int,
    N_boot: int, seed: int, out_path: Path,
):
    """Cluster-bootstrap by city on the corrected mean(L_local * d) bound."""
    mu = conus_Z.mean(axis=0)
    sd = conus_Z.std(axis=0) + 1e-9
    conus_Z_std = (conus_Z - mu) / sd

    out = {
        "description": "cluster-bootstrap by city on the corrected mean(L*d) bound",
        "N_bootstrap": int(N_boot),
        "k": k,
        "percentile": percentile,
        "per_region": {},
    }

    for region, cities in per_region.items():
        names = sorted(cities.keys())
        # Pre-compute per-city L, d, Y arrays so resampling is cheap.
        per_city = {}
        for c in names:
            Z = cities[c]["Z"]
            L = _local_lipschitz_per_target(
                Z, conus_Z_std, conus_Y, mu, sd, k=k, percentile=percentile
            )
            d = _distance_to_support(Z, conus_Z_std, mu, sd)
            per_city[c] = {"L": L, "d": d, "Y": cities[c]["Y"]}

        # Observed gap (using all tiles, all cities).
        Y_all = np.concatenate([per_city[c]["Y"] for c in names])
        observed_gap = float(Y_all.mean() - conus_fom)

        rng = np.random.default_rng(seed)
        bounds = np.zeros(N_boot)
        excesses = np.zeros(N_boot)
        covered = 0
        for b in range(N_boot):
            chosen = rng.choice(names, size=len(names), replace=True)
            L_b = np.concatenate([per_city[c]["L"] for c in chosen])
            d_b = np.concatenate([per_city[c]["d"] for c in chosen])
            Y_b = np.concatenate([per_city[c]["Y"] for c in chosen])
            bound_b = float(np.mean(L_b * d_b))
            gap_b = float(Y_b.mean() - conus_fom)
            bounds[b] = bound_b
            excesses[b] = abs(gap_b) - bound_b
            if abs(gap_b) <= bound_b:
                covered += 1

        ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
        coverage = covered / N_boot
        out["per_region"][region] = {
            "n_cities": int(len(names)),
            "cities": names,
            "observed_gap": observed_gap,
            "coverage_probability": coverage,
            "bound_mean": float(np.mean(bounds)),
            "bound_95ci": ci(bounds),
            "excess_mean": float(np.mean(excesses)),
            "excess_95ci": ci(excesses),
            "claim": "bounded (cluster-bootstrap, %d reps)" % N_boot
                      if coverage >= 0.5 else
                      "NOT bounded (cluster-bootstrap, %d reps)" % N_boot,
        }

    out_path.write_text(json.dumps(out, indent=2))


def write_ot_bound(per_region, conus_Z, conus_Y, conus_fom, out_path: Path,
                   n_src_subsample: int, seed: int):
    """Global-L_90 * W_1(P_S, P_T) Wasserstein bound."""
    try:
        import ot
    except ImportError:
        out_path.write_text(json.dumps(
            {"error": "POT not installed; skipping OT bound"}, indent=2
        ))
        return

    mu = conus_Z.mean(axis=0)
    sd = conus_Z.std(axis=0) + 1e-9
    conus_Z_std = (conus_Z - mu) / sd

    # global L_90 from CONUS pairs (std-euclidean)
    n_cov = conus_Z.shape[1]
    cov = np.eye(n_cov)
    L_pct = empirical_lipschitz(
        conus_Z, conus_Y, mu, sd, cov, "std_euclidean",
        n_pairs=20000, seed=seed,
    )
    L90 = float(L_pct[90])

    rng = np.random.default_rng(seed)
    out = {
        "description": "global-L_90 * W_1(P_S, P_T) on standardized covariates",
        "L90_global": L90,
        "per_region": {},
    }
    # Subsample source to keep W1 tractable.
    if n_src_subsample < len(conus_Z_std):
        idx_s = rng.choice(len(conus_Z_std), size=n_src_subsample, replace=False)
        Z_s = conus_Z_std[idx_s]
    else:
        Z_s = conus_Z_std

    for region, cities in per_region.items():
        Z_tgt = np.concatenate([c["Z"] for c in cities.values()], axis=0)
        Z_t = (Z_tgt - mu) / sd
        # Uniform weights, full W1 with euclidean cost.
        M = ot.dist(Z_s, Z_t, metric="euclidean")
        a = np.ones(len(Z_s)) / len(Z_s)
        b = np.ones(len(Z_t)) / len(Z_t)
        W1 = float(ot.emd2(a, b, M))
        gap = float(np.concatenate([c["Y"] for c in cities.values()]).mean()
                    - conus_fom)
        out["per_region"][region] = {
            "n_tgt_tiles": int(len(Z_t)),
            "W1": W1,
            "L90_W1": L90 * W1,
            "observed_gap": gap,
            "covered": abs(gap) <= L90 * W1,
        }

    out_path.write_text(json.dumps(out, indent=2))


# --------------------------------------------------------------------------- #
#                                    main                                      #
# --------------------------------------------------------------------------- #


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=REPO / "results" / "metrics")
    p.add_argument("--k", type=int, default=15, help="k for local-L kNN.")
    p.add_argument("--percentile", type=int, default=90,
                   help="percentile within k neighbors for L_local.")
    p.add_argument("--N-boot", type=int, default=2000)
    p.add_argument("--K-pairs", type=int, default=20000)
    p.add_argument("--ot-subsample", type=int, default=500,
                   help="source subsample size for W1.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-ot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    processed = (REPO / args.processed) if not args.processed.is_absolute() else args.processed

    per_region, conus_Z, conus_Y, conus_fom = _load_all(processed)
    print(f"loaded CONUS n={len(conus_Z)} mean FoM={conus_fom:.4f}", flush=True)
    for r, cs in per_region.items():
        tiles = sum(len(c["Z"]) for c in cs.values())
        print(f"  {r}: {len(cs)} cities, {tiles} tiles", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)

    print("\n[1/4] local_lipschitz.json ...", flush=True)
    write_local_lipschitz(
        per_region, conus_Z, conus_Y, conus_fom,
        k=args.k, percentile=args.percentile,
        out_path=args.out / "local_lipschitz.json",
    )

    print("[2/4] slope_bounded_partial_id.json ...", flush=True)
    write_slope_bounded(
        per_region, conus_Z, conus_Y, conus_fom,
        k=args.k, n_K_pairs=args.K_pairs, seed=args.seed,
        out_path=args.out / "slope_bounded_partial_id.json",
    )

    print("[3/4] lipschitz_bootstrap.json ...", flush=True)
    write_cluster_bootstrap(
        per_region, conus_Z, conus_Y, conus_fom,
        k=args.k, percentile=args.percentile, N_boot=args.N_boot,
        seed=args.seed,
        out_path=args.out / "lipschitz_bootstrap.json",
    )

    if not args.skip_ot:
        print("[4/4] ot_bound.json ...", flush=True)
        write_ot_bound(
            per_region, conus_Z, conus_Y, conus_fom,
            out_path=args.out / "ot_bound.json",
            n_src_subsample=args.ot_subsample, seed=args.seed,
        )
    else:
        print("[4/4] OT bound skipped (--skip-ot)", flush=True)

    print("done.")


if __name__ == "__main__":
    main()
