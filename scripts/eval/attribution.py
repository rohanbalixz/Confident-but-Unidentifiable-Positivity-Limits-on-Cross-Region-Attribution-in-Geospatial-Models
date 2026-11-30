"""Stratified mechanism attribution under the SCM identifiability assumption.

Joins the four per-tile JSONs produced by the rest of the pipeline:

  data/processed/{region}/{city}/terrain.json
  data/processed/{region}/{city}/transport.json
  data/processed/{region}/{city}/settlement.json
  data/processed/{region}/{city}/eval_metrics.json

For each (reference, target) region pair and each model it reports:

  * the pooled transfer gap (target - reference) with bootstrap CI;
  * per-axis (terrain / transport / settlement) **multivariate** adjustment:
    a propensity score P(target | Z_axis) is fit on the axis's full covariate
    vector, tiles are restricted to the common-support overlap (positivity),
    and the gap is directly standardized to the reference's propensity strata;
  * the explained share = 1 - standardized_gap / pooled_gap, with bootstrap CI;
  * an all-Z combined adjustment whose residual is the "irreducible mechanism
    gap" Delta_resid (what no measured mechanism explains);
  * a per-stratum Wilcoxon falsifiability test (reported honestly: with 5
    strata its floor is p=0.0625, so it cannot reach 0.05).

Both FoM (primary) and MSE (secondary) are reported.

The reference region defaults to CONUS if CONUS rows are present, else
East Asia (the lowest-shift in-test region) for the pilot. Override with
--reference.

Run:
    python -m scripts.eval.attribution

Outputs:
    results/metrics/attribution.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor


COVAR_AXES = {
    "terrain":    ["slope_mean", "slope_var", "tri", "elev_mean"],
    "transport":  ["road_density", "intersection_density",
                   "grid_entropy", "osm_completeness"],
    "settlement": ["builtup_frac", "fragmentation", "compactness", "contiguity"],
}
ALL_COVARS = [c for axis in COVAR_AXES.values() for c in axis]
PRIMARY_FOM_T = "t=0.01"

N_BINS = 5            # propensity quantile strata
MIN_PER_BIN = 3       # require >=3 tiles in BOTH regions for a usable stratum
N_BOOT = 2000
MIN_OVERLAP = 0.30    # min fraction of target tiles in common support to trust
HIGHER_IS_BETTER = {"fom": True, "mse": False}


# --------------------------------------------------------------------------- #
# Loading / joining
# --------------------------------------------------------------------------- #
def load_city(city_dir: Path) -> List[dict]:
    files = {k: city_dir / f"{k}.json" for k in
             ("terrain", "transport", "settlement", "eval_metrics")}
    if not all(p.exists() for p in files.values()):
        return []
    tables: Dict[str, Dict[str, dict]] = {}
    for k, p in files.items():
        with p.open() as f:
            tables[k] = {r["tile_id"]: r for r in json.load(f)}
    common = set.intersection(*(set(t) for t in tables.values()))
    joined = []
    for tid in sorted(common):
        rec = {"tile_id": tid, "city": tables["terrain"][tid]["city"],
               "region": tables["terrain"][tid]["region"]}
        for k in ("terrain", "transport", "settlement"):
            rec.update({c: tables[k][tid].get(c) for c in COVAR_AXES[k]})
        ev = tables["eval_metrics"][tid]
        rec["n_eval_px"] = ev.get("n_eval_px")
        rec["prev_mean"] = ev.get("prev_mean")   # base rate (pre-prediction)
        for model_name, mout in ev.get("models", {}).items():
            rec[f"{model_name}_mse"] = mout.get("mse")
            fom = mout.get("fom") or {}
            cell = fom.get(PRIMARY_FOM_T)
            rec[f"{model_name}_fom"] = (cell or {}).get("fom") if cell else None
        joined.append(rec)
    return joined


def load_all(processed_root: Path) -> List[dict]:
    rows: List[dict] = []
    for region_dir in sorted(processed_root.iterdir()):
        if not region_dir.is_dir():
            continue
        for city_dir in sorted(region_dir.iterdir()):
            if not city_dir.is_dir():
                continue
            rows.extend(load_city(city_dir))
    return rows


# --------------------------------------------------------------------------- #
# Estimator primitives
# --------------------------------------------------------------------------- #
def _pctile_ci(samples, q=(2.5, 97.5), min_n: int = 20):
    if len(samples) < min_n:
        return None
    a = np.asarray(samples, dtype=float)
    return [float(np.percentile(a, q[0])), float(np.percentile(a, q[1]))]


def _cluster_gap_ci(ref_vals, tgt_vals, tgt_cities, n_boot=N_BOOT, seed=20260525):
    """Pooled-gap CI with a CLUSTER bootstrap on target cities (tiles within a
    city are autocorrelated); reference tiles resampled tile-level (dispersed)."""
    rng = np.random.default_rng(seed)
    nr = len(ref_vals)
    cities = np.unique(tgt_cities)
    city_idx = {c: np.where(tgt_cities == c)[0] for c in cities}
    s = []
    for _ in range(n_boot):
        chosen = rng.choice(cities, size=len(cities), replace=True)
        ti = np.concatenate([city_idx[c] for c in chosen])
        s.append(float(tgt_vals[ti].mean() - ref_vals[rng.integers(0, nr, nr)].mean()))
    return _pctile_ci(s)


def standardized_gap(ref_v, ref_bins, tgt_v, tgt_bins,
                     n_bins=N_BINS, min_per_bin=MIN_PER_BIN, want_per_bin=False):
    """Direct standardization to the reference stratum distribution."""
    ref_counts = np.bincount(ref_bins, minlength=n_bins).astype(float)
    gaps, weights, per_bin, valid = [], [], [], []
    for k in range(n_bins):
        r_in = ref_v[ref_bins == k]
        t_in = tgt_v[tgt_bins == k]
        if len(r_in) >= min_per_bin and len(t_in) >= min_per_bin:
            gap = float(t_in.mean() - r_in.mean())
            gaps.append(gap); weights.append(ref_counts[k]); valid.append(gap)
            if want_per_bin:
                per_bin.append({"bin": k, "n_ref": int(len(r_in)),
                                "n_tgt": int(len(t_in)),
                                "ref_mean": float(r_in.mean()),
                                "tgt_mean": float(t_in.mean()), "gap": gap})
    if not gaps:
        return None, 0, per_bin, valid
    w = np.asarray(weights); w = w / w.sum()
    return float(np.dot(w, np.asarray(gaps))), len(gaps), per_bin, valid


def propensity_strata(ref_Z, tgt_Z, n_bins=N_BINS):
    """Fit P(target | Z) and return propensity-quantile bins (fixed from full
    data) plus the common-support overlap. None if no usable overlap."""
    nref, ntgt = len(ref_Z), len(tgt_Z)
    X = np.vstack([ref_Z, tgt_Z])
    y = np.concatenate([np.zeros(nref), np.ones(ntgt)])
    Xs = StandardScaler().fit_transform(X)
    lr = LogisticRegression(penalty="l2", C=1.0, max_iter=2000)
    lr.fit(Xs, y)
    p = lr.predict_proba(Xs)[:, 1]
    p_ref, p_tgt = p[:nref], p[nref:]
    lo = max(p_ref.min(), p_tgt.min())
    hi = min(p_ref.max(), p_tgt.max())
    if hi <= lo:
        return None
    pooled_in = p[(p >= lo) & (p <= hi)]
    if len(pooled_in) < n_bins:
        return None
    edges = np.quantile(pooled_in, np.linspace(0, 1, n_bins + 1))
    ref_bins = np.clip(np.digitize(p_ref, edges[1:-1]), 0, n_bins - 1)
    tgt_bins = np.clip(np.digitize(p_tgt, edges[1:-1]), 0, n_bins - 1)
    in_ref = (p_ref >= lo) & (p_ref <= hi)
    in_tgt = (p_tgt >= lo) & (p_tgt <= hi)
    return {"ref_bins": ref_bins, "tgt_bins": tgt_bins,
            "in_ref": in_ref, "in_tgt": in_tgt, "support": [float(lo), float(hi)],
            "overlap_frac_ref": float(in_ref.mean()),
            "overlap_frac_tgt": float(in_tgt.mean())}


def axis_attribution(ref_v, tgt_v, ref_Z, tgt_Z, pooled_gap, degenerate,
                     seed, n_boot=N_BOOT):
    """Multivariate propensity-adjusted attribution for one covariate axis."""
    rmask = np.isfinite(ref_Z).all(axis=1) & np.isfinite(ref_v)
    tmask = np.isfinite(tgt_Z).all(axis=1) & np.isfinite(tgt_v)
    rZ, rv = ref_Z[rmask], ref_v[rmask]
    tZ, tv = tgt_Z[tmask], tgt_v[tmask]
    if len(rZ) < N_BINS or len(tZ) < N_BINS:
        return {"status": "insufficient_axis_data",
                "n_ref": int(len(rZ)), "n_tgt": int(len(tZ))}

    ps = propensity_strata(rZ, tZ)
    if ps is None:
        return {"status": "no_common_support", "standardized_gap": None,
                "explained_share": None, "reliable": False}

    in_r, in_t = ps["in_ref"], ps["in_tgt"]
    rv_s, rb_s = rv[in_r], ps["ref_bins"][in_r]
    tv_s, tb_s = tv[in_t], ps["tgt_bins"][in_t]

    std_gap, n_valid, per_bin, valid_gaps = standardized_gap(
        rv_s, rb_s, tv_s, tb_s, want_per_bin=True)

    wilcoxon_p = None
    if len(valid_gaps) >= 5:
        try:
            _, wp = wilcoxon(valid_gaps)
            wilcoxon_p = float(wp)
        except ValueError:
            wilcoxon_p = None

    rng = np.random.default_rng(seed + 1)
    nr, nt = len(rv_s), len(tv_s)
    std_samps, expl_samps = [], []
    for _ in range(n_boot):
        sg, _, _, _ = standardized_gap(
            rv_s[rng.integers(0, nr, nr)], rb_s[rng.integers(0, nr, nr)],
            tv_s[rng.integers(0, nt, nt)], tb_s[rng.integers(0, nt, nt)])
        if sg is None:
            continue
        std_samps.append(sg)
        if pooled_gap != 0:
            expl_samps.append(1.0 - sg / pooled_gap)

    explained = (1.0 - std_gap / pooled_gap
                 if (std_gap is not None and not degenerate and pooled_gap != 0)
                 else None)
    reliable = bool(std_gap is not None and not degenerate
                    and ps["overlap_frac_tgt"] >= MIN_OVERLAP)
    return {
        "status": "ok",
        "n_ref_insupport": int(in_r.sum()), "n_tgt_insupport": int(in_t.sum()),
        "overlap_frac_ref": ps["overlap_frac_ref"],
        "overlap_frac_tgt": ps["overlap_frac_tgt"],
        "propensity_support": ps["support"],
        "n_valid_strata": n_valid, "per_bin": per_bin,
        "standardized_gap": std_gap,
        "standardized_gap_ci": _pctile_ci(std_samps),
        "explained_share": explained,
        "explained_share_ci": (None if explained is None else _pctile_ci(expl_samps)),
        "reliable": reliable,
        "wilcoxon_p_strata": wilcoxon_p,
    }


def _box_support(ref_Z, tgt_Z, trim=2.5):
    """Per-feature common-support mask: target tiles whose covariates fall
    within the [trim, 100-trim] percentile box of the reference. A robust
    positivity proxy -- g-computation only interpolates inside it."""
    lo = np.percentile(ref_Z, trim, axis=0)
    hi = np.percentile(ref_Z, 100 - trim, axis=0)
    return ((tgt_Z >= lo) & (tgt_Z <= hi)).all(axis=1)


def gcomp_axis(ref_v, tgt_v, ref_Z, tgt_Z, tgt_cities, degenerate, seed,
               n_boot=N_BOOT):
    """G-computation plug-in (identifiability_proof.md): fit
    ehat(z)=E[metric|Z=z, reference] on the reference tiles, then evaluate at
    the target's Z. Decompose pooled gap = (psi_hat - ref_mean)  [explained by
    Z-distribution shift]  +  (tgt_mean - psi_hat)  [residual Delta_resid].
    Restricted to the reference's covariate support.

    The CI uses a CLUSTER bootstrap that resamples target *cities* (not tiles),
    because tiles within a city are spatially autocorrelated -- a tile-level
    bootstrap would badly understate uncertainty given only ~3 cities/region.
    ehat is fit once on the full reference (held fixed; reference n is large)."""
    rmask = np.isfinite(ref_Z).all(1) & np.isfinite(ref_v)
    tmask = np.isfinite(tgt_Z).all(1) & np.isfinite(tgt_v)
    rZ, rv = ref_Z[rmask], ref_v[rmask]
    tZ, tv = tgt_Z[tmask], tgt_v[tmask]
    tcity = np.asarray(tgt_cities)[tmask]
    if len(rZ) < 20 or len(tZ) < N_BINS:
        return {"status": "insufficient_axis_data",
                "n_ref": int(len(rZ)), "n_tgt": int(len(tZ))}

    in_box = _box_support(rZ, tZ)
    overlap = float(in_box.mean())
    if int(in_box.sum()) < N_BINS:
        return {"status": "no_common_support", "overlap_frac_tgt": overlap,
                "standardized_gap": None, "explained_share": None,
                "reliable": False}

    tZb, tvb, tcb = tZ[in_box], tv[in_box], tcity[in_box]
    model = HistGradientBoostingRegressor(
        max_iter=200, max_depth=3, learning_rate=0.08,
        min_samples_leaf=20, random_state=seed)
    model.fit(rZ, rv)
    ref_mean = float(rv.mean())
    pred_tb = model.predict(tZb)
    psi_hat = float(pred_tb.mean())          # E_{Z~target,in-support} ehat(Z)
    tgt_mean = float(tvb.mean())
    pooled_box = tgt_mean - ref_mean
    std_gap = tgt_mean - psi_hat             # Delta_resid (unexplained)
    explained = ((psi_hat - ref_mean) / pooled_box
                 if (not degenerate and abs(pooled_box) > 1e-9) else None)

    # Cluster bootstrap: resample target CITIES with replacement; reference
    # (CONUS) tiles are spatially dispersed so resampled tile-level.
    cities = np.unique(tcb)
    city_idx = {c: np.where(tcb == c)[0] for c in cities}
    rng = np.random.default_rng(seed + 1)
    nr = len(rv)
    expl_s, resid_s = [], []
    for _ in range(n_boot):
        chosen = rng.choice(cities, size=len(cities), replace=True)
        ti = np.concatenate([city_idx[c] for c in chosen])
        rm = rv[rng.integers(0, nr, nr)].mean()
        psi = pred_tb[ti].mean()
        tm = tvb[ti].mean()
        resid_s.append(tm - psi)
        pb = tm - rm
        if abs(pb) > 1e-9:
            expl_s.append((psi - rm) / pb)

    return {
        "status": "ok", "estimator": "gcomputation_clusterboot",
        "n_ref": int(len(rv)), "n_tgt_insupport": int(in_box.sum()),
        "n_target_cities": int(len(cities)),
        "overlap_frac_tgt": overlap,
        "ref_mean": ref_mean, "psi_hat": psi_hat, "tgt_mean_insupport": tgt_mean,
        "standardized_gap": std_gap, "standardized_gap_ci": _pctile_ci(resid_s),
        "explained_share": explained,
        "explained_share_ci": (None if explained is None else _pctile_ci(expl_s)),
        "reliable": bool(explained is not None and overlap >= MIN_OVERLAP),
    }


def _matrix(records, covars):
    return np.asarray([[r.get(c, np.nan) if r.get(c) is not None else np.nan
                        for c in covars] for r in records], dtype=float)


def attribute_region(rows, reference_region, target_region, model, metric,
                     seed=20260525):
    key = f"{model}_{metric}"
    ref = [r for r in rows if r["region"] == reference_region
           and r.get(key) is not None]
    tgt = [r for r in rows if r["region"] == target_region
           and r.get(key) is not None]
    if len(ref) < N_BINS or len(tgt) < N_BINS:
        return {"status": "insufficient_data",
                "n_ref": len(ref), "n_tgt": len(tgt)}

    ref_v = np.asarray([r[key] for r in ref], dtype=float)
    tgt_v = np.asarray([r[key] for r in tgt], dtype=float)
    tgt_cities = np.asarray([r["city"] for r in tgt])
    pooled_gap = float(tgt_v.mean() - ref_v.mean())
    pooled_gap_ci = _cluster_gap_ci(ref_v, tgt_v, tgt_cities, seed=seed) \
        or [pooled_gap, pooled_gap]
    # Degenerate when the pooled-gap CI straddles 0 (scale-free; works for both
    # FoM and MSE): a ratio-based explained share would then be pure noise.
    degenerate = bool(pooled_gap_ci[0] <= 0 <= pooled_gap_ci[1])

    out = {
        "status": "ok", "model": model, "metric": metric,
        "reference_region": reference_region, "target_region": target_region,
        "n_ref": len(ref), "n_tgt": len(tgt),
        "n_target_cities": int(len(np.unique(tgt_cities))),
        "pooled_mean_ref": float(ref_v.mean()),
        "pooled_mean_tgt": float(tgt_v.mean()),
        "pooled_gap": pooled_gap, "pooled_gap_ci": pooled_gap_ci,
        "degenerate_small_gap": degenerate,
        "axes": {},
    }
    for axis, covars in COVAR_AXES.items():
        out["axes"][axis] = gcomp_axis(
            ref_v, tgt_v, _matrix(ref, covars), _matrix(tgt, covars),
            tgt_cities, degenerate, seed)
    # All-Z combined: residual after adjusting for every measured mechanism =
    # the irreducible mechanism gap.
    out["all_Z"] = gcomp_axis(
        ref_v, tgt_v, _matrix(ref, ALL_COVARS), _matrix(tgt, ALL_COVARS),
        tgt_cities, degenerate, seed)
    # Base-rate control: FoM is ~95% driven by change magnitude, so condition
    # on prev_mean (pre-prediction built-up) alone, and on prev_mean + all
    # mechanisms. The increment isolates what mechanisms explain BEYOND base
    # rate -- the confound-clean attribution.
    BASE = ["prev_mean"]
    out["base_rate"] = gcomp_axis(
        ref_v, tgt_v, _matrix(ref, BASE), _matrix(tgt, BASE),
        tgt_cities, degenerate, seed)
    out["base_plus_allZ"] = gcomp_axis(
        ref_v, tgt_v, _matrix(ref, BASE + ALL_COVARS),
        _matrix(tgt, BASE + ALL_COVARS), tgt_cities, degenerate, seed)
    return out


def main(processed_root: Path, out_path: Path, reference: str | None) -> None:
    rows = load_all(processed_root)
    print(f"loaded {len(rows)} joined tile records")
    if not rows:
        print("nothing to do; produce per-tile JSONs first.")
        return
    regions = sorted({r["region"] for r in rows})
    print(f"regions: {regions}")
    if reference is None:
        reference = "conus" if "conus" in regions else (
            "east_asia" if "east_asia" in regions else regions[0])
    targets = [r for r in regions if r != reference]
    models = ["cnn", "unet", "convlstm"]
    print(f"reference: {reference}  targets: {targets}")

    report = {"reference_region": reference, "metrics": {}}
    for metric in ("fom", "mse"):
        results = []
        for model in models:
            for tgt in targets:
                res = attribute_region(rows, reference, tgt, model, metric)
                results.append(res)
                if res.get("status") == "ok":
                    az = res["all_Z"]
                    es = az.get("explained_share")
                    print(f"  [{metric}] {model:9s} {tgt:10s} "
                          f"gap={res['pooled_gap']:+.4f}  "
                          f"allZ_explained={('%.2f'%es) if es is not None else 'n/a':>6}  "
                          f"n_ref={res['n_ref']} n_tgt={res['n_tgt']}")
                else:
                    print(f"  [{metric}] {model:9s} {tgt:10s} {res['status']}")
        report["metrics"][metric] = results

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path,
                   default=Path("results/metrics/attribution.json"))
    p.add_argument("--reference", type=str, default=None,
                   help="Reference region (default: conus if present else east_asia)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    main(repo_root / args.processed, repo_root / args.out, args.reference)
