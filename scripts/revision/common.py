"""Shared loading and geometry utilities for the analyses in scripts/revision/.

Every revision script imports from here so that the tile join, the covariate
standardisation, the support definitions and the source surface are defined once.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(REPO, "data", "processed")
EXT = os.path.join(REPO, "data", "external")
OUT = os.path.join(REPO, "results", "metrics", "revision")
FIG = os.path.join(REPO, "figures", "revision")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

AXES = {"terrain": ["slope_mean", "slope_var", "tri", "elev_mean"],
        "transport": ["road_density", "intersection_density", "grid_entropy", "osm_completeness"],
        "settlement": ["builtup_frac", "fragmentation", "compactness", "contiguity"]}
COVARS = [c for ax in AXES.values() for c in ax]
TGT = ["andes", "ssa", "south_asia", "east_asia"]
DISP = {"andes": "Andes", "ssa": "Sub-Saharan Africa", "south_asia": "South Asia",
        "east_asia": "East Asia", "conus": "CONUS"}
MODELS = ["cnn", "unet", "convlstm", "transformer", "prithvi"]
CONUS_BLOCK = 1280           # upstream training split: 1280-px blocks, block_id % 5 == 0 held out
CONUS_NCOL = int(np.ceil(23996 / CONUS_BLOCK))
HGB = dict(max_iter=400, max_depth=3, learning_rate=0.05)   # the paper's source-surface learner


def load_region(reg: str) -> dict:
    """Join terrain/transport/settlement/eval per tile (same rule as the paper's scripts).

    Returns arrays: X (n,12) raw covariates, y_<model>_fom, y_<model>_mse, city, i, j,
    bbox (n,4), prev, chg (reference change share of evaluated pixels at t=0.01).
    Tiles are kept iff the CNN FoM at t=0.01 exists and all 12 covariates are present.
    """
    rows = []
    for city_dir in sorted(glob.glob(os.path.join(DATA, reg, "*"))):
        if not os.path.isdir(city_dir):
            continue
        tabs = {}
        for k in ("terrain", "transport", "settlement", "eval_metrics"):
            p = os.path.join(city_dir, f"{k}.json")
            if not os.path.exists(p):
                tabs = None
                break
            tabs[k] = {r["tile_id"]: r for r in json.load(open(p))}
        if tabs is None:
            continue
        for tid, t in tabs["terrain"].items():
            ev = tabs["eval_metrics"].get(tid)
            if ev is None:
                continue
            cnn = ev["models"].get("cnn", {}).get("fom", {}).get("t=0.01", {})
            if "fom" not in cnn:
                continue
            rec = {}
            for src in (t, tabs["transport"].get(tid, {}), tabs["settlement"].get(tid, {})):
                rec.update({c: src[c] for c in COVARS if c in src})
            if any(c not in rec for c in COVARS):
                continue
            rec.update(tile_id=tid, city=os.path.basename(city_dir), i=t["i"], j=t["j"],
                       bbox=t["bbox_utm"], prev=ev.get("prev_mean"),
                       chg=(cnn["A"] + cnn["B"]) / ev["n_eval_px"])
            for m in MODELS:
                md = ev["models"].get(m, {})
                cell = (md.get("fom") or {}).get("t=0.01") or {}
                rec[f"{m}_fom"] = cell.get("fom", np.nan) if cell.get("fom") is not None else np.nan
                rec[f"{m}_mse"] = md.get("mse", np.nan) if isinstance(md.get("mse"), (int, float)) else np.nan
            rows.append(rec)
    out = {"X": np.array([[r[c] for c in COVARS] for r in rows], float),
           "city": np.array([r["city"] for r in rows]),
           "tile_id": np.array([r["tile_id"] for r in rows]),
           "i": np.array([r["i"] for r in rows]), "j": np.array([r["j"] for r in rows]),
           "bbox": np.array([r["bbox"] for r in rows], float),
           "prev": np.array([r["prev"] for r in rows], float),
           "chg": np.array([r["chg"] for r in rows], float)}
    for m in MODELS:
        out[f"{m}_fom"] = np.array([r[f"{m}_fom"] for r in rows], float)
        out[f"{m}_mse"] = np.array([r[f"{m}_mse"] for r in rows], float)
    return out


def load_all():
    data = {r: load_region(r) for r in ["conus"] + TGT}
    mu = data["conus"]["X"].mean(0)
    sd = data["conus"]["X"].std(0) + 1e-9
    for r in data:
        data[r]["Z"] = (data[r]["X"] - mu) / sd
    data["conus"]["heldout"] = conus_heldout_flag(data["conus"])
    data["conus"]["block"] = conus_block_id(data["conus"])
    for r in data:
        data[r]["group"] = overlap_groups(data[r])
    return data


# ---------------------------------------------------------------- split / spatial structure
def conus_block_id(c: dict) -> np.ndarray:
    return (c["i"] // CONUS_BLOCK) * CONUS_NCOL + (c["j"] // CONUS_BLOCK)


def conus_heldout_flag(c: dict) -> np.ndarray:
    val = set(map(tuple, json.load(open(os.path.join(EXT, "val_tile_indices.json")))))
    flag = np.array([(int(a), int(b)) in val for a, b in zip(c["i"], c["j"])])
    assert np.array_equal(flag, conus_block_id(c) % 5 == 0), "val list disagrees with block rule"
    return flag


def overlap_groups(d: dict) -> np.ndarray:
    """Connected components of tiles whose 32-km footprints intersect (within a city)."""
    b = d["bbox"]
    n = len(b)
    ii, jj = [], []
    for a in range(n):
        same = d["city"] == d["city"][a]
        hit = same & (np.minimum(b[a, 2], b[:, 2]) > np.maximum(b[a, 0], b[:, 0])) \
                   & (np.minimum(b[a, 3], b[:, 3]) > np.maximum(b[a, 1], b[:, 1]))
        idx = np.flatnonzero(hit)
        ii += [a] * len(idx)
        jj += list(idx)
    g = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n))
    return connected_components(g, directed=False)[1]


# ---------------------------------------------------------------- support definitions
def box_mask(ref_Z, tst_Z, trim=2.5):
    lo = np.percentile(ref_Z, trim, axis=0)
    hi = np.percentile(ref_Z, 100 - trim, axis=0)
    return np.all((tst_Z >= lo) & (tst_Z <= hi), axis=1)


def nn_dist(ref_Z, tst_Z):
    d, idx = cKDTree(ref_Z).query(tst_Z, k=1)
    return d, idx


def loo_nn_dist(ref_Z, groups=None):
    """Leave-one-out 1-NN distance within the reference; if groups are given, neighbours in
    the same (overlapping-footprint) group are excluded so near-duplicates do not shrink it."""
    tree = cKDTree(ref_Z)
    k = min(len(ref_Z), 12)
    d, idx = tree.query(ref_Z, k=k)
    out = np.empty(len(ref_Z))
    for a in range(len(ref_Z)):
        for dd, ii in zip(d[a][1:], idx[a][1:]):
            if groups is None or groups[ii] != groups[a]:
                out[a] = dd
                break
        else:
            out[a] = d[a][-1]
    return out


def maha_mask(ref_Z, tst_Z, q=0.99):
    from scipy.stats import chi2
    m = ref_Z.mean(0)
    S = np.cov(ref_Z, rowvar=False)
    Si = np.linalg.pinv(S)
    dv = tst_Z - m
    return np.einsum("ij,jk,ik->i", dv, Si, dv) <= chi2.ppf(q, ref_Z.shape[1])


# ---------------------------------------------------------------- source surface + local slope
def fit_mu(Z, y, seed=0):
    return HistGradientBoostingRegressor(random_state=seed, **HGB).fit(Z, y)


def mu_ensemble(Z, y, seeds=range(10)):
    """Average of HGB fits over seeds on the full source sample (reduces fit randomness)."""
    models = [fit_mu(Z, y, s) for s in seeds]
    return lambda Q: np.mean([m.predict(Q) for m in models], axis=0)


def local_L(query_Z, src_Z, src_Y, k=15, q=90):
    """Paper's estimator: q-th percentile of |dY|/||dZ|| over pairs among the k source
    neighbours of each query point."""
    _, idx = cKDTree(src_Z).query(query_Z, k=k)
    out = np.empty(len(query_Z))
    iu = np.triu_indices(k, 1)
    for a, row in enumerate(idx):
        zs, ys = src_Z[row], src_Y[row]
        dz = np.linalg.norm(zs[:, None] - zs[None], axis=-1)[iu]
        dy = np.abs(ys[:, None] - ys[None])[iu]
        ok = dz > 1e-9
        out[a] = np.percentile(dy[ok] / dz[ok], q) if ok.any() else 0.0
    return out


def cluster_boot_idx(groups, rng):
    """Indices for one cluster-bootstrap draw (resample whole groups with replacement)."""
    u = np.unique(groups)
    pick = rng.choice(u, size=len(u), replace=True)
    pos = {g: np.flatnonzero(groups == g) for g in u}
    return np.concatenate([pos[g] for g in pick])


def ci(a, lo=2.5, hi=97.5):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))] if a.size else [None, None]


def dump(obj, name):
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"wrote {os.path.relpath(path, REPO)}")
