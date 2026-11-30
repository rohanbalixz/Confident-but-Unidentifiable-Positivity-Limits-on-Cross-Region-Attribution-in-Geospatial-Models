"""What the covariates measure, and robustness to two covariate problems.

(1) Checks that the covariate definitions reproduce the stored covariates: the settlement
    covariate stored as "fragmentation" is an edge-pixel count / 4096 (km of built-up edge per
    km^2), and "osm_completeness" equals road density divided by the 90th percentile of road
    density among the tiles of the same city (CONUS pooled), capped at 1.
(2) Rank correlations and regional means behind the description of these two covariates.
(3) The reference tiles that lie outside the US (data/external/conus_reference_tile_country.json).
(4) The full chain (exclusion.py) without osm_completeness (11 covariates).
(5) The full chain on the reference tiles whose land lies mostly in the US (12 covariates).
Writes results/metrics/revision/covariate_robustness.json.
"""
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

from common import COVARS, DATA, EXT, TGT, dump, load_all
from exclusion import full_chain, summary

data = load_all()
c = data["conus"]
ix = {k: COVARS.index(k) for k in COVARS}
TRANSPORT = ["road_density", "intersection_density", "grid_entropy", "osm_completeness"]
out = {"description": __doc__.strip().splitlines()[0]}

# ---- (1) definitions reproduce the stored values
rows = [r for f in sorted(glob.glob(os.path.join(DATA, "*", "*", "settlement.json"))) for r in json.load(open(f))]
edge_int = sum(abs(r["fragmentation"] * 4096 - round(r["fragmentation"] * 4096)) < 1e-6 for r in rows)
osm_err = {}
for f in sorted(glob.glob(os.path.join(DATA, "*", "*", "transport.json"))):
    t = json.load(open(f))
    rd = np.array([r["road_density"] for r in t])
    oc = np.array([r["osm_completeness"] for r in t])
    pred = np.clip(rd / np.percentile(rd, 90), 0, 1) if rd.max() > 0 else np.zeros_like(rd)
    osm_err[os.path.basename(os.path.dirname(f))] = float(np.abs(pred - oc).max())
out["definitions_check"] = {"n_tiles": len(rows), "edge_density_times_4096_is_integer": int(edge_int),
                            "osm_completeness_formula_max_abs_error": max(osm_err.values()),
                            "n_cities_checked": len(osm_err)}

# ---- (2) what the two covariates track
X = np.vstack([c["X"]] + [data[r]["X"] for r in TGT])
rho = lambda a, b: float(spearmanr(a, b)[0])
out["rank_correlations"] = {
    "all_tiles": {"edge_density__builtup_frac": rho(X[:, ix["fragmentation"]], X[:, ix["builtup_frac"]]),
                  "edge_density__contiguity": rho(X[:, ix["fragmentation"]], X[:, ix["contiguity"]]),
                  "osm_completeness__road_density": rho(X[:, ix["osm_completeness"]], X[:, ix["road_density"]])}}
out["target_means_in_source_sd"] = {
    k: {r: float(data[r]["Z"][:, ix[k]].mean()) for r in TGT}
    for k in ("builtup_frac", "fragmentation", "contiguity", "road_density", "intersection_density")}

# ---- (3) reference tiles outside the US
country = json.load(open(os.path.join(EXT, "conus_reference_tile_country.json")))["tiles"]
cc = np.array([country[t]["majority_land"] for t in c["tile_id"]])
zero = np.all(c["X"][:, [ix[k] for k in TRANSPORT]] == 0, axis=1)
out["reference_tiles_by_country"] = {
    k: {"n": int((cc == k).sum()), "zero_transport": int(((cc == k) & zero).sum()),
        "heldout_from_training": int(((cc == k) & c["heldout"]).sum())} for k in ("USA", "CAN", "MEX")}

# ---- (4) without osm_completeness; (5) US tiles only
cols11 = [j for j in range(len(COVARS)) if j != ix["osm_completeness"]]
out["without_osm_completeness"] = full_chain(data, cols11, np.random.default_rng(813),
                                             "full chain without osm_completeness (11 covariates)")
us = cc == "USA"
out["us_tiles_only"] = full_chain(data, list(range(len(COVARS))), np.random.default_rng(914),
                                  "full chain on the reference tiles mostly in the US (12 covariates)",
                                  conus_mask=us)
dump(out, "covariate_robustness.json")
print(json.dumps({k: out[k] for k in ("definitions_check", "rank_correlations", "reference_tiles_by_country")}, indent=1))
print("target means (source SD):", {k: {r: round(v, 2) for r, v in d.items()} for k, d in out["target_means_in_source_sd"].items()})
print("\nWITHOUT osm_completeness\n" + summary(out["without_osm_completeness"]))
print("\nUS TILES ONLY\n" + summary(out["us_tiles_only"]))
