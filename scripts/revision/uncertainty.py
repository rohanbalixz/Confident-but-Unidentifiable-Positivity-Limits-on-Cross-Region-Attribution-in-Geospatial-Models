"""Identified-set verdicts with the support and local slope re-estimated in every bootstrap draw, and with one target city left out.

(a) Full bootstrap (B = 400). Each draw resamples CONUS footprint groups and target cities, then
    re-estimates everything source-side: tau (p95 of leave-one-out 1-NN distances, neighbours in the
    same footprint group excluded, so duplicated tiles do not count), each target tile's distance and
    projection onto the support, L_local, the source surface and the source mean. K_inv is the
    largest K on the grid at which the 5th percentile of (lower endpoint - observed gap) is positive,
    the same rule as identified_set.py, which holds the geometry at full-sample values.
(b) Leave one city out. With the full-sample geometry and surface, each target city in turn is
    dropped; we record the observed gap, the set at K95 and the smallest K at which the observed gap
    enters the set (point estimates).
Writes results/metrics/revision/uncertainty.json.
"""
import numpy as np
from scipy.spatial import cKDTree

from common import TGT, ci, cluster_boot_idx, dump, fit_mu, load_all, local_L, loo_nn_dist, nn_dist

rng = np.random.default_rng(20261130)
B = 400
K95 = 0.0920
K_GRID = np.round(np.linspace(0, 1.0, 201), 4)
data = load_all()
c = data["conus"]
Zc, yc, gc = c["Z"], c["cnn_fom"], c["group"]


def loo_other_group(Z, groups, k=60):
    """Leave-one-out 1-NN distance to a tile of another footprint group (robust to bootstrap duplicates)."""
    d, idx = cKDTree(Z).query(Z, k=min(k, len(Z)))
    out = np.empty(len(Z))
    for a in range(len(Z)):
        other = groups[idx[a]] != groups[a]
        out[a] = d[a][other][0] if other.any() else d[a][-1]
    return out


def geometry(Zs, ys, tau, Zt):
    d, s = nn_dist(Zs, Zt)
    e = np.maximum(0.0, d - tau)
    frac = np.where(d > 0, np.minimum(1.0, tau / np.maximum(d, 1e-12)), 1.0)
    bpt = Zs[s] + frac[:, None] * (Zt - Zs[s])
    bpt[e == 0] = Zt[e == 0]
    return e, bpt, local_L(bpt, Zs, ys)


def lo_curve(mp, L, e, ES):
    rr = (L * e)[:, None] + 0.5 * K_GRID[None, :] * (e ** 2)[:, None]
    return np.maximum(0.0, mp[:, None] - rr).mean(0) - ES


def k_inv(excess):
    rejected = np.percentile(np.array(excess), 5, axis=0) > 0
    if not rejected[0]:
        return None
    return float(K_GRID[-1]) if rejected.all() else float(K_GRID[np.flatnonzero(~rejected)[0] - 1])


out = {"description": __doc__.strip().splitlines()[0], "B": B, "K95": K95}

# ---- (a) full bootstrap
taus = []
draws = {r: {"excess": [], "share_in": [], "lo95": [], "hi95": []} for r in TGT}
for b in range(B):
    ib = cluster_boot_idx(gc, rng)
    Zs, ys, gs = Zc[ib], yc[ib], gc[ib]
    tau_b = float(np.percentile(loo_other_group(Zs, gs), 95))
    taus.append(tau_b)
    mu_b = fit_mu(Zs, ys)
    ES_b = ys.mean()
    for r in TGT:
        it = cluster_boot_idx(data[r]["city"], rng)
        Zt, yt = data[r]["Z"][it], data[r]["cnn_fom"][it]
        e, bpt, L = geometry(Zs, ys, tau_b, Zt)
        mp = mu_b.predict(bpt)
        act = yt.mean() - ES_b
        draws[r]["excess"].append(lo_curve(mp, L, e, ES_b) - act)
        draws[r]["share_in"].append(float((e == 0).mean()))
        rr = L * e + 0.5 * K95 * e ** 2
        draws[r]["lo95"].append(float(np.maximum(0, mp - rr).mean() - ES_b))
        draws[r]["hi95"].append(float(np.minimum(1, mp + rr).mean() - ES_b))
out["full_bootstrap"] = {
    "tau_full_sample": float(np.percentile(loo_nn_dist(Zc, gc), 95)), "tau_ci95": ci(taus),
    "regions": {r: {"K_inv": k_inv(v["excess"]), "share_in_support_ci95": ci(v["share_in"]),
                    "set_K95_lo_ci95": ci(v["lo95"]), "set_K95_hi_ci95": ci(v["hi95"])}
                for r, v in draws.items()}}

# ---- (b) leave one city out (full-sample geometry and surface)
tau = float(np.percentile(loo_nn_dist(Zc, gc), 95))
mu = fit_mu(Zc, yc)
ES = yc.mean()
loco = {}
for r in TGT:
    d = data[r]
    e, bpt, L = geometry(Zc, yc, tau, d["Z"])
    mp = mu.predict(bpt)
    rows = {}
    for city in sorted(np.unique(d["city"])):
        m = d["city"] != city
        act = float(d["cnn_fom"][m].mean() - ES)
        lo = lo_curve(mp[m], L[m], e[m], ES)
        rr = L[m] * e[m] + 0.5 * K95 * e[m] ** 2
        lo95, hi95 = float(np.maximum(0, mp[m] - rr).mean() - ES), float(np.minimum(1, mp[m] + rr).mean() - ES)
        enter = np.flatnonzero(lo <= act)
        rows[str(city)] = {"observed_gap": act, "set_K95": [lo95, hi95], "outside_at_K95": bool(act < lo95),
                           "zero_in_set_K95": bool(lo95 <= 0 <= hi95),
                           "K_gap_enters_set": float(K_GRID[enter[0]]) if enter.size else None}
    ks = [v["K_gap_enters_set"] for v in rows.values()]
    loco[r] = {"cities": rows, "outside_at_K95_all": all(v["outside_at_K95"] for v in rows.values()),
               "zero_in_set_K95_all": all(v["zero_in_set_K95"] for v in rows.values()),
               "K_gap_enters_set_min": (min(k for k in ks if k is not None) if any(k is not None for k in ks) else None),
               "n_cities_gap_never_enters": int(sum(k is None for k in ks))}
out["leave_one_city_out"] = loco
dump(out, "uncertainty.json")

fb = out["full_bootstrap"]
print("tau full sample", round(fb["tau_full_sample"], 2), "bootstrap CI", [round(x, 2) for x in fb["tau_ci95"]])
for r in TGT:
    v, l = fb["regions"][r], loco[r]
    print(f"  {r:11s} full-bootstrap K_inv={v['K_inv']}  share in {[round(x, 2) for x in v['share_in_support_ci95']]}  "
          f"set@K95 lo {[round(x, 3) for x in v['set_K95_lo_ci95']]} | LOCO outside@K95 all={l['outside_at_K95_all']} "
          f"zero-in-set all={l['zero_in_set_K95_all']} K_enter min={l['K_gap_enters_set_min']} never-enters {l['n_cities_gap_never_enters']}/{len(l['cities'])}")
