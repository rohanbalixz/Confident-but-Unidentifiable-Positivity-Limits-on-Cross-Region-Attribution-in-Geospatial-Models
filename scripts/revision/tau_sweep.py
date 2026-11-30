"""Sensitivity of the identified set to the tolerance tau.

The invariance verdicts depend on how much of the target is treated as interpolation
(Assumption 4). For tau at the 50th-99th percentiles of CONUS leave-one-out 1-NN distances
(footprint-overlapping neighbours excluded), we report the in-support share, the clipped
identified set at K = K95, whether it determines the sign of g, whether the observed gap lies
outside it, and the largest K at which the one-sided 5% bootstrap test still rejects
invariance (B draws resampling target cities and CONUS footprint groups, refitting mu_hat).
Writes results/metrics/revision/tau_sweep.json.
"""
import numpy as np

from common import TGT, ci, cluster_boot_idx, dump, fit_mu, load_all, local_L, loo_nn_dist, nn_dist

rng = np.random.default_rng(20261020)   # same seed, draw order, B and K grid as identified_set.py
B = 400
data = load_all()
c = data["conus"]
Zc, yc, gc = c["Z"], c["cnn_fom"], c["group"]
loo = loo_nn_dist(Zc, gc)
QS = [50, 60, 70, 80, 90, 95, 99]
TAUS = {q: float(np.percentile(loo, q)) for q in QS}
K95 = 0.0920
K_GRID = np.round(np.linspace(0, 1.0, 201), 4)

geo = {}
for r in TGT:
    Zt = data[r]["Z"]
    d, s = nn_dist(Zc, Zt)
    for q, tau in TAUS.items():
        e = np.maximum(0.0, d - tau)
        frac = np.minimum(1.0, tau / np.maximum(d, 1e-12))
        bpt = np.where((e == 0)[:, None], Zt, Zc[s] + frac[:, None] * (Zt - Zc[s]))
        geo[(r, q)] = {"e": e, "bpt": bpt, "L": local_L(bpt, Zc, yc)}


def bounds(cen, L, e, K, ES):
    rr = L * e + 0.5 * K * e ** 2
    return np.maximum(0, cen - rr).mean() - ES, np.minimum(1, cen + rr).mean() - ES


mu = fit_mu(Zc, yc)
ES = yc.mean()
pred = {k: mu.predict(g["bpt"]) for k, g in geo.items()}

# bootstrap: excess(K) = lower endpoint - observed gap, on the K grid
exc = {k: [] for k in geo}
for b in range(B):
    ib = cluster_boot_idx(gc, rng)
    mb = fit_mu(Zc[ib], yc[ib])
    ESb = yc[ib].mean()
    for r in TGT:
        it = cluster_boot_idx(data[r]["city"], rng)
        act = data[r]["cnn_fom"][it].mean() - ESb
        for q in QS:
            g = geo[(r, q)]
            mp = mb.predict(g["bpt"])[it]
            Lq, eq = g["L"][it], g["e"][it]
            rr = (Lq * eq)[:, None] + 0.5 * K_GRID[None, :] * (eq ** 2)[:, None]
            exc[(r, q)].append(np.maximum(0, mp[:, None] - rr).mean(0) - ESb - act)

out = {"description": __doc__.strip().splitlines()[0], "B": B, "tau_by_percentile": TAUS, "K": K95,
       "regions": {r: {} for r in TGT}}
for r in TGT:
    yt = data[r]["cnn_fom"]
    act = float(yt.mean() - ES)
    for q in QS:
        g = geo[(r, q)]
        lo, hi = bounds(pred[(r, q)], g["L"], g["e"], K95, ES)
        E = np.array(exc[(r, q)])
        rej = np.percentile(E, 5, axis=0) > 0
        if not rej[0]:
            k_inv = None                                   # not rejected even at K = 0
        elif rej.all():
            k_inv = float(K_GRID[-1])                      # rejected over the whole grid
        else:
            k_inv = float(K_GRID[np.flatnonzero(~rej)[0] - 1])
        out["regions"][r][str(q)] = {"tau": TAUS[q], "share_in_support": float((g["e"] == 0).mean()),
                                     "set_K95": [float(lo), float(hi)], "observed_gap": act,
                                     "sign_determined_K95": bool(lo > 0 or hi < 0),
                                     "observed_gap_outside_K95": bool(act < lo or act > hi),
                                     "K_inv_bootstrap": k_inv}
dump(out, "tau_sweep.json")
print("tau by percentile:", {q: round(t, 2) for q, t in TAUS.items()})
for r in TGT:
    print(f"\n{r}  observed gap {out['regions'][r]['50']['observed_gap']:+.3f}")
    for q in QS:
        v = out["regions"][r][str(q)]
        print(f"  p{q:<3d} tau={v['tau']:.2f} in={100 * v['share_in_support']:5.1f}%  set=[{v['set_K95'][0]:+.3f},{v['set_K95'][1]:+.3f}] "
              f"sign_det={v['sign_determined_K95']!s:5s} outside={v['observed_gap_outside_K95']!s:5s} K_inv={v['K_inv_bootstrap']}")
