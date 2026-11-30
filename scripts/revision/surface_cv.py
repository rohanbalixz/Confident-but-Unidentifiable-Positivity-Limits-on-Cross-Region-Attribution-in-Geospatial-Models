"""Validate the source performance surface under spatial dependence.

mu_hat = E[CNN FoM | Z, CONUS] (the paper's HistGradientBoosting learner) is scored under
  random 70/30 splits          (the original analysis)
  random 5-fold CV             (the original analysis)
  overlap-group 5-fold CV      (tiles whose 32-km footprints intersect never straddle folds)
  spatial-block 5-fold CV      (folds are unions of the 320-km upstream training blocks)
and, for the spatial-block fits, we record the permutation-importance ranking and the
predicted cross-region gap of every fold model (is the wrong sign a random-split artefact?).
Note: HGB is deterministic at this n (no early stopping/subsampling), so 'seeds' below index
random partitions, not learner randomness.
Writes results/metrics/revision/surface_cv.json.
"""
import numpy as np
from scipy.spatial import cKDTree
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, train_test_split

from common import COVARS, TGT, box_mask, dump, fit_mu, load_all, loo_nn_dist

data = load_all()
c = data["conus"]
Z, y = c["Z"], c["cnn_fom"]
REPS = 10


def grouped_folds(groups, seed, k=5):
    """Random assignment of whole groups to k folds (GroupKFold is deterministic)."""
    u = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(u)
    fold_of = {g: f % k for f, g in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.flatnonzero(f != q), np.flatnonzero(f == q)) for q in range(k)]


def cv_r2(split_fn):
    scores = []
    for rep in range(REPS):
        pred = np.empty_like(y)
        for tr, te in split_fn(rep):
            pred[te] = fit_mu(Z[tr], y[tr]).predict(Z[te])
        scores.append(r2_score(y, pred))
    return scores


res = {}
r_split = []
for s in range(REPS):
    a, b = train_test_split(np.arange(len(y)), test_size=0.3, random_state=s)
    r_split.append(r2_score(y[b], fit_mu(Z[a], y[a]).predict(Z[b])))
res["random_70_30"] = r_split
res["random_5fold"] = cv_r2(lambda s: KFold(5, shuffle=True, random_state=s).split(Z))
res["overlap_group_5fold"] = cv_r2(lambda s: grouped_folds(c["group"], s))
res["spatial_block_5fold"] = cv_r2(lambda s: grouped_folds(c["block"], s))
summary = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "min": float(np.min(v)),
               "max": float(np.max(v))} for k, v in res.items()}

# ---- importance + predicted gap from every spatial-block fold model
thr = np.percentile(loo_nn_dist(Z, c["group"]), 95)   # primary support S_tau, tau = p95
tree = cKDTree(Z)
top1, top3, gaps_all, gaps_in = [], [], {r: [] for r in TGT}, {r: [] for r in TGT}
for rep in range(REPS):
    for tr, te in grouped_folds(c["block"], rep):
        m = fit_mu(Z[tr], y[tr])
        pi = permutation_importance(m, Z[te], y[te], n_repeats=10, random_state=rep, scoring="r2")
        order = np.argsort(-pi.importances_mean)
        top1.append(COVARS[order[0]])
        top3.append([COVARS[k] for k in order[:3]])
        ref = m.predict(Z).mean()
        for r in TGT:
            Zt = data[r]["Z"]
            p = m.predict(Zt)
            gaps_all[r].append(float(p.mean() - ref))
            ins = tree.query(Zt, k=1)[0] <= thr
            gaps_in[r].append(float(p[ins].mean() - ref) if ins.any() else np.nan)
n_models = len(top1)
out = {"description": __doc__.strip().splitlines()[0], "reps": REPS, "r2": summary, "r2_raw": res,
       "n_spatial_blocks_with_tiles": int(len(np.unique(c["block"]))),
       "n_overlap_groups": int(len(np.unique(c["group"]))),
       "spatial_fold_models": n_models,
       "top1_counts": {k: int(top1.count(k)) for k in sorted(set(top1))},
       "top3_modal": max(set(map(tuple, top3)), key=lambda t: top3.count(list(t))),
       "predicted_gap_all_tiles": {r: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)),
                                       "share_positive": float(np.mean(np.array(v) > 0))} for r, v in gaps_all.items()},
       "predicted_gap_in_support_tau_p95": {r: {"mean": float(np.nanmean(v)), "min": float(np.nanmin(v)),
                                             "max": float(np.nanmax(v)),
                                             "share_positive": float(np.nanmean(np.array(v) > 0))} for r, v in gaps_in.items()}}
dump(out, "surface_cv.json")
for k, v in summary.items():
    print(f"  {k:22s} R2 = {v['mean']:.3f} ± {v['sd']:.3f}  [{v['min']:.3f}, {v['max']:.3f}]")
print("  top-1 importance over", n_models, "spatial-fold models:", out["top1_counts"])
print("  predicted gap (in support) share positive:",
      {r: round(v["share_positive"], 2) for r, v in out["predicted_gap_in_support_tau_p95"].items()},
      " range:", {r: [round(v["min"], 3), round(v["max"], 3)] for r, v in out["predicted_gap_in_support_tau_p95"].items()})
