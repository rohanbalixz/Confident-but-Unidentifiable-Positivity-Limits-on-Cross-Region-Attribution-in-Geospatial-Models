"""Positivity calibration and stability: (A) a held-out-CONUS positivity baseline that calibrates the
box-overlap statistic against the curse of dimensionality, and (B) a multi-seed /
cross-validated refit of mu_hat that tests whether the wrong-sign result and R^2 are
seed-stable rather than a single-split artefact.

Support definition is the SAME as scripts/eval/attribution.py::_box_support:
a target tile is in support iff every one of the 12 covariates lies within the
[2.5, 97.5] percentile box of the reference. In d=12 this keeps only ~0.95^12 ~= 54%
of *same-distribution* data, so the held-out-CONUS fraction is the right yardstick.

Every number is computed from the processed per-tile data (data/processed).
Writes results/metrics/calibration_robustness.json.
"""
import os, json, glob
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "processed")
MET  = os.path.join(HERE, "..", "results", "metrics")

AXES = {"terrain":["slope_mean","slope_var","tri","elev_mean"],
        "transport":["road_density","intersection_density","grid_entropy","osm_completeness"],
        "settlement":["builtup_frac","fragmentation","compactness","contiguity"]}
COVARS = [c for ax in AXES.values() for c in ax]
REG = ["andes","ssa","south_asia","east_asia"]

def load_region(reg):
    rows=[]
    for city in sorted(glob.glob(os.path.join(DATA, reg, "*"))):
        if not os.path.isdir(city): continue
        try:
            tj={r["tile_id"]:r for r in json.load(open(os.path.join(city,"terrain.json")))}
            pj={r["tile_id"]:r for r in json.load(open(os.path.join(city,"transport.json")))}
            sj={r["tile_id"]:r for r in json.load(open(os.path.join(city,"settlement.json")))}
            ev={r["tile_id"]:r for r in json.load(open(os.path.join(city,"eval_metrics.json")))}
        except FileNotFoundError: continue
        for tid in tj:
            if tid not in ev: continue
            cnn=ev[tid]["models"].get("cnn",{}).get("fom",{}).get("t=0.01",{})
            if "fom" not in cnn: continue
            rec={}
            for src in (tj[tid],pj.get(tid,{}),sj.get(tid,{})):
                for c in COVARS:
                    if c in src: rec[c]=src[c]
            if any(c not in rec for c in COVARS): continue
            rec["y"]=cnn["fom"]; rows.append(rec)
    X=np.array([[r[c] for c in COVARS] for r in rows],float)
    y=np.array([r["y"] for r in rows],float)
    return X,y

def box_mask(ref_X, tst_X, trim=2.5):
    """Per-feature [trim,100-trim] percentile box of ref; mask of tst tiles inside ALL features."""
    lo=np.percentile(ref_X, trim, axis=0); hi=np.percentile(ref_X, 100-trim, axis=0)
    return np.all((tst_X>=lo)&(tst_X<=hi), axis=1)

# ---- load ----
Xc,yc = load_region("conus")
tgt={r:load_region(r) for r in REG}
print(f"CONUS {len(yc)} tiles, mean FoM {yc.mean():.3f}")

# ============ (A) positivity calibration ============
# A1: reproduce the published joint box overlap against the FULL CONUS box (validates definition)
repro={r: float(box_mask(Xc, tgt[r][0]).mean()) for r in REG}
print("reproduced joint box overlap (vs combined_audit all_Z):", {k:round(v,3) for k,v in repro.items()})

# A2: held-out CONUS baseline: split CONUS, box from half A, overlap of held-out half B
held=[]
for s in range(20):
    rng=np.random.default_rng(s)
    idx=rng.permutation(len(Xc)); h=len(idx)//2
    A,B=Xc[idx[:h]], Xc[idx[h:]]
    held.append(float(box_mask(A,B).mean()))
held=np.array(held)
print(f"held-out CONUS box overlap baseline = {held.mean():.3f} +/- {held.std():.3f} "
      f"(theoretical iid upper bound 0.95^12 = {0.95**12:.3f})")

# ============ (B) multi-seed / CV robustness of mu_hat and the sign reversal ============
ref_box = box_mask(Xc, Xc)  # CONUS self-box (for restricted ref mean baseline parity)
r2s=[]; top1=[]; signrev={r:0 for r in REG}; pred_gaps={r:[] for r in REG}
actual_gap={r: float(tgt[r][1].mean()-yc.mean()) for r in REG}
mu_c,sd_c=Xc.mean(0),Xc.std(0)+1e-9; Zc=(Xc-mu_c)/sd_c
for seed in range(10):
    Ztr,Zte,ytr,yte=train_test_split(Zc,yc,test_size=0.3,random_state=seed)
    mu=HistGradientBoostingRegressor(max_iter=400,max_depth=3,learning_rate=0.05,
                                     random_state=seed).fit(Ztr,ytr)
    r2s.append(r2_score(yte,mu.predict(Zte)))
    pi=permutation_importance(mu,Zte,yte,n_repeats=20,random_state=seed,scoring="r2")
    top1.append(COVARS[int(np.argmax(pi.importances_mean))])
    ref_pred=float(mu.predict(Zc).mean())
    for r in REG:
        Xt,_=tgt[r]; Zt=(Xt-mu_c)/sd_c
        g=float(mu.predict(Zt).mean()-ref_pred)
        pred_gaps[r].append(g)
        if g>0 and actual_gap[r]<0: signrev[r]+=1
r2s=np.array(r2s)
print(f"mu_hat held-out R^2 over 10 seeds = {r2s.mean():.3f} +/- {r2s.std():.3f}")
print("top-1 importance per seed:", top1)
for r in REG:
    pg=np.array(pred_gaps[r])
    print(f"{r:11s} predicted gap {pg.mean():+.3f}+/-{pg.std():.3f}  actual {actual_gap[r]:+.3f}  "
          f"sign-reversal {signrev[r]}/10")

# 5-fold CV R^2 as an independent check
kf=KFold(n_splits=5,shuffle=True,random_state=0); cv=[]
for tr,te in kf.split(Zc):
    m=HistGradientBoostingRegressor(max_iter=400,max_depth=3,learning_rate=0.05,
                                    random_state=0).fit(Zc[tr],yc[tr])
    cv.append(r2_score(yc[te],m.predict(Zc[te])))
cv=np.array(cv)
print(f"5-fold CV R^2 = {cv.mean():.3f} +/- {cv.std():.3f}")

receipt={
 "description":"Positivity calibration (held-out CONUS box baseline) + multi-seed/CV robustness of mu_hat and the wrong-sign result",
 "box_trim_pct":2.5,"d_covariates":len(COVARS),
 "iid_box_upper_bound_0.95^12":0.95**12,
 "reproduced_joint_box_overlap_full_conus":repro,
 "heldout_conus_box_overlap_mean":float(held.mean()),
 "heldout_conus_box_overlap_std":float(held.std()),
 "heldout_conus_n_splits":20,
 "mu_hat_heldout_r2_mean":float(r2s.mean()),"mu_hat_heldout_r2_std":float(r2s.std()),
 "mu_hat_seeds":10,
 "mu_hat_cv5_r2_mean":float(cv.mean()),"mu_hat_cv5_r2_std":float(cv.std()),
 "top1_importance_per_seed":top1,
 "actual_gap":actual_gap,
 "predicted_gap_mean":{r:float(np.mean(pred_gaps[r])) for r in REG},
 "predicted_gap_std":{r:float(np.std(pred_gaps[r])) for r in REG},
 "sign_reversal_seed_count_out_of_10":signrev,
}
json.dump(receipt, open(os.path.join(MET,"calibration_robustness.json"),"w"), indent=2)
print("wrote results/metrics/calibration_robustness.json")
