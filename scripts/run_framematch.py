"""De-confound check: re-run the sign-reversal analysis with a FRAME-MATCHED source.
The full-CONUS reference is sparser (whole-country) than dense target-city tiles; we
restrict the CONUS reference to tiles whose built-up fraction lies in the target range,
refit mu_hat, and recompute predicted vs actual gaps + permutation importance.
If the wrong-sign result persists, it is not an artefact of source sampling.
Writes results/metrics/framematch.json (computed from the processed per-tile data).
"""
import os, json, glob
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from scipy.spatial import cKDTree

HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(HERE,"..","data","processed"); MET=os.path.join(HERE,"..","results","metrics")
AXES={"terrain":["slope_mean","slope_var","tri","elev_mean"],
      "transport":["road_density","intersection_density","grid_entropy","osm_completeness"],
      "settlement":["builtup_frac","fragmentation","compactness","contiguity"]}
COVARS=[c for ax in AXES.values() for c in ax]; REG=["andes","ssa","south_asia","east_asia"]

def load_region(reg):
    rows=[]
    for city in sorted(glob.glob(os.path.join(DATA,reg,"*"))):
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
    X=np.array([[r[c] for c in COVARS] for r in rows],float); y=np.array([r["y"] for r in rows],float)
    bf=np.array([r["builtup_frac"] for r in rows],float)
    return X,y,bf

Xc,yc,bfc=load_region("conus")
tgt={r:load_region(r) for r in REG}
bft=np.concatenate([tgt[r][2] for r in REG])
lo,hi=np.percentile(bft,5),np.percentile(bft,95)
keep=(bfc>=lo)&(bfc<=hi)
print(f"target built-up frac 5-95 pct: [{lo:.3f},{hi:.3f}]")
print(f"frame-matched CONUS: {keep.sum()}/{len(yc)} tiles; mean FoM {yc[keep].mean():.3f} (full {yc.mean():.3f})")
Xm,ym=Xc[keep],yc[keep]
mu_m,sd_m=Xm.mean(0),Xm.std(0)+1e-9; Zm=(Xm-mu_m)/sd_m
Ztr,Zte,ytr,yte=train_test_split(Zm,ym,test_size=0.3,random_state=0)
mu=HistGradientBoostingRegressor(max_iter=400,max_depth=3,learning_rate=0.05,random_state=0).fit(Ztr,ytr)
r2=r2_score(yte,mu.predict(Zte)); print(f"frame-matched mu_hat test R^2={r2:.3f}")
pi=permutation_importance(mu,Zte,yte,n_repeats=40,random_state=0,scoring="r2")
order=sorted(range(len(COVARS)),key=lambda i:-pi.importances_mean[i])
print("frame-matched top importance:", [(COVARS[i],round(float(pi.importances_mean[i]),3)) for i in order[:4]])
tree=cKDTree(Zm); thr=np.percentile(tree.query(Zm,k=2)[0][:,1],99); ref=float(mu.predict(Zm).mean())
per={}
for r in REG:
    Xt,yt,_=tgt[r]; Zt=(Xt-mu_m)/sd_m; ins=tree.query(Zt,k=1)[0]<=thr
    pred=float(mu.predict(Zt[ins]).mean()) if ins.any() else float("nan")
    per[r]={"frac_in_support":float(ins.mean()),
            "actual_gap":float(yt.mean()-ym.mean()),
            "predicted_gap_restricted":pred-ref}
    print(f"{r:11s} in_support={ins.mean():.2f} predicted={pred-ref:+.3f} actual={yt.mean()-ym.mean():+.3f}")
json.dump({"description":"frame-matched (target built-up range) source reference; sign-reversal robustness",
           "builtup_frac_target_5_95":[float(lo),float(hi)],"n_matched":int(keep.sum()),"n_full":int(len(yc)),
           "matched_ref_fom":float(ym.mean()),"mu_hat_test_r2":r2,
           "top_importance":[[COVARS[i],float(pi.importances_mean[i])] for i in order[:6]],
           "per_region":per}, open(os.path.join(MET,"framematch.json"),"w"),indent=2)
print("wrote results/metrics/framematch.json")
