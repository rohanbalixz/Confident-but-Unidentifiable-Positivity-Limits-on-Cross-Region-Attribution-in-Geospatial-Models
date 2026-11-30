"""Uncertainty of the predicted gap: put a confidence interval on the *predicted* gap, so the
wrong-sign claim is statistical, not pointwise. We city-cluster bootstrap the CNN
gradient-boosted surface's predicted cross-region gap (in support) and check whether its
95% CI excludes zero in the opposite direction to the actual gap (Table 1).

predicted gap (in support) = mean_{in-support target tiles}[mu_hat] - mean_CONUS[mu_hat].
Bootstrap resamples target *cities* with replacement (2000 draws); the source surface is
held fixed (seed 0), so the interval reflects target sampling uncertainty.
Computed from the processed per-tile data. Writes results/metrics/predicted_ci.json.
"""
import os, json, glob
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from scipy.spatial import cKDTree

HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(HERE,"..","data","processed"); MET=os.path.join(HERE,"..","results","metrics")
AXES={"terrain":["slope_mean","slope_var","tri","elev_mean"],
      "transport":["road_density","intersection_density","grid_entropy","osm_completeness"],
      "settlement":["builtup_frac","fragmentation","compactness","contiguity"]}
COVARS=[c for ax in AXES.values() for c in ax]; REG=["andes","ssa","south_asia","east_asia"]
DISP={"andes":"Andes","ssa":"SSA","south_asia":"South Asia","east_asia":"East Asia"}
rng=np.random.default_rng(20260618); B=2000

def load_region(reg):
    rows=[]; cities=[]
    for city in sorted(glob.glob(os.path.join(DATA,reg,"*"))):
        if not os.path.isdir(city): continue
        cn=os.path.basename(city)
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
            rec["y"]=cnn["fom"]; rows.append(rec); cities.append(cn)
    X=np.array([[r[c] for c in COVARS] for r in rows],float); y=np.array([r["y"] for r in rows],float)
    return X,y,np.array(cities)

Xc,yc,_=load_region("conus")
mu_c,sd_c=Xc.mean(0),Xc.std(0)+1e-9; Zc=(Xc-mu_c)/sd_c
Ztr,Zte,ytr,yte=train_test_split(Zc,yc,test_size=0.3,random_state=0)
mu=HistGradientBoostingRegressor(max_iter=400,max_depth=3,learning_rate=0.05,random_state=0).fit(Ztr,ytr)
ref=float(mu.predict(Zc).mean())
tree=cKDTree(Zc); thr=np.percentile(tree.query(Zc,k=2)[0][:,1],99)

out={"description":"City-cluster bootstrap 95% CI on the CNN predicted (in-support) cross-region gap",
     "n_boot":B,"ref_mean_pred":ref,"per_region":{}}
for r in REG:
    Xt,yt,ct=load_region(r); Zt=(Xt-mu_c)/sd_c
    ins=tree.query(Zt,k=1)[0]<=thr
    pred_all=mu.predict(Zt)
    point=float(pred_all[ins].mean()-ref) if ins.any() else float("nan")
    actual=float(yt.mean()-yc.mean())
    cities=np.unique(ct); boot=[]
    for _ in range(B):
        pick=rng.choice(cities,size=len(cities),replace=True)
        idx=np.concatenate([np.where(ct==c)[0] for c in pick])
        m=idx[ins[idx]]
        if m.size: boot.append(pred_all[m].mean()-ref)
    lo,hi=np.percentile(boot,[2.5,97.5])
    out["per_region"][r]={"predicted_gap_insupport":point,"ci95":[float(lo),float(hi)],
                          "actual_gap":actual,"ci_excludes_zero":bool(lo>0)}
    print(f"{DISP[r]:11s} predicted={point:+.3f} CI[{lo:+.3f},{hi:+.3f}]  actual={actual:+.3f}  CI>0:{lo>0}")
json.dump(out,open(os.path.join(MET,"predicted_ci.json"),"w"),indent=2)
print("wrote results/metrics/predicted_ci.json")
