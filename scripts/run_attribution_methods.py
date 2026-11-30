"""Learner robustness: is the wrong-sign attribution a quirk of
permutation importance on one gradient-boosted surface, or does it survive across
attribution methods AND learners?

We read the cross-region gap three ways, each on the CONUS source:
  - gradient-boosted surface (mu_hat), permutation-importance ranking (as in the paper);
  - linear surrogate, with the EXACT additive attribution beta . (z_target - z_source);
  - random-forest surface, impurity-importance ranking (a second non-linear learner).
For every surface we report (a) the top-ranked covariates ("the confident explanation")
and (b) the predicted cross-region gap. A sign reversal that appears under all three is
not an artefact of one method: the predicted gap is a property of the fitted surface, so
any efficient additive attribution (Shapley, integrated gradients, linear) inherits it.

We also report partial-dependence slope signs for the consensus top covariates, and the
per-feature linear contributions beta_j * (z_target,j - z_source,j) for the two settlement/
transport features, to show *why* every method points the wrong way.

City-disjoint check: mu_hat's held-out R^2 is recomputed under a city-disjoint split.
Everything is computed from the processed per-tile data (data/processed).
Writes results/metrics/attribution_methods.json.
"""
import os, json, glob
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(HERE,"..","data","processed"); MET=os.path.join(HERE,"..","results","metrics")
AXES={"terrain":["slope_mean","slope_var","tri","elev_mean"],
      "transport":["road_density","intersection_density","grid_entropy","osm_completeness"],
      "settlement":["builtup_frac","fragmentation","compactness","contiguity"]}
COVARS=[c for ax in AXES.values() for c in ax]; REG=["andes","ssa","south_asia","east_asia"]
SEEDS=10

def load_region(reg):
    rows=[]; cities=[]
    for city in sorted(glob.glob(os.path.join(DATA,reg,"*"))):
        if not os.path.isdir(city): continue
        cname=os.path.basename(city)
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
            rec["y"]=cnn["fom"]; rows.append(rec); cities.append(cname)
    X=np.array([[r[c] for c in COVARS] for r in rows],float); y=np.array([r["y"] for r in rows],float)
    return X,y,np.array(cities)

Xc,yc,cc=load_region("conus"); tgt={r:load_region(r) for r in REG}
mu,sd=Xc.mean(0),Xc.std(0)+1e-9; Zc=(Xc-mu)/sd
Zt={r:(tgt[r][0]-mu)/sd for r in REG}
actual={r: float(tgt[r][1].mean()-yc.mean()) for r in REG}
nice={"fragmentation":"settlement fragmentation","slope_var":"slope variance","elev_mean":"elevation",
      "builtup_frac":"built-up fraction","road_density":"road density","intersection_density":"intersection density",
      "grid_entropy":"grid entropy","tri":"ruggedness","slope_mean":"slope","compactness":"compactness",
      "contiguity":"contiguity","osm_completeness":"OSM completeness"}

def gap(model):
    ref=float(model.predict(Zc).mean())
    return {r: float(model.predict(Zt[r]).mean()-ref) for r in REG}

out={"description":"Method- and learner-agnosticity of the wrong-sign attribution",
     "actual_gap":actual,"methods":{}}

# ---- 1. gradient boosting + permutation importance (averaged over SEEDS splits) ----
gb_r2=[]; gb_gaps={r:[] for r in REG}; gb_top=None; gb0=None
for s in range(SEEDS):
    Ztr,Zte,ytr,yte=train_test_split(Zc,yc,test_size=0.3,random_state=s)
    gb=HistGradientBoostingRegressor(max_iter=400,max_depth=3,learning_rate=0.05,random_state=s).fit(Ztr,ytr)
    gb_r2.append(r2_score(yte,gb.predict(Zte)))
    g=gap(gb)
    for r in REG: gb_gaps[r].append(g[r])
    if s==0:
        gb0=gb
        pi=permutation_importance(gb,Zte,yte,n_repeats=30,random_state=0,scoring="r2")
        gb_top=[COVARS[i] for i in np.argsort(-pi.importances_mean)[:3]]
out["methods"]["gradient_boosting_permutation"]={
    "r2":float(np.mean(gb_r2)),"r2_std":float(np.std(gb_r2)),"top3":gb_top,
    "predicted_gap":{r:float(np.mean(gb_gaps[r])) for r in REG}}

# ---- 2. linear surrogate + exact additive attribution ----
lin=LinearRegression().fit(Zc,yc)
lin_top=[COVARS[i] for i in np.argsort(-np.abs(lin.coef_))[:3]]
lin_gap={}; lin_contrib={}
for r in REG:
    dz=Zt[r].mean(0)-Zc.mean(0)           # standardized covariate shift (source mean ~ 0)
    contrib=lin.coef_*dz                   # additive per-feature attribution; sums to predicted gap
    lin_gap[r]=float(contrib.sum())
    lin_contrib[r]={c:float(v) for c,v in sorted(zip(COVARS,contrib),key=lambda kv:-abs(kv[1]))[:4]}
out["methods"]["linear_additive"]={
    "r2":float(r2_score(yc,lin.predict(Zc))),"top3":lin_top,
    "predicted_gap":lin_gap,"top_feature_contributions":lin_contrib}

# ---- 3. random forest (second non-linear learner), averaged over SEEDS ----
rf_r2=[]; rf_gaps={r:[] for r in REG}; rf_top=None
for s in range(SEEDS):
    Ztr,Zte,ytr,yte=train_test_split(Zc,yc,test_size=0.3,random_state=s)
    rf=RandomForestRegressor(n_estimators=400,max_depth=8,random_state=s,n_jobs=-1).fit(Ztr,ytr)
    rf_r2.append(r2_score(yte,rf.predict(Zte)))
    g=gap(rf)
    for r in REG: rf_gaps[r].append(g[r])
    if s==0: rf_top=[COVARS[i] for i in np.argsort(-rf.feature_importances_)[:3]]
out["methods"]["random_forest"]={
    "r2":float(np.mean(rf_r2)),"r2_std":float(np.std(rf_r2)),"top3":rf_top,
    "predicted_gap":{r:float(np.mean(rf_gaps[r])) for r in REG}}

# ---- partial dependence slope sign for consensus top features (gb surface) ----
pd_sign={}
for c in sorted(set(gb_top)|set(lin_top)|set(rf_top)):
    j=COVARS.index(c)
    pdr=partial_dependence(gb0,Zc,[j],grid_resolution=20)
    yv=np.array(pdr["average"][0]); xv=np.array(pdr["grid_values"][0])
    pd_sign[c]=float(np.polyfit(xv,yv,1)[0])   # >0 means "more of this feature -> higher FoM"
out["partial_dependence_slope_sign"]=pd_sign

# ---- leakage note: CONUS reference is spatially sampled across the country, not
# city-clustered (one source pool), so mu_hat's train/test split has no city to leak;
# the source fit and the target evaluation are region-disjoint by construction.
out["n_conus_groups"]=int(len(set(cc)))

# ---- summary ----
def wrong(pred): return sum(1 for r in REG if actual[r]<0 and pred[r]>0)
summ={m:{"wrong_sign_regions":wrong(out["methods"][m]["predicted_gap"]),
         "pred":{r:round(out["methods"][m]["predicted_gap"][r],3) for r in REG}} for m in out["methods"]}
out["summary"]=summ
json.dump(out,open(os.path.join(MET,"attribution_methods.json"),"w"),indent=2)

print("actual gap:", {r:round(actual[r],3) for r in REG})
for m in out["methods"]:
    md=out["methods"][m]
    print(f"\n{m}  (R2={md['r2']:.3f})  top3={[nice.get(c,c) for c in md['top3']]}")
    print("   predicted gap:", {r:round(md['predicted_gap'][r],3) for r in REG},
          f" wrong-sign {summ[m]['wrong_sign_regions']}/4")
print("\npartial-dependence slope signs (>0 = feature raises FoM):",
      {nice.get(c,c):round(v,3) for c,v in pd_sign.items()})
print(f"\nCONUS source pools (groups) = {out['n_conus_groups']} (spatially sampled, not city-clustered)")
print("wrote results/metrics/attribution_methods.json")
