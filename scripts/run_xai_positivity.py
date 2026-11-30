"""The confident explanation: a standard XAI attribution producing a CONFIDENT
explanation from extrapolation, vs the positivity-restricted truth.

Reads the real per-tile covariates + CNN FoM (t=0.01) from data/processed and:
  1. fits mu_hat = E[FoM | Z, CONUS] (HistGradientBoosting), reports in-support test R^2;
  2. permutation importance of the 12 covariates on mu_hat -> the CONFIDENT ranking
     a practitioner reports as "the explanation";
  3. for each region, the SUPPORT-BLIND g-computation (apply mu_hat to ALL target
     tiles, i.e. extrapolate) vs the POSITIVITY-RESTRICTED g-computation (in-support
     tiles only), with the out-of-support fraction;
  4. shows the support-blind attribution is read off mostly-extrapolated predictions.

Everything is computed from the processed per-tile data.
Writes results/metrics/xai_positivity.json and figures/fig_xai.pdf.
"""
import os, json, glob
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "processed")
MET  = os.path.join(HERE, "..", "results", "metrics")
OUT  = os.path.join(HERE, "figures")
rng = np.random.default_rng(20260525)

AXES = {"terrain":["slope_mean","slope_var","tri","elev_mean"],
        "transport":["road_density","intersection_density","grid_entropy","osm_completeness"],
        "settlement":["builtup_frac","fragmentation","compactness","contiguity"]}
COVARS = [c for ax in AXES.values() for c in ax]
REG = ["andes","ssa","south_asia","east_asia"]
DISP = {"andes":"Andes","ssa":"Sub-Saharan Africa","south_asia":"South Asia","east_asia":"East Asia"}

def load_region(reg):
    """Join terrain/transport/settlement/eval per tile; return X (covars), y (cnn FoM t=0.01)."""
    rows=[]
    for city in sorted(glob.glob(os.path.join(DATA, reg, "*"))):
        if not os.path.isdir(city): continue
        try:
            tj={r["tile_id"]:r for r in json.load(open(os.path.join(city,"terrain.json")))}
            pj={r["tile_id"]:r for r in json.load(open(os.path.join(city,"transport.json")))}
            sj={r["tile_id"]:r for r in json.load(open(os.path.join(city,"settlement.json")))}
            ev={r["tile_id"]:r for r in json.load(open(os.path.join(city,"eval_metrics.json")))}
        except FileNotFoundError:
            continue
        for tid in tj:
            if tid not in ev: continue
            cnn=ev[tid]["models"].get("cnn",{}).get("fom",{}).get("t=0.01",{})
            if "fom" not in cnn: continue
            rec={}
            ok=True
            for src in (tj[tid],pj.get(tid,{}),sj.get(tid,{})):
                for c in COVARS:
                    if c in src: rec[c]=src[c]
            if any(c not in rec for c in COVARS): continue
            rec["y"]=cnn["fom"]; rows.append(rec)
    X=np.array([[r[c] for c in COVARS] for r in rows], float)
    y=np.array([r["y"] for r in rows], float)
    return X,y

# ---- load ----
Xc,yc = load_region("conus")
print(f"CONUS tiles {len(yc)}  mean FoM {yc.mean():.3f}")
mu_c, sd_c = Xc.mean(0), Xc.std(0)+1e-9
Zc = (Xc-mu_c)/sd_c
tgt={r:load_region(r) for r in REG}

# ---- mu_hat on CONUS, in-support test R^2 ----
Ztr,Zte,ytr,yte = train_test_split(Zc,yc,test_size=0.3,random_state=0)
mu = HistGradientBoostingRegressor(max_iter=400,max_depth=3,learning_rate=0.05,random_state=0).fit(Ztr,ytr)
r2 = r2_score(yte, mu.predict(Zte))
print(f"mu_hat in-support test R^2 = {r2:.3f}")

# ---- permutation importance (the CONFIDENT XAI ranking) ----
pi = permutation_importance(mu, Zte, yte, n_repeats=40, random_state=0, scoring="r2")
imp = {c:(float(pi.importances_mean[i]), float(pi.importances_std[i])) for i,c in enumerate(COVARS)}
order = sorted(COVARS, key=lambda c:-imp[c][0])
print("Top permutation-importance covariates (confident 'explanation'):")
for c in order[:5]: print(f"   {c:22s} {imp[c][0]:+.3f} +- {imp[c][1]:.3f}")

# ---- support threshold from CONUS internal 1-NN distances ----
from scipy.spatial import cKDTree
tree=cKDTree(Zc)
d_self=tree.query(Zc,k=2)[0][:,1]               # nearest *other* CONUS point
thr=np.percentile(d_self,99)                     # 99th pct internal NN distance
muc_pred_mean=float(mu.predict(Zc).mean())

per_region={}
for r in REG:
    Xt,yt=tgt[r]; Zt=(Xt-mu_c)/sd_c
    dt=tree.query(Zt,k=1)[0]
    insupport = dt<=thr
    frac_in=float(insupport.mean())
    pred_all=mu.predict(Zt)
    pred_in =mu.predict(Zt[insupport]) if insupport.any() else np.array([np.nan])
    gap_actual=float(yt.mean()-yc.mean())
    # support-blind g-comp gap (extrapolate over ALL tiles) vs positivity-restricted
    gap_blind = float(pred_all.mean()-muc_pred_mean)
    gap_restr = float(pred_in.mean()-muc_pred_mean)
    per_region[r]={
        "n_tiles":int(len(yt)),"frac_in_support":frac_in,"frac_extrapolated":1-frac_in,
        "actual_gap":gap_actual,
        "gcomp_gap_support_blind":gap_blind,     # what naive XAI/g-comp reports
        "gcomp_gap_restricted":gap_restr,        # honest, in-support only
        "mean_pred_target_all":float(pred_all.mean()),
        "mean_pred_target_insupport":float(pred_in.mean()) if insupport.any() else None,
    }
    print(f"{r:11s} frac_extrapolated={1-frac_in:.2f}  blind g-comp gap={gap_blind:+.3f}  "
          f"restricted={gap_restr:+.3f}  actual={gap_actual:+.3f}")

receipt={"description":"XAI-vs-positivity: support-blind attribution from extrapolation vs restricted truth",
         "mu_hat_in_support_test_r2":r2,"support_threshold_pctile":99,"support_threshold_value":float(thr),
         "permutation_importance":imp,"importance_order":order,"per_region":per_region}
json.dump(receipt, open(os.path.join(MET,"xai_positivity.json"),"w"), indent=2)
print("wrote results/metrics/xai_positivity.json")
