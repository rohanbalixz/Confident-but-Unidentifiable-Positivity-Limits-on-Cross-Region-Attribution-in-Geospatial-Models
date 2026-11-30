"""Generalisation across architectures and metrics: does the confident-but-wrong-sign attribution
pathology generalise beyond one CNN and one metric? We re-run the support-blind vs
actual-gap test for ALL FIVE released architectures (cnn, unet, convlstm, transformer,
prithvi) and TWO outcome metrics with different structure:
  - FoM at t=0.01 (overlap-based, higher = better);
  - MSE (squared error, lower = better) -- a metric WITHOUT the FoM change-rate structure,
    so a sign reversal here cannot be a FoM artefact.

For each (model, metric) we fit mu_hat = E[outcome | Z, CONUS] over multiple seeds and
ask whether the source covariate surface predicts the WRONG SIGN of each region's gap.
"Wrong sign" is defined in the direction of *degradation*: for FoM, degradation is a
negative gap, so a predicted >0 is wrong; for MSE, degradation is a positive gap, so a
predicted <0 is wrong.

Every number is computed from the processed per-tile data (data/processed).
Writes results/metrics/generalization.json.
"""
import os, json, glob
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "processed")
MET  = os.path.join(HERE, "..", "results", "metrics")

AXES = {"terrain":["slope_mean","slope_var","tri","elev_mean"],
        "transport":["road_density","intersection_density","grid_entropy","osm_completeness"],
        "settlement":["builtup_frac","fragmentation","compactness","contiguity"]}
COVARS = [c for ax in AXES.values() for c in ax]
REG = ["andes","ssa","south_asia","east_asia"]
MODELS = ["cnn","unet","convlstm","transformer","prithvi"]
SEEDS = 10

def get_outcome(modeldict, metric):
    """Return scalar outcome for a model record, or None."""
    m = modeldict.get(metric_model_key(metric))
    if metric.startswith("fom"):
        if not isinstance(m, dict): return None
        cell = m.get("t=0.01", {})
        return cell.get("fom") if isinstance(cell, dict) else None
    if metric == "mse":
        return float(m) if isinstance(m, (int, float)) else None
    return None

def metric_model_key(metric):
    return "fom" if metric.startswith("fom") else "mse"

def load_region(reg, model, metric):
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
            md = ev[tid]["models"].get(model, {})
            y = get_outcome(md, metric)
            if y is None: continue
            rec={}
            for src in (tj[tid],pj.get(tid,{}),sj.get(tid,{})):
                for c in COVARS:
                    if c in src: rec[c]=src[c]
            if any(c not in rec for c in COVARS): continue
            rec["y"]=float(y); rows.append(rec)
    if not rows: return None, None
    X=np.array([[r[c] for c in COVARS] for r in rows],float)
    y=np.array([r["y"] for r in rows],float)
    return X,y

def wrong_sign(metric, predicted, actual):
    """A reversal: predicted points the opposite way from actual *degradation*."""
    if metric.startswith("fom"):   # degradation = negative gap
        return (actual < 0) and (predicted > 0)
    else:                          # mse: degradation = positive gap
        return (actual > 0) and (predicted < 0)

out={"description":"Generalisation of the wrong-sign attribution pathology across 5 architectures and 2 metrics",
     "seeds":SEEDS,"models":MODELS,"metrics":["fom_t0.01","mse"],"per_cell":{}}

for metric in ["fom_t0.01","mse"]:
    for model in MODELS:
        Xc,yc = load_region("conus", model, metric)
        if Xc is None:
            print(f"[skip] {model}/{metric}: no CONUS data"); continue
        mu_c,sd_c=Xc.mean(0),Xc.std(0)+1e-9; Zc=(Xc-mu_c)/sd_c
        tg={r:load_region(r,model,metric) for r in REG}
        r2s=[]; pred={r:[] for r in REG}
        actual={r: float(tg[r][1].mean()-yc.mean()) for r in REG if tg[r][0] is not None}
        for s in range(SEEDS):
            Ztr,Zte,ytr,yte=train_test_split(Zc,yc,test_size=0.3,random_state=s)
            mu=HistGradientBoostingRegressor(max_iter=400,max_depth=3,learning_rate=0.05,
                                             random_state=s).fit(Ztr,ytr)
            r2s.append(r2_score(yte,mu.predict(Zte)))
            ref=float(mu.predict(Zc).mean())
            for r in REG:
                if tg[r][0] is None: continue
                Zt=(tg[r][0]-mu_c)/sd_c
                pred[r].append(float(mu.predict(Zt).mean()-ref))
        rev = {r: int(wrong_sign(metric, np.mean(pred[r]), actual[r])) for r in actual}
        seed_rev = {r: int(sum(wrong_sign(metric, g, actual[r]) for g in pred[r])) for r in actual}
        cell={"r2_mean":float(np.mean(r2s)),"r2_std":float(np.std(r2s)),
              "actual_gap":actual,
              "predicted_gap_mean":{r:float(np.mean(pred[r])) for r in actual},
              "n_regions_wrong_sign":int(sum(rev.values())),
              "wrong_sign_by_region":rev,
              "wrong_sign_seedcount_by_region":seed_rev}
        out["per_cell"][f"{model}/{metric}"]=cell
        print(f"{model:11s} {metric:9s} R2={np.mean(r2s):+.3f}  wrong-sign regions={sum(rev.values())}/4  "
              f"actual={[round(actual[r],2) for r in REG if r in actual]}  "
              f"pred={[round(np.mean(pred[r]),2) for r in REG if r in actual]}")

json.dump(out, open(os.path.join(MET,"generalization.json"),"w"), indent=2)
print("wrote results/metrics/generalization.json")
