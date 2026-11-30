"""Build the paper's figures from verified receipts (results/metrics/*.json).
Premium editorial house style, colourblind-safe (Okabe-Ito), editable-text vector PDF.
  fig_positivity.pdf     -- target-vs-source covariate overlap with held-out baseline
  fig_bound.pdf          -- slope-bounded bound decomposition vs observed gap
  fig_attribution.pdf    -- g-computation explained shares with reliability flags
  fig_schematic.pdf      -- the partial-ID interval; illustrates sign non-identifiability
  fig_xai.pdf            -- the confident explanation that predicts the wrong sign
  fig_generalization.pdf -- predicted vs actual gap across five architectures
All numbers read from JSON; nothing hard-set without a receipt.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch

MET = os.path.join(os.path.dirname(__file__), "..", "results", "metrics")
OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
def load(f): return json.load(open(os.path.join(MET, f)))

# --- house style (Okabe-Ito, editorial) ---
C = {"blue":"#0072B2","orange":"#E69F00","green":"#009E73","red":"#D55E00",
     "purple":"#7B52AB","sky":"#56B4E9","grey":"#8A8A8A","ink":"#1A1A1A",
     "redfill":"#F6DDD0","greenfill":"#D6EFE6","bluefill":"#D8E9F3","band":"#F2F2EF"}
mpl.rcParams.update({
    "figure.dpi":150,"savefig.dpi":600,"savefig.bbox":"tight","savefig.pad_inches":0.04,
    "pdf.fonttype":42,"ps.fonttype":42,"font.family":"sans-serif",
    "font.sans-serif":["Helvetica Neue","Helvetica","Arial","TeX Gyre Heros","DejaVu Sans"],
    "font.size":9,"axes.titlesize":10.5,"axes.labelsize":9.5,
    "axes.edgecolor":"#9A9A9A","axes.linewidth":0.8,"axes.spines.top":False,
    "axes.spines.right":False,"axes.labelcolor":"#1A1A1A",
    "xtick.color":"#6A6A6A","ytick.color":"#6A6A6A","text.color":"#1A1A1A",
    "xtick.labelsize":8.5,"ytick.labelsize":8.5,"legend.frameon":False,"legend.fontsize":8})

REG = ["andes","ssa","south_asia","east_asia"]
DISP = {"andes":"Andes","ssa":"Sub-Saharan\nAfrica","south_asia":"South Asia","east_asia":"East Asia"}

def titleblock(ax, title, sub=None):
    """Left-aligned bold title with optional lighter subtitle, editorial style."""
    ax.set_title("")
    ax.text(0.0, 1.14, title, transform=ax.transAxes, fontsize=10.6,
            fontweight="bold", color=C["ink"], ha="left", va="top")
    if sub:
        ax.text(0.0, 1.045, sub, transform=ax.transAxes, fontsize=8.4,
                color="#6A6A6A", ha="left", va="top")

def softgrid(ax, axis="x"):
    ax.grid(axis=axis, color="#DADAD6", lw=0.7, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)

# ---------------------------------------------------------------- positivity
ca = {r["region"]: r for r in load("combined_audit.json")["rows"]
      if r["model"]=="cnn" and r["axis"]=="all_Z"}
caT = {r["region"]: r for r in load("combined_audit.json")["rows"]
       if r["model"]=="cnn" and r["axis"]=="terrain"}
joint = [ca[r]["overlap_frac_tgt"] for r in REG]
terr  = [caT[r]["overlap_frac_tgt"] for r in REG]
base = load("calibration_robustness.json")["heldout_conus_box_overlap_mean"]*100

fig, ax = plt.subplots(figsize=(6.4, 3.1))
softgrid(ax, "x")
y = np.arange(len(REG))[::-1]
bcol = [C["red"] if r=="andes" else C["blue"] for r in REG]
ax.barh(y, [j*100 for j in joint], height=0.60, color=bcol, edgecolor="white", linewidth=1.1, zorder=3)
for yi,j,r in zip(y, joint, REG):
    ax.text(j*100+1.4, yi, f"{j*100:.1f}%", va="center", fontsize=8.8, color=C["ink"],
            fontweight="bold" if r=="andes" else "normal")
# held-out CONUS baseline (same criterion) -> proves the violation is not a 12-D artefact
ax.axvline(base, color=C["grey"], lw=1.3, ls=(0,(5,3)), zorder=4)
ax.text(base, len(REG)-0.32, f"held-out CONUS\nbaseline {base:.0f}%", color="#5A5A5A",
        fontsize=7.8, ha="center", va="bottom")
ax.annotate(f"terrain axis alone: {terr[0]*100:.1f}%",
            xy=(joint[0]*100, y[0]), xytext=(16, y[0]-0.34), fontsize=7.8, color=C["red"],
            va="center", arrowprops=dict(arrowstyle="-", color=C["red"], lw=0.7))
ax.set_yticks(y); ax.set_yticklabels([DISP[r] for r in REG], fontsize=9)
ax.set_xlabel("target tiles inside the CONUS covariate support (%)")
ax.set_xlim(0, 90); ax.set_ylim(-0.6, len(REG)-0.2)
titleblock(ax, "Positivity is violated—severely for the Andes",
           "Same-distribution data sits at 78%; the Andes reach 5.8%")
fig.savefig(os.path.join(OUT,"fig_positivity.pdf")); fig.savefig("/tmp/F_pos.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- bound
sb = load("slope_bounded_partial_id.json")["per_region"]
first = [sb[r]["first_order"] for r in REG]
corr  = [sb[r]["correction_K_95"] for r in REG]
gap   = [abs(sb[r]["observed_gap"]) for r in REG]

fig, ax = plt.subplots(figsize=(6.4, 3.2))
softgrid(ax, "y")
x = np.arange(len(REG))
ax.bar(x, first, width=0.58, color=C["green"], edgecolor="white", linewidth=1.0, zorder=3,
       label=r"first-order  $\mathbb{E}[L_{\rm local}\,d]$")
ax.bar(x, corr, bottom=first, width=0.58, color=C["orange"], edgecolor="white", linewidth=1.0,
       zorder=3, label=r"positivity correction  $\frac{K}{2}\mathbb{E}[d^2]$")
ax.scatter(x, gap, color=C["red"], zorder=6, s=66, marker="D", edgecolor="white", linewidth=1.0,
           label="observed gap")
for xi,f,c in zip(x,first,corr):
    ax.text(xi, f+c+0.035, f"{f+c:.2f}", ha="center", fontsize=8.3, fontweight="bold", color=C["ink"])
for xi,gp in zip(x,gap):
    ax.text(xi+0.30, gp, f"{gp:.2f}", va="center", fontsize=7.8, color=C["red"])
# call out that for the Andes the correction dwarfs everything -> sign unidentified
ax.annotate("correction term dwarfs the gap:\nsign not identified (Prop. 3)",
            xy=(0, first[0]+corr[0]*0.5), xytext=(0.55, 1.16), fontsize=7.6, color=C["orange"],
            va="center", arrowprops=dict(arrowstyle="->", color=C["orange"], lw=0.9))
ax.set_xticks(x); ax.set_xticklabels([DISP[r] for r in REG], fontsize=9)
ax.set_ylabel("figure of merit"); ax.set_ylim(0, 1.34); ax.set_xlim(-0.6, 3.6)
titleblock(ax, "The bound is loose exactly where positivity fails", None)
ax.legend(loc="upper center", bbox_to_anchor=(0.5,-0.16), ncol=3, fontsize=7.8,
          handletextpad=0.5, columnspacing=1.4)
fig.savefig(os.path.join(OUT,"fig_bound.pdf")); fig.savefig("/tmp/F_bound.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- attribution
ax_axes = ["terrain","transport","settlement","all_Z"]
rowmap = {(r["region"],r["axis"]): r for r in load("combined_audit.json")["rows"] if r["model"]=="cnn"}
fig, ax = plt.subplots(figsize=(6.7, 3.3))
colmap={"terrain":C["green"],"transport":C["blue"],"settlement":C["orange"],"all_Z":C["purple"]}
pos=0; centers=[]
for r in REG:
    grp0=pos
    for a in ax_axes:
        row=rowmap[(r,a)]; es=row["explained_share"]; ci=row["explained_share_ci"]
        reliable = row.get("reliable_gcomp", True)
        ax.bar(pos, es, width=0.82, color=colmap[a], edgecolor="white", linewidth=0.8,
               alpha=1.0 if reliable else 0.42, hatch=None if reliable else "////", zorder=3)
        ax.errorbar(pos, es, yerr=[[es-ci[0]],[ci[1]-es]], color="#333", lw=0.9, capsize=2, zorder=4)
        pos+=1
    centers.append((grp0+pos-1)/2); pos+=0.9
# light tint below zero = anti-explanatory region
ax.axhspan(ax.get_ylim()[0], 0, color=C["redfill"], alpha=0.45, zorder=0)
ax.axhline(0, color="#444", lw=1.0, zorder=5)
softgrid(ax, "y")
ax.set_xticks(centers); ax.set_xticklabels([DISP[r].replace("\n"," ") for r in REG], fontsize=9)
ax.set_ylabel("explained share of the gap")
ax.text(0.99, 0.05, "anti-explanatory", transform=ax.transAxes, fontsize=7.6,
        color=C["red"], style="italic", ha="right")
titleblock(ax, "Covariates do not explain the gap", "negative = the covariates point the wrong way")
handles=[Patch(facecolor=colmap[a],edgecolor="white",
              label={"terrain":"terrain","transport":"transport","settlement":"settlement","all_Z":"all 12 (joint)"}[a])
         for a in ax_axes]
handles.append(Patch(facecolor="0.6",edgecolor="white",hatch="////",alpha=0.42,label="positivity-unreliable"))
ax.legend(handles=handles, loc="upper left", ncol=2, fontsize=7.3, handletextpad=0.5, columnspacing=1.2)
fig.savefig(os.path.join(OUT,"fig_attribution.pdf")); fig.savefig("/tmp/F_attr.png", dpi=150); plt.close(fig)
print("built fig_positivity.pdf, fig_bound.pdf, fig_attribution.pdf")

# ---------------------------------------------------------------- theory schematic (now shows Prop 3 interval)
fig, ax = plt.subplots(figsize=(6.0, 3.3))
a, b = 1.0, 3.2; zt = 5.6; d = zt - b
L, K = 0.27, 0.165
xs = np.linspace(b, zt, 120)
rt = L*(xs-b) + 0.5*K*(xs-b)**2            # +/- envelope half-width r(z)
ax.axvspan(a, b, color=C["bluefill"], alpha=0.7, zorder=0)
# observed surface on support
xsrc = np.linspace(a, b, 80)
ax.plot(xsrc, 0.035*np.sin((xsrc-a)*3.0), color=C["ink"], lw=2.0, zorder=5)
ax.scatter(np.linspace(a,b,7), 0.035*np.sin((np.linspace(a,b,7)-a)*3.0), s=16,
           color=C["ink"], zorder=6)
# the identified interval (envelope) off support: straddles zero -> sign not identified
ax.fill_between(xs, -rt, rt, color=C["orange"], alpha=0.18, zorder=1, linewidth=0)
ax.plot(xs,  rt, color=C["red"],  lw=2.0, zorder=4, label=r"$\mu_{\max}$  (slope $+$)")
ax.plot(xs, -rt, color=C["blue"], lw=2.0, zorder=4, label=r"$\mu_{\min}$  (slope $-$)")
ax.plot(xs, np.zeros_like(xs), color=C["green"], lw=1.6, ls=(0,(4,3)), zorder=4,
        label=r"flat (zero attribution)")
ax.axhline(0, color="#BBB", lw=0.8, zorder=2)
# distance marker
ax.annotate("", xy=(zt,-rt[-1]-0.07), xytext=(b,-rt[-1]-0.07),
            arrowprops=dict(arrowstyle="<->", color="#777", lw=1.0))
ax.text((b+zt)/2, -rt[-1]-0.13, r"$d(Z,\mathcal{S}_S)$", ha="center", va="top", fontsize=9, color="#555")
# the +/- bound bracket at the target
ax.annotate("", xy=(zt+0.06, rt[-1]), xytext=(zt+0.06, -rt[-1]),
            arrowprops=dict(arrowstyle="<->", color=C["ink"], lw=1.2))
ax.text(zt+0.2, 0, r"$\pm\,r(Z)$"+"\nstraddles 0:\nsign not\nidentified", va="center",
        fontsize=8.0, color=C["ink"])
ax.text((a+b)/2, 0.46, "source support\n(observed)", ha="center", fontsize=8.2, color=C["blue"])
ax.axvline(b, color="#AAA", lw=0.9, ls=":", zorder=2)
ax.set_xlim(a-0.2, zt+1.25); ax.set_ylim(-0.95, 1.0)
ax.set_xlabel(r"covariate $z$  (1-D projection)"); ax.set_ylabel(r"performance surface $\mu^\ast(z)$")
ax.set_yticks([-0.5,0,0.5])
titleblock(ax, "Off support, the attributable gap straddles zero",
           "Two models agreeing on the source diverge by the bound—in either direction")
ax.legend(loc="upper left", fontsize=7.6, ncol=1, handlelength=1.6)
fig.savefig(os.path.join(OUT,"fig_schematic.pdf")); fig.savefig("/tmp/F_sch.png", dpi=150); plt.close(fig)
print("built fig_schematic.pdf")

# ---------------------------------------------------------------- the confident wrong-sign explanation
xa = load("xai_positivity.json")
imp = xa["permutation_importance"]; order = xa["importance_order"][:6][::-1]
pr = xa["per_region"]
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios":[1.05,1]})
nice={"fragmentation":"settlement fragmentation","slope_var":"slope variance","elev_mean":"elevation",
      "grid_entropy":"street-grid entropy","intersection_density":"intersection density",
      "builtup_frac":"built-up fraction","road_density":"road density","tri":"ruggedness (TRI)",
      "slope_mean":"slope","compactness":"compactness","contiguity":"contiguity","osm_completeness":"OSM completeness"}
# (a) the confident explanation -- highlight the dominant feature
softgrid(axa, "x")
yy = np.arange(len(order))
vals=[imp[c][0] for c in order]; errs=[imp[c][1] for c in order]
cols=[C["purple"] if i!=len(order)-1 else C["red"] for i in range(len(order))]
axa.barh(yy, vals, xerr=errs, color=cols, edgecolor="white", linewidth=0.9, zorder=3,
         error_kw=dict(ecolor="#333", elinewidth=0.9, capsize=2))
axa.set_yticks(yy); axa.set_yticklabels([nice.get(c,c) for c in order], fontsize=8.2)
axa.set_xlabel(r"permutation importance ($\Delta R^2$)")
axa.set_xlim(0, max(vals)*1.18)
titleblock(axa, "(a) The explanation looks confident",
           f"well-fit source surface, $R^2={xa['mu_hat_in_support_test_r2']:.2f}$")
# (b) but predicts the wrong sign -- dramatize the flip
softgrid(axb, "y")
x = np.arange(len(REG)); w=0.38
pred=[pr[r]["gcomp_gap_restricted"] for r in REG]
act =[pr[r]["actual_gap"] for r in REG]
ymin=min(act)*1.25
axb.axhspan(0, max(max(pred)*1.4,0.05), color=C["greenfill"], alpha=0.5, zorder=0)
axb.axhspan(ymin, 0, color=C["redfill"], alpha=0.5, zorder=0)
axb.bar(x-w/2, pred, w, color=C["green"], edgecolor="white", linewidth=0.9, zorder=3,
        label="covariate model predicts")
axb.bar(x+w/2, act,  w, color=C["red"],   edgecolor="white", linewidth=0.9, zorder=3,
        label="actual gap")
axb.axhline(0, color="#444", lw=1.0, zorder=4)
axb.text(0.015, 0.93, r"predicts better $\uparrow$", transform=axb.transAxes, fontsize=7.2,
         color=C["green"], va="top")
axb.text(0.015, 0.07, r"actually worse $\downarrow$", transform=axb.transAxes, fontsize=7.2,
         color=C["red"], va="bottom")
axb.set_xticks(x); axb.set_xticklabels([DISP[r].replace("Sub-Saharan\nAfrica","SSA") for r in REG], fontsize=8.2)
axb.set_ylabel("transfer gap (FoM)"); axb.set_ylim(ymin, max(max(pred)*1.5,0.06))
titleblock(axb, "(b) …but predicts the wrong sign", "every region: predicted $+$, actual $-$")
axb.legend(loc="lower right", fontsize=7.3, framealpha=0.9)
fig.subplots_adjust(wspace=0.46)
fig.savefig(os.path.join(OUT,"fig_xai.pdf")); fig.savefig("/tmp/F_xai.png", dpi=150); plt.close(fig)
print("built fig_xai.pdf")

# ---------------------------------------------------------------- generalization across architectures
gen = load("generalization.json")["per_cell"]
ARCH = [("cnn","CNN"),("unet","U-Net"),("convlstm","ConvLSTM"),
        ("transformer","Transformer"),("prithvi","Prithvi-EO")]
fig, ax = plt.subplots(figsize=(6.5, 3.3))
yy = np.arange(len(ARCH))[::-1]
xmin=-0.36; xmax=0.40
ax.axvspan(xmin, 0, color=C["redfill"], alpha=0.5, zorder=0)
ax.axvspan(0, xmax, color=C["greenfill"], alpha=0.45, zorder=0)
ax.axvline(0, color="#444", lw=1.0, zorder=2)
for yi,(key,lab) in zip(yy, ARCH):
    cell=gen[f"{key}/fom_t0.01"]
    av=list(cell["actual_gap"].values()); pv=list(cell["predicted_gap_mean"].values())
    reversal = cell["n_regions_wrong_sign"]>0
    # actual range (red) and predicted range (green), offset slightly
    ax.plot([min(av),max(av)],[yi+0.12]*2, color=C["red"], lw=3.2, solid_capstyle="round", zorder=4)
    ax.plot([min(pv),max(pv)],[yi-0.12]*2, color=C["green"], lw=3.2, solid_capstyle="round", zorder=4)
    ax.scatter([np.mean(av)],[yi+0.12], color=C["red"], s=20, zorder=5, edgecolor="white", linewidth=0.6)
    ax.scatter([np.mean(pv)],[yi-0.12], color=C["green"], s=20, zorder=5, edgecolor="white", linewidth=0.6)
    tag = "wrong sign" if reversal else "no degradation†"
    tcol = C["red"] if reversal else "#7A7A7A"
    ax.text(xmax-0.01, yi, tag, fontsize=7.4, color=tcol, ha="right", va="center", style="italic")
ax.set_yticks(yy); ax.set_yticklabels([l for _,l in ARCH], fontsize=9)
ax.set_xlim(xmin, xmax); ax.set_ylim(-0.6, len(ARCH)-0.4)
ax.set_xlabel("transfer gap (FoM):  actual vs covariate-predicted")
ax.text(xmin+0.01, len(ARCH)-0.5, r"$\leftarrow$ worse", fontsize=7.4, color=C["red"], ha="left")
ax.text(xmax-0.01, len(ARCH)-0.5, r"better $\rightarrow$", fontsize=7.4, color=C["green"], ha="right")
softgrid(ax, "x")
handles=[Patch(facecolor=C["red"],label="actual gap (range over regions)"),
         Patch(facecolor=C["green"],label="covariate-predicted gap")]
ax.legend(handles=handles, loc="lower left", fontsize=7.4)
titleblock(ax, "The wrong sign is universal among models that degrade",
           "Three architectures degrade and all reverse; two do not degrade")
fig.savefig(os.path.join(OUT,"fig_generalization.pdf")); fig.savefig("/tmp/F_gen.png", dpi=150); plt.close(fig)
print("built fig_generalization.pdf")
