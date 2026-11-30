"""Figures drawn only from results/metrics/revision/*.json.

  fig_R1_schematic.pdf   the identified set: support tolerance tau, extremal surfaces, [0,1] clipping
  fig_R1_positivity.pdf  (a) primary overlap with city-cluster CIs; (b) all nine support estimators
  fig_R1_generalization.pdf  actual vs covariate-predicted gap across the five architectures
  fig_R1_intervals.pdf   identified set for g at K95 under three tolerances vs the observed gap
  fig_R1_breakdown.pdf   identified set as a function of the sensitivity parameter K (tau = p95)
  fig_R1_xai.pdf         the confident explanation and its wrong-sign prediction on the common support,
                         compared with the observed gap on the same tiles
House style: Okabe-Ito hues (as in the original figures); every multi-series panel also
encodes identity by marker or line style and carries direct labels.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from common import FIG, OUT, REPO, TGT

C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
     "grey": "#8A8A8A", "ink": "#1A1A1A", "muted": "#5A5A5A", "grid": "#DADAD6",
     "bluefill": "#D8E9F3", "redfill": "#F6DDD0", "orangefill": "#FBEBCB"}
mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9.5, "axes.edgecolor": "#9A9A9A", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": C["ink"],
    "xtick.color": "#6A6A6A", "ytick.color": "#6A6A6A", "text.color": C["ink"],
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.frameon": False, "legend.fontsize": 8})
DISP = {"andes": "Andes", "ssa": "Sub-Saharan Africa", "south_asia": "South Asia", "east_asia": "East Asia"}


def load(name):
    return json.load(open(os.path.join(OUT, name)))


def title(ax, t, sub=None):
    ax.text(0.0, 1.13 if sub else 1.05, t, transform=ax.transAxes, fontsize=10.2, fontweight="bold",
            ha="left", va="top")
    if sub:
        ax.text(0.0, 1.045, sub, transform=ax.transAxes, fontsize=8.2, color=C["muted"], ha="left", va="top")


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=C["grid"], lw=0.7, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("built", name)


# ------------------------------------------------------------------ schematic
fig, ax = plt.subplots(figsize=(6.2, 3.3))
a, s_end, tau, zt = 0.6, 2.6, 0.7, 5.6
L, K, base = 0.10, 0.20, 0.50
xs = np.linspace(s_end + tau, zt, 200)
e = xs - (s_end + tau)
r = L * e + 0.5 * K * e ** 2
lo_raw, hi_raw = base - r, base + r
ax.axvspan(a, s_end, color=C["bluefill"], zorder=0)
ax.axvspan(s_end, s_end + tau, color=C["bluefill"], alpha=0.45, zorder=0, hatch="////", edgecolor="#B9D3E6", lw=0)
xsrc = np.linspace(a, s_end + tau, 120)
ax.plot(xsrc, base + 0.03 * np.sin((xsrc - a) * 2.6), color=C["ink"], lw=1.8, zorder=5)
ax.scatter(np.linspace(a, s_end, 7), base + 0.03 * np.sin((np.linspace(a, s_end, 7) - a) * 2.6), s=14, color=C["ink"], zorder=6)
ax.fill_between(xs, np.maximum(lo_raw, 0), np.minimum(hi_raw, 1), color=C["orangefill"], zorder=1, lw=0)
ax.plot(xs, np.minimum(hi_raw, 1), color=C["red"], lw=1.8, zorder=4)
ax.plot(xs, np.maximum(lo_raw, 0), color=C["blue"], lw=1.8, ls=(0, (5, 2)), zorder=4)
ax.plot(xs, hi_raw, color=C["red"], lw=0.9, ls=":", zorder=3)
ax.plot(xs, lo_raw, color=C["blue"], lw=0.9, ls=":", zorder=3)
for yv, lab in [(1.0, "outcome bound  $\\mu = 1$"), (0.0, "outcome bound  $\\mu = 0$")]:
    ax.axhline(yv, color=C["grey"], lw=0.9, ls=(0, (2, 2)), zorder=2)
    ax.text(a - 0.05, yv + 0.03, lab, fontsize=7.6, color=C["muted"], ha="left", va="bottom")
ax.text(zt + 0.08, min(hi_raw[-1], 1) - 0.02, r"$\mu_{+}$ (clipped)", fontsize=8, va="top")
ax.text(zt + 0.08, max(lo_raw[-1], 0) + 0.02, r"$\mu_{-}$ (clipped)", fontsize=8, va="bottom")
ax.annotate("", xy=(zt, base), xytext=(s_end + tau, base), arrowprops=dict(arrowstyle="<->", color=C["muted"], lw=0.9))
ax.text((s_end + tau + zt) / 2, base + 0.03, r"$e(Z) = (d(Z,\mathcal{S}) - \tau)_{+}$", ha="center", va="bottom", fontsize=8.4, color=C["ink"])
ax.text((a + s_end) / 2, 0.80, "source sample\n(observed)", ha="center", fontsize=8.2)
ax.text(s_end + tau / 2, 0.80, r"$\tau$" + "\nband", ha="center", fontsize=8.2)
ax.set_xlim(a - 0.1, zt + 1.15)
ax.set_ylim(-0.12, 1.12)
ax.set_xticks([])
ax.set_yticks([0, 0.5, 1])
ax.set_xlabel(r"covariate $z$ (one-dimensional projection)")
ax.set_ylabel(r"performance surface $\mu(z)$")
title(ax, "The identified set off the support", "admissible surfaces agree on the source; off it they fan out, capped at 0 and 1")
save(fig, "fig_R1_schematic.pdf")

# ------------------------------------------------------------------ positivity
sup = load("support_sensitivity.json")
prim = sup["definitions"]["box_2.5 (primary)"]
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.55})
grid(axa, "x")
y = np.arange(len(TGT))[::-1]
vals = [100 * prim["regions"][r]["share"] for r in TGT]
los = [100 * prim["regions"][r]["ci95_city_cluster"][0] for r in TGT]
his = [100 * prim["regions"][r]["ci95_city_cluster"][1] for r in TGT]
cols = [C["red"] if r == "andes" else C["blue"] for r in TGT]
axa.barh(y, vals, height=0.56, color=cols, edgecolor="white", lw=1.0, zorder=3)
axa.errorbar(vals, y, xerr=[np.subtract(vals, los), np.subtract(his, vals)], fmt="none", ecolor="#333", lw=0.9, capsize=2, zorder=4)
for yi, v, h in zip(y, vals, his):
    axa.text(h + 2.0, yi, f"{v:.1f}%", va="center", fontsize=8.4)
base = 100 * prim["heldout_conus_mean"]
axa.axvline(base, color=C["grey"], lw=1.2, ls=(0, (5, 3)), zorder=4)
axa.text(base - 1.5, len(TGT) - 0.45, f"held-out CONUS\n{base:.0f}%", fontsize=7.6, color=C["muted"], ha="right", va="center")
axa.set_yticks(y)
axa.set_yticklabels([DISP[r] for r in TGT])
axa.set_xlim(0, 95)
axa.set_ylim(-0.6, len(TGT) - 0.1)
axa.set_xlabel("target tiles in source support (%)")
title(axa, "(a) Primary estimator", "12-D percentile box; city-cluster 95% CIs")

grid(axb, "x")
defs = list(sup["definitions"].keys())
lab = {"box_1": "box, 1% trim", "box_2.5 (primary)": "box, 2.5% (primary)", "box_5": "box, 5% trim",
       "nn_p95": "1-NN ≤ p95", "nn_p99": "1-NN ≤ p99", "maha_95": "Mahalanobis 95%", "maha_99": "Mahalanobis 99%",
       "kde_95": "kernel density 95%", "kde_99": "kernel density 99%"}
yy = np.arange(len(defs))[::-1]
mk = {"andes": ("o", C["red"]), "ssa": ("s", C["blue"]), "south_asia": ("^", C["green"]), "east_asia": ("D", C["orange"])}
for r in TGT:
    xv = [sup["definitions"][d]["regions"][r]["ratio_to_heldout"] for d in defs]
    axb.scatter(xv, yy, marker=mk[r][0], s=30, color=mk[r][1], edgecolor="white", lw=0.6, zorder=4, label=DISP[r])
axb.axvline(1.0, color=C["grey"], lw=1.0, ls=(0, (5, 3)))
axb.set_yticks(yy)
axb.set_yticklabels([lab[d] for d in defs], fontsize=8)
axb.set_xlim(0, 1.05)
axb.set_xlabel("share relative to held-out CONUS")
axb.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=4, fontsize=7.2, handletextpad=0.2, columnspacing=0.8)
title(axb, "(b) Nine support estimators", "the Andes is lowest under every one")
save(fig, "fig_R1_positivity.pdf")

# ------------------------------------------------------------------ intervals (forest)
ids = load("identified_set.json")
taus = ["0", "p95", "p99"]
tlab = {"0": r"$\tau=0$ (original)", "p95": r"$\tau=p_{95}$ (primary)", "p99": r"$\tau=p_{99}$"}
fig, ax = plt.subplots(figsize=(6.6, 4.4))
ytick, ylab, ypos = [], [], 0.0
for r in TGT:
    rr = ids["regions"][r]
    act = rr["actual_gap"]
    ax.text(-0.61, ypos + 0.42, DISP[r], fontsize=8.8, fontweight="bold", ha="left", va="center")
    top = ypos
    for t in taus:
        k = rr["by_tau"][t]["K"]["K95"]
        lw = 5.0 if t == "p95" else 3.0
        ax.plot([k["lo"], k["hi"]], [ypos, ypos], color=C["blue"], lw=lw, solid_capstyle="butt", zorder=3,
                alpha=1.0 if t == "p95" else 0.55)
        ax.plot(k["lo_ci95"], [ypos - 0.18] * 2, color=C["blue"], lw=0.9, zorder=3, alpha=0.8)
        ax.scatter([k["g0"]], [ypos], marker="|", s=90, color=C["ink"], zorder=5)
        ytick.append(ypos)
        ylab.append(tlab[t])
        ypos -= 0.62
    ax.plot([act, act], [top + 0.25, ypos + 0.62 - 0.25], color=C["red"], lw=2.2, zorder=6)
    ypos -= 0.75
ax.axvline(0, color="#444", lw=0.9, zorder=2)
grid(ax, "x")
ax.set_yticks(ytick)
ax.set_yticklabels(ylab, fontsize=7.8)
ax.set_xlim(-0.62, 0.45)
ax.set_xlabel(r"covariate-attributable gap $g$ (FoM), identified set at $K=\hat K_{95}$")
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=C["blue"], lw=4, label="identified set (clipped to [0,1])"),
           Line2D([], [], color=C["blue"], lw=0.9, label="95% CI of lower endpoint"),
           Line2D([], [], color=C["ink"], marker="|", ls="none", ms=9, label=r"centre $g_0$"),
           Line2D([], [], color=C["red"], lw=2.2, label="observed gap")]
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.36), ncol=2, fontsize=7.6)
title(ax, "Where the observed gap falls relative to the identified set",
      "outside the set: inconsistent with invariance;  set straddles 0: sign of g unidentified")
save(fig, "fig_R1_intervals.pdf")

# ------------------------------------------------------------------ breakdown curves
fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, sharey=True)
Kcal = ids["K_calibration"]
for ax, r in zip(axes.ravel(), TGT):
    tr = ids["regions"][r]["by_tau"]["p95"]
    cv = tr["breakdown"]["curve"]
    Kg, lo, hi = np.array(cv["K"]), np.array(cv["lo"]), np.array(cv["hi"])
    act = ids["regions"][r]["actual_gap"]
    rej = tr["breakdown"]["K_transport_rejected_up_to_5pct"]
    if rej:
        ax.axvspan(0, rej, color=C["redfill"], alpha=0.55, zorder=0, lw=0)
    ax.fill_between(Kg, lo, hi, color=C["bluefill"], zorder=1, lw=0)
    ax.plot(Kg, lo, color=C["blue"], lw=1.6, zorder=3)
    ax.plot(Kg, hi, color=C["blue"], lw=1.6, ls=(0, (5, 2)), zorder=3)
    ax.axhline(act, color=C["red"], lw=1.6, zorder=4)
    ax.axhline(0, color="#444", lw=0.8, zorder=2)
    for kk, ls in [(Kcal["K95"], ":"), (Kcal["K95_close_pairs"], "-.")]:
        ax.axvline(kk, color=C["muted"], lw=0.9, ls=ls, zorder=2)
    ax.text(0.03, 0.96, DISP[r], transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9), zorder=7)
    note = (f"invariance rejected (5%) for K ≤ {rej:.2f}" if rej and rej < 1 else
            ("invariance rejected (5%) for all K ≤ 1" if rej else "invariance not rejected at any K"))
    ax.text(0.98, 0.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4, color=C["muted"])
    ax.text(0.99, act - 0.035, "observed gap", transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=7.2)
    grid(ax, "y")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.62, 0.45)
for ax in axes[1]:
    ax.set_xlabel(r"sensitivity parameter $K$")
for ax in axes[:, 0]:
    ax.set_ylabel(r"identified set for $g$ (FoM)")
handles = [Line2D([], [], color=C["blue"], lw=1.6, label="lower endpoint"),
           Line2D([], [], color=C["blue"], lw=1.6, ls=(0, (5, 2)), label="upper endpoint"),
           Line2D([], [], color=C["muted"], lw=0.9, ls=":", label=r"$\hat K_{95}$ (random pairs)"),
           Line2D([], [], color=C["muted"], lw=0.9, ls="-.", label=r"$\hat K_{95}$ (close pairs)")]
fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03), fontsize=7.6)
fig.subplots_adjust(hspace=0.18, wspace=0.08, top=0.92)
fig.text(0.125, 0.94, r"The identified set as the smoothness assumption is relaxed ($\tau = p_{95}$)",
         fontsize=10.2, fontweight="bold", ha="left", va="bottom")
save(fig, "fig_R1_breakdown.pdf")

# ------------------------------------------------------------------ the confident explanation
xa = json.load(open(os.path.join(REPO, "results", "metrics", "xai_positivity.json")))
mech = load("mechanisms.json")
cv = load("surface_cv.json")
imp = xa["permutation_importance"]
order = xa["importance_order"][:6][::-1]
nice = {"fragmentation": "built-up edge density", "slope_var": "slope variance", "elev_mean": "elevation",
        "grid_entropy": "street-grid entropy", "intersection_density": "intersection density", "contiguity": "contiguity"}
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.5})
grid(axa, "x")
yy = np.arange(len(order))
vals = [imp[k][0] for k in order]
errs = [imp[k][1] for k in order]
axa.barh(yy, vals, xerr=errs, color=[C["blue"]] * (len(order) - 1) + [C["red"]], edgecolor="white", lw=0.9, zorder=3,
         error_kw=dict(ecolor="#333", elinewidth=0.9, capsize=2))
axa.set_yticks(yy)
axa.set_yticklabels([nice.get(k, k) for k in order], fontsize=8.2)
axa.set_xlabel(r"permutation importance ($\Delta R^2$)")
r2 = cv["r2"]["spatial_block_5fold"]["mean"]
title(axa, "(a) A confident ranking", f"source surface, spatial-block CV $R^2={r2:.2f}$")
grid(axb, "y")
g = mech["learners_on_common_support"]["gradient_boosting"]["gaps"]
x = np.arange(len(TGT))
w = 0.38
# predicted and observed gaps on the same in-support tiles, with city-cluster 95% CIs
ws = load("wrongsign_tau.json")["regions"]
pred = np.array([ws[r]["predicted_gap_in_support"] for r in TGT])
act = np.array([ws[r]["actual_gap_in_support"] for r in TGT])
pci = np.array([ws[r]["ci95_surface_refit"] for r in TGT])
aci = np.array([ws[r]["actual_gap_in_support_ci95"] for r in TGT])
ek = dict(ecolor="#333", elinewidth=0.9, capsize=2)
axb.bar(x - w / 2, pred, w, yerr=[pred - pci[:, 0], pci[:, 1] - pred], error_kw=ek,
        color=C["green"], edgecolor="white", lw=0.9, zorder=3, label="covariate surface predicts")
axb.bar(x + w / 2, act, w, yerr=[act - aci[:, 0], aci[:, 1] - act], error_kw=ek,
        color=C["red"], edgecolor="white", lw=0.9, zorder=3, hatch="///", label="observed, same tiles")
axb.axhline(0, color="#444", lw=0.9, zorder=4)
axb.set_xticks(x)
axb.set_xticklabels(["Andes", "SSA", "South Asia", "East Asia"], fontsize=8.2)
axb.set_ylabel("transfer gap (FoM)")
axb.set_ylim(np.floor((aci[:, 0].min() - 0.08) * 20) / 20, np.ceil((pci[:, 1].max() + 0.02) * 20) / 20)  # room for the legend
axb.legend(loc="lower right", fontsize=7.3)
title(axb, "(b) …predicts the wrong sign", r"in-support tiles ($\tau=p_{95}$): predicted vs observed")
save(fig, "fig_R1_xai.pdf")

# ------------------------------------------------------------------ architectures (original design, revised title)
gen = json.load(open(os.path.join(REPO, "results", "metrics", "generalization.json")))["per_cell"]
ARCH = [("cnn", "CNN"), ("unet", "U-Net"), ("convlstm", "ConvLSTM"), ("transformer", "Transformer"), ("prithvi", "Prithvi-EO")]
fig, ax = plt.subplots(figsize=(6.5, 3.3))
yy = np.arange(len(ARCH))[::-1]
xmin, xmax = -0.36, 0.40
ax.axvspan(xmin, 0, color=C["redfill"], alpha=0.5, zorder=0)
ax.axvspan(0, xmax, color="#D6EFE6", alpha=0.45, zorder=0)
ax.axvline(0, color="#444", lw=1.0, zorder=2)
for yi, (key, lab) in zip(yy, ARCH):
    cell = gen[f"{key}/fom_t0.01"]
    av, pv = list(cell["actual_gap"].values()), list(cell["predicted_gap_mean"].values())
    degrades = all(a < 0 for a in av)
    ax.plot([min(av), max(av)], [yi + 0.12] * 2, color=C["red"], lw=3.2, solid_capstyle="round", zorder=4)
    ax.plot([min(pv), max(pv)], [yi - 0.12] * 2, color=C["green"], lw=3.2, solid_capstyle="round", zorder=4)
    ax.scatter([np.mean(av)], [yi + 0.12], color=C["red"], s=20, zorder=5, edgecolor="white", linewidth=0.6)
    ax.scatter([np.mean(pv)], [yi - 0.12], color=C["green"], s=20, zorder=5, edgecolor="white", linewidth=0.6)
    tag = "wrong sign" if degrades and cell["n_regions_wrong_sign"] > 0 else "no degradation†"
    ax.text(xmax - 0.01, yi + 0.30, tag, fontsize=7.4, color=C["ink"] if degrades else C["muted"], ha="right", va="center", style="italic")
ax.set_yticks(yy)
ax.set_yticklabels([l for _, l in ARCH], fontsize=9)
ax.set_xlim(xmin, xmax)
ax.set_ylim(-0.6, len(ARCH) - 0.05)
ax.set_xlabel("transfer gap (FoM):  actual vs covariate-predicted")
ax.text(xmin + 0.01, len(ARCH) - 0.35, r"$\leftarrow$ worse", fontsize=7.4, color=C["ink"], ha="left")
ax.text(xmax - 0.01, len(ARCH) - 0.35, r"better $\rightarrow$", fontsize=7.4, color=C["ink"], ha="right")
grid(ax, "x")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=C["red"], label="actual gap (range over regions)"),
                   Patch(facecolor=C["green"], label="covariate-predicted gap")], loc="lower left", fontsize=7.4)
title(ax, "The wrong sign holds for all three models that degrade",
      "the other two models do not degrade, and fail on the source")
save(fig, "fig_R1_generalization.pdf")
