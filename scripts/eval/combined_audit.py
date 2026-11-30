"""Combined audit table: g-computation explained-share + Lipschitz coverage.

Joins the per-(region, axis) outputs of attribution.py and lipschitz_bound.py
into a single audit JSON + a human-readable text table. This is the
reviewable-table-of-record for the paper's results section:

  for each (model, region, axis), report
    * pooled gap and CI               from attribution.py
    * positivity overlap (alpha)      from attribution.py (per-axis "overlap_frac_tgt")
    * standardized gap and CI         from attribution.py
    * explained share and CI          from attribution.py
    * L_critical (per metric)         from lipschitz_bound.py
    * Lipschitz coverage threshold    from lipschitz_bound.py
    * verdict: bounded-explainable at L_90? L_95?

No new estimation is performed here -- this is presentation logic only.

Run:
    python -m scripts.eval.combined_audit
"""

from __future__ import annotations
import argparse, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AXES = ("terrain", "transport", "settlement", "all_Z")
COVERAGE_BENCHMARKS = (90, 95)


def _attribution_axis(report, model: str, region: str, axis: str):
    for r in report["metrics"]["fom"]:
        if r.get("status") != "ok": continue
        if r["model"] != model or r["target_region"] != region: continue
        a = r["all_Z"] if axis == "all_Z" else r["axes"].get(axis, {})
        return a, r
    return None, None


def main(attribution_path: Path, lipschitz_path: Path, out_path: Path,
         model: str) -> None:
    attr = json.load(open(attribution_path))
    lip = json.load(open(lipschitz_path))
    ref = attr.get("reference_region", "conus")

    table = []
    text_rows = []
    for region in lip["per_region"]:
        for axis in AXES:
            a, r = _attribution_axis(attr, model, region, axis)
            if a is None:
                continue
            lip_axis = lip["per_region"][region]["axes"].get(axis, {})
            # use std_euclidean as primary; Mahalanobis as secondary
            lip_std = lip_axis.get("std_euclidean", {})
            lip_mah = lip_axis.get("mahalanobis", {})
            cov_std = lip_std.get("covered_at")
            cov_mah = lip_mah.get("covered_at")
            row = {
                "model": model, "reference": ref, "region": region, "axis": axis,
                "pooled_gap": r["pooled_gap"],
                "pooled_gap_ci": r["pooled_gap_ci"],
                "overlap_frac_tgt": a.get("overlap_frac_tgt"),
                "standardized_gap": a.get("standardized_gap"),
                "standardized_gap_ci": a.get("standardized_gap_ci"),
                "explained_share": a.get("explained_share"),
                "explained_share_ci": a.get("explained_share_ci"),
                "reliable_gcomp": a.get("reliable"),
                "L_critical_std_eucl": lip_std.get("L_critical"),
                "L_critical_mahalanobis": lip_mah.get("L_critical"),
                "covered_at_std_eucl": cov_std,
                "covered_at_mahalanobis": cov_mah,
                "verdict_at_L90": {
                    "std_euclidean": (cov_std is not None and cov_std <= 90),
                    "mahalanobis":   (cov_mah is not None and cov_mah <= 90),
                },
                "verdict_at_L95": {
                    "std_euclidean": (cov_std is not None and cov_std <= 95),
                    "mahalanobis":   (cov_mah is not None and cov_mah <= 95),
                },
            }
            table.append(row)
            # compact text row
            def fmt(v, w=7, sign=False, na="n/a"):
                if v is None: return f"{na:>{w}}"
                return f"{v:+{w}.3f}" if sign else f"{v:{w}.3f}"
            es = a.get("explained_share")
            es_str = f"{100*es:+5.0f}%" if es is not None else "  n/a"
            lstar_std = lip_std.get("L_critical")
            lstar_mah = lip_mah.get("L_critical")
            ovl = a.get("overlap_frac_tgt")
            ovl_str = f"{ovl:.2f}" if ovl is not None else "n/a"
            cov_std_str = (f"L_{cov_std}+" if cov_std is not None
                           else "not cov")
            cov_mah_str = (f"L_{cov_mah}+" if cov_mah is not None
                           else "not cov")
            text_rows.append(
                f"{region:11} {axis:10} gap={r['pooled_gap']:+.3f} "
                f"ovl={ovl_str:>4} expl={es_str:>5} "
                f"L*={lstar_std:.3f}(eucl) cov={cov_std_str:7} | "
                f"L*={lstar_mah:.3f}(mah) cov={cov_mah_str}"
            )

    out = {
        "model": model, "reference_region": ref,
        "axes": list(AXES),
        "rows": table,
        "interpretation_note": (
            "verdict_at_L90/L95: True if the observed gap is bounded by Lipschitz "
            "extrapolation under a Lipschitz constant at most L_90/L_95 of CONUS "
            "pairwise smoothness (i.e. the gap can be explained by smooth "
            "extrapolation without invoking an unobserved-U channel). Combine "
            "with explained_share + CIs from g-computation and overlap_frac_tgt "
            "positivity diagnostic for the full audit verdict."
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(out, f, indent=2)

    print(f"Model: {model}   Reference: {ref}\n")
    for tr in text_rows:
        print(f"  {tr}")
    print(f"\nwrote {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attribution", type=Path,
                   default=Path("results/metrics/attribution.json"))
    p.add_argument("--lipschitz", type=Path,
                   default=Path("results/metrics/lipschitz_bound.json"))
    p.add_argument("--out", type=Path,
                   default=Path("results/metrics/combined_audit.json"))
    p.add_argument("--model", type=str, default="cnn")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(REPO / args.attribution, REPO / args.lipschitz,
         REPO / args.out, args.model)
