#!/usr/bin/env bash
# Reproduce every receipt and figure in the paper from the processed per-tile data.
# Each stage overwrites results/metrics/*.json with a freshly computed, identical receipt.
# Run from the repository root:  bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

echo "==> 1. Cross-region transfer gaps"
python3 -m scripts.eval.attribution --processed data/processed --out results/metrics/attribution.json

echo "==> 2. Local-Lipschitz constant K (K-spectrum)"
python3 -m scripts.eval.lipschitz_bound --processed data/processed --out results/metrics/lipschitz_bound.json

echo "==> 3. Slope-bounded partial-identification bound + local-Lipschitz check"
python3 -m scripts.eval.lipschitz_extended --processed data/processed --out results/metrics

echo "==> 4. Combined positivity + attribution audit (overlap fractions, per-axis shares)"
python3 -m scripts.eval.combined_audit \
    --attribution results/metrics/attribution.json \
    --lipschitz   results/metrics/lipschitz_bound.json \
    --out         results/metrics/combined_audit.json

echo "==> 5. Held-out-CONUS positivity calibration + multi-seed stability"
python3 scripts/run_calibration_robustness.py

echo "==> 6. The confident wrong-sign explanation"
python3 scripts/run_xai_positivity.py

echo "==> 7. Frame-matched de-confound control"
python3 scripts/run_framematch.py

echo "==> 8. Generalisation across five architectures and two metrics"
python3 scripts/run_generalization.py

echo "==> 9. Method- and learner-agnosticity of the wrong sign"
python3 scripts/run_attribution_methods.py

echo "==> 10. City-cluster bootstrap CIs on the predicted gap"
python3 scripts/run_predicted_ci.py

echo "==> 11. Figures"
python3 scripts/build_figs.py

echo "==> 12. Revision analyses (receipts in results/metrics/revision/, figures in figures/revision/)"
( cd scripts/revision
  python3 point7_split.py           # source benchmark: model-training vs held-out tiles
  python3 surface_cv.py             # spatially grouped validation of the source surface
  python3 support_sensitivity.py    # nine support estimators (incl. density-based), held-out calibration
  python3 calibration_spatial.py    # spatial-fold recalibration of L_local, K, tau
  python3 identified_set.py         # identified set, breakdown values, bootstrap
  python3 tau_sweep.py              # identified set and breakdown values across tau = p50..p99
  python3 uncertainty.py            # identified set with support and local slope re-estimated per draw; one city left out
  python3 surface_calibration.py    # cross-fitted residuals of the source surface by distance
  python3 wrongsign_tau.py          # wrong-sign analysis and frame-matched control on S_tau
  python3 settlement_excluded.py    # full chain without the GHSL-derived settlement covariates
  python3 tile_country.py ||        # country of each reference tile (downloads Natural Earth 1:50m);
    echo "    (offline: keeping the included data/external/conus_reference_tile_country.json)"
  python3 covariate_robustness.py   # covariate definitions check; full chain without the within-city
                                    # road index and on the US reference tiles only
  python3 invariance_test.py        # cross-fitted pooled check of Y _||_ R | Z
  python3 mechanisms.py             # absolute levels, MSE ratios, drivers, learners
  python3 figures_r1.py )

echo "All receipts (results/metrics/*.json) and figures (figures/*.pdf) regenerated."
