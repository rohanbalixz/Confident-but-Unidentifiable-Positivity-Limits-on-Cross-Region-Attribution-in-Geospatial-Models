"""Robustness to excluding the GHSL-derived settlement covariates.

The settlement covariates and the labels both come from GHSL. Here the whole chain is rerun on
the 8 terrain and transport covariates only: support (tau = p95 of 8-D leave-one-out 1-NN
distances), the source surface (spatial-block CV R^2, top permutation importances), the
wrong-sign prediction on the in-support tiles (city-cluster CIs, surface refitted), the
identified set with L_local and K recalibrated in 8-D (bootstrap breakdown K_inv), and the
pooled cross-fitted check of Y _||_ R | Z. The chain itself lives in exclusion.py.
Writes results/metrics/revision/settlement_excluded.json.
"""
import numpy as np

from common import AXES, COVARS, dump, load_all
from exclusion import full_chain, summary

rng = np.random.default_rng(712)
data = load_all()
cols = [COVARS.index(v) for v in AXES["terrain"] + AXES["transport"]]
out = full_chain(data, cols, rng, __doc__.strip().splitlines()[0], k_key="K95_8d")
dump(out, "settlement_excluded.json")
print(summary(out))
