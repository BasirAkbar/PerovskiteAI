"""Training code for the lattice-constant model.

Split: first 98 rows train, last 24 rows test. XGBoost (seed 42) uses unscaled inputs.

Usage: python scripts/train_crystal_structure.py [--target NAME]
Fitted models are written to outputs/crystal_structure/.
"""
import sys
sys.dont_write_bytecode = True

from xgboost import XGBRegressor

from common import run_training


def build(target):
    if target == 'lattice_constant':
        return XGBRegressor(n_estimators=500, max_depth=7, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbosity=0)
    raise ValueError(target)


if __name__ == "__main__":
    run_training("crystal_structure", build)
