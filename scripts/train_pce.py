"""Training code for the PCE prediction models.

Split: 20% test, seed 4156 (fixed partition from the source dataset).
Inputs are standardized; hyperparameters were selected by 5-fold grid search (model seed 42).

Usage: python scripts/train_pce.py [--target NAME]
Fitted models are written to outputs/pce/.
"""
import sys
sys.dont_write_bytecode = True

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor

from common import run_training


def build(target):
    if target == 'pce':
        return RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=5, random_state=42, n_jobs=-1)
    if target == 'bandgap':
        return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.1, random_state=42)
    raise ValueError(target)


if __name__ == "__main__":
    run_training("pce", build)
