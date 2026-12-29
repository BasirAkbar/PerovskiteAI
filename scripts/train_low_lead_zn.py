"""Training code for the low-lead Zn models.

Split: 20% test, seed 42. The tree models (seed 42) are fitted on unscaled inputs.

Usage: python scripts/train_low_lead_zn.py [--target NAME]
Fitted models are written to outputs/low_lead_zn/.
"""
import sys
sys.dont_write_bytecode = True

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from common import run_training


def build(target):
    if target == 'pce':
        return XGBRegressor(n_estimators=100, max_depth=7, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbosity=0)
    if target == 'voc':
        return RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_split=2, min_samples_leaf=1, random_state=42, n_jobs=-1)
    if target == 'jsc':
        return RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_split=2, min_samples_leaf=1, random_state=42, n_jobs=-1)
    if target == 'ff':
        return XGBRegressor(n_estimators=100, max_depth=7, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbosity=0)
    raise ValueError(target)


if __name__ == "__main__":
    run_training("low_lead_zn", build)
