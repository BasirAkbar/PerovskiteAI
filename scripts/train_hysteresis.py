"""Training code for the hysteresis-index model.

Split: 20% test, stratified by target quintile, seed 33. The forest (seed 33) uses unscaled inputs.

Usage: python scripts/train_hysteresis.py [--target NAME]
Fitted models are written to outputs/hysteresis/.
"""
import sys
sys.dont_write_bytecode = True

from sklearn.ensemble import RandomForestRegressor

from common import run_training


def build(target):
    if target == 'hysteresis_index':
        return RandomForestRegressor(n_estimators=200, random_state=33, n_jobs=-1)
    raise ValueError(target)


if __name__ == "__main__":
    run_training("hysteresis", build)
