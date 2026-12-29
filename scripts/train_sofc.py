"""Training code for the SOFC cathode models.

Split: 15% test (seed 42); 15% of the remainder was validation during tuning (seed 42).
The final models are fitted on train + validation with the selected hyperparameters (seed 42).
Only the formation-energy SVR uses standardized inputs.

Usage: python scripts/train_sofc.py [--target NAME]
Fitted models are written to outputs/sofc/.
"""
import sys
sys.dont_write_bytecode = True

from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from xgboost import XGBRegressor

from common import run_training


def build(target):
    if target == 'bandgap':
        return ExtraTreesRegressor(max_depth=27, min_samples_split=5, n_estimators=70, random_state=42, n_jobs=-1)
    if target == 'charge_transfer_gap':
        return ExtraTreesRegressor(max_depth=27, min_samples_split=6, n_estimators=233, random_state=42, n_jobs=-1)
    if target == 'energy_above_hull':
        return StackingRegressor([
            ('RandomForest', RandomForestRegressor(max_depth=19, max_features=None, min_samples_leaf=2, min_samples_split=3, n_estimators=84, random_state=42, n_jobs=-1)),
            ('GradientBoosting', GradientBoostingRegressor(learning_rate=0.09264682306528975, max_depth=6, min_samples_split=11, n_estimators=300, random_state=42, subsample=0.906911282102284)),
            ('ExtraTrees', ExtraTreesRegressor(max_depth=29, min_samples_split=3, n_estimators=57, random_state=42, n_jobs=-1)),
            ('XGBoost', XGBRegressor(colsample_bytree=0.6819025521628589, learning_rate=0.0742983169011694, max_depth=7, n_estimators=291, random_state=42, reg_alpha=8.233364677802253e-07, reg_lambda=1.354301247219196e-07, subsample=0.6841787747408874, n_jobs=-1, verbosity=0)),
            ('LightGBM', LGBMRegressor(colsample_bytree=0.6150716671573637, learning_rate=0.17178329359598132, max_depth=12, min_child_samples=16, n_estimators=243, num_leaves=53, random_state=42, subsample=0.9962851745954118, verbose=-1, n_jobs=-1)),
        ], final_estimator=Ridge(), cv=5, n_jobs=-1)
    if target == 'formation_energy':
        return SVR(C=5.9874749104613985, epsilon=0.001378323745500718, gamma='auto')
    if target == 'o_p_band_center':
        return StackingRegressor([
            ('RandomForest', RandomForestRegressor(max_depth=16, max_features=None, min_samples_split=3, n_estimators=247, random_state=42, n_jobs=-1)),
            ('GradientBoosting', GradientBoostingRegressor(learning_rate=0.12222187017197304, max_depth=7, min_samples_split=6, n_estimators=247, random_state=42, subsample=0.8229282203516206)),
            ('ExtraTrees', ExtraTreesRegressor(max_depth=30, random_state=42, n_jobs=-1)),
            ('XGBoost', XGBRegressor(colsample_bytree=0.8855079029252484, learning_rate=0.04428834162234851, max_depth=9, n_estimators=284, random_state=42, reg_alpha=0.00194110711643689, reg_lambda=9.129917463698123e-07, subsample=0.6030230589245957, n_jobs=-1, verbosity=0)),
            ('LightGBM', LGBMRegressor(colsample_bytree=0.502416099828736, learning_rate=0.07089220998620134, max_depth=13, min_child_samples=8, n_estimators=245, num_leaves=67, random_state=42, subsample=0.8529694011819126, verbose=-1, n_jobs=-1)),
        ], final_estimator=Ridge(), cv=5, n_jobs=-1)
    raise ValueError(target)


if __name__ == "__main__":
    run_training("sofc", build)
