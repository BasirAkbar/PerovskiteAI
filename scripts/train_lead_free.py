"""Training code for the lead-free double perovskite stacking models.

Split: 15% test, seed 42. The 116 descriptors are the columns that varied in the training split.
Inputs are standardized; hyperparameters are the selected values (seed 42).

Usage: python scripts/train_lead_free.py [--target NAME]
Fitted models are written to outputs/lead_free/.
"""
import sys
sys.dont_write_bytecode = True

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

from common import run_training


def build(target):
    if target == 'bandgap':
        return StackingRegressor([
            ('RandomForest', RandomForestRegressor(max_depth=4, max_features=None, min_samples_leaf=2, min_samples_split=13, n_estimators=278, random_state=42, n_jobs=-1)),
            ('ExtraTrees', ExtraTreesRegressor(max_depth=5, n_estimators=349, random_state=42, n_jobs=-1)),
            ('XGBoost', XGBRegressor(colsample_bytree=0.9443480018482048, learning_rate=0.01878197879414596, max_depth=3, n_estimators=205, random_state=42, subsample=0.6782996289116319, n_jobs=-1, verbosity=0)),
            ('LightGBM', LGBMRegressor(learning_rate=0.010143959359015905, n_estimators=284, num_leaves=46, random_state=42, verbose=-1)),
            ('SVR', SVR(C=9.189274601334905, epsilon=0.01262272089634517, kernel='linear')),
            ('KNN', KNeighborsRegressor(n_neighbors=4, n_jobs=-1)),
            ('CatBoost', CatBoostRegressor(iterations=456, learning_rate=0.022211319783846842, depth=4, loss_function='RMSE', random_state=42, verbose=0, allow_writing_files=False)),
        ], final_estimator=Ridge(alpha=0.0010357913855708323), cv=5)
    if target == 'formation_energy':
        return StackingRegressor([
            ('RandomForest', RandomForestRegressor(max_depth=24, max_features=None, min_samples_split=5, n_estimators=400, random_state=42, n_jobs=-1)),
            ('ExtraTrees', ExtraTreesRegressor(max_depth=11, n_estimators=230, random_state=42, n_jobs=-1)),
            ('XGBoost', XGBRegressor(colsample_bytree=0.7824279936868144, learning_rate=0.027010527749605478, max_depth=4, n_estimators=284, random_state=42, subsample=0.7465447373174767, n_jobs=-1, verbosity=0)),
            ('LightGBM', LGBMRegressor(learning_rate=0.01855998084649059, n_estimators=350, num_leaves=32, random_state=42, verbose=-1)),
            ('SVR', SVR(C=8.188815603670148, epsilon=0.00559507439672602, kernel='linear')),
            ('KNN', KNeighborsRegressor(n_neighbors=10, weights='distance', n_jobs=-1)),
            ('CatBoost', CatBoostRegressor(iterations=582, learning_rate=0.020412976328176537, depth=4, loss_function='RMSE', random_state=42, verbose=0, allow_writing_files=False)),
        ], final_estimator=Ridge(alpha=0.0011423995251462586), cv=5)
    raise ValueError(target)


if __name__ == "__main__":
    run_training("lead_free", build)
