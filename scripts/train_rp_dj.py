"""Training code for the RP/DJ stacking classifier (0 = RP, 1 = DJ).

Protocol: 80% training / 20% test; 10-fold stratified cross-validation inside the training
part; the final model is fitted on the training part and scored once on the test part.

The seed of the original partition could not be recovered, so the default split
(stratified, seed 42) is a new partition and will not reproduce Table 4 exactly.
The original code left the random forest and LightGBM unseeded; both are fixed to 42 here.

Usage: python scripts/train_rp_dj.py [--seed 42] [--no-cv]
"""
import argparse
import re
import sys
from pathlib import Path
sys.dont_write_bytecode = True

import joblib
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import OUTPUT_DIR, binary_metrics, load_data, show, xy

SEED = 42


def build(target="phase", cat_depth=15, rf_depth=6, lgb_leaves=10):
    cat = CatBoostClassifier(iterations=121, learning_rate=0.0746089246086485, depth=cat_depth, l2_leaf_reg=1,
                             od_wait=171, metric_period=184, scale_pos_weight=2, verbose=0, allow_writing_files=False)
    rf = RandomForestClassifier(n_estimators=150, max_depth=rf_depth, min_samples_split=3, min_samples_leaf=3,
                                class_weight="balanced_subsample", criterion="gini", bootstrap=True,
                                oob_score=True, n_jobs=-1, random_state=SEED)
    lgb = LGBMClassifier(boosting_type="gbdt", num_leaves=lgb_leaves, learning_rate=0.03034042870184083,
                         feature_fraction=0.6283726752496281, bagging_fraction=0.7870353115145333,
                         bagging_freq=3, n_estimators=105, random_state=SEED, verbose=-1)
    return StackingClassifier([("catboost", cat), ("rfc", rf), ("lgbm", lgb)],
                              final_estimator=GaussianProcessClassifier(1.0 * RBF(1.0)),
                              cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=101))


def spacer(sample):
    """Organic spacer cation used for group-based cross-validation."""
    text = str(sample).strip()
    m = re.search(r"\(([^)]+)\)", text) or re.match(r"([A-Za-z][A-Za-z0-9\-]*)", text)
    return (m.group(1).strip() if m else text).lower()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the RP/DJ stacking classifier.")
    ap.add_argument("--seed", type=int, default=SEED, help="seed of the 80/20 split")
    ap.add_argument("--no-cv", action="store_true", help="skip the 10-fold CV inside the training part")
    ap.add_argument("--out", default=str(OUTPUT_DIR / "rp_dj"))
    a = ap.parse_args()
    X, y = xy("rp_dj", "phase", load_data("rp_dj"))
    y = y.astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=a.seed, stratify=y)
    if not a.no_cv:
        rows = []
        for i, (tr, va) in enumerate(StratifiedKFold(10, shuffle=True, random_state=101).split(X_tr, y_tr)):
            rows.append(binary_metrics(y_tr[va], build().fit(X_tr[tr], y_tr[tr]).predict(X_tr[va])))
            show(f"fold {i + 1}", rows[-1])
        show("10-fold CV mean", {k: np.mean([r[k] for r in rows]) for k in rows[0]})
    model = build().fit(X_tr, y_tr)
    show("rp_dj/phase test", binary_metrics(y_te, model.predict(X_te)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "phase.pkl")
