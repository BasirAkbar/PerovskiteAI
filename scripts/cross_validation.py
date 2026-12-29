<<<<<<< HEAD
"""Cross-validation and prediction-interval coverage.

  --mode repeated   5-fold CV repeated 5 times (seeds 42-46); stratified for classification
  --mode group      group-based CV using the `group` column of the split file
  --mode nested     nested CV (5 folds x 3 repeats, inner 3-fold search); for composition
                    and HTM the folds are drawn from the training split
  --mode coverage   fraction of hold-out test samples within +/- 2 x test RMSE

Preprocessing is fitted inside each training fold. SD is the sample SD over folds.
Folds with undefined R2 (one test sample or constant target) are left out of the R2 summary.

Examples:
  python scripts/cross_validation.py --module crystal_structure --target lattice_constant --mode repeated
  python scripts/cross_validation.py --module composition --target bandgap --mode nested
"""
=======

>>>>>>> e389dc732c15cd640aeb0c1a80ef17efbdab41d9
import argparse
import importlib
import sys
from pathlib import Path
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from common import (OUTPUT_DIR, REGISTRY, SCALED, binary_metrics, groups, load_data, load_model, multiclass_metrics,
                    predict_values, regression_metrics, show, spec, split_indices, xy)

GROUP_MODES = {"sofc": "leave_one_element_out", "lead_free": "logo", "low_lead_zn": "cluster_pairs"}


def kfold(y, classify, n=5, seed=42):
    cv = StratifiedKFold(n, shuffle=True, random_state=seed) if classify else KFold(n, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def repeated(y, classify, n_repeats=5):
    return [f for r in range(n_repeats) for f in kfold(y, classify, 5, 42 + r)]


def group_folds(mode, g):
    idx = np.arange(len(g))
    if mode == "leave_one_element_out":
        sets = [set(s.split("|")) for s in g]
        folds = []
        for el in sorted(set().union(*sets)):
            m = np.array([el in s for s in sets])
            folds.append((idx[~m], idx[m]))
        return folds
    if mode == "cluster_pairs":
        g = g.astype(int) // 2
        return [(idx[g != f], idx[g == f]) for f in range(5)]
    g = np.asarray(g, dtype=str)
    cv = LeaveOneGroupOut() if mode == "logo" or len(set(g)) < 8 else GroupKFold(5)
    return list(cv.split(idx, groups=g))


def prep(X_tr, X_te, scale):
    imp = SimpleImputer(strategy="mean").fit(X_tr)
    X_tr, X_te = imp.transform(X_tr), imp.transform(X_te)
    if scale:
        sc = StandardScaler().fit(X_tr)
        X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
    return X_tr, X_te


def score(y, p, classify):
    if classify:
        return binary_metrics(y, p)
    m = regression_metrics(y, p)
    if len(y) < 2 or np.std(y) == 0:
        m["R2"] = np.nan
    return m


def candidates(module, target, build):
    """Inner-loop search space for nested CV."""
    if module == "crystal_structure":
        grid = [(300, 5, 0.03), (500, 7, 0.05), (700, 7, 0.05), (500, 9, 0.10)]
        return [lambda n=n, d=d, lr=lr: build(target).set_params(n_estimators=n, max_depth=d, learning_rate=lr)
                for n, d, lr in grid]
    if module == "rp_dj":
        grid = [(12, 6, 10), (15, 6, 10), (15, 8, 16)]
        return [lambda c=c, r=r, l=l: build(target, c, r, l) for c, r, l in grid]
    name = type(build(target)).__name__
    grids = {"SVR": [{"C": c} for c in (1, 6, 30)],
             "StackingRegressor": [{"final_estimator__alpha": a} for a in (0.001, 0.1, 1.0)]}
    grid = grids.get(name, [{"max_depth": d} for d in (5, 10, 20)])
    return [lambda p=p: build(target).set_params(**p) for p in grid]


def summarize(rows):
    df = pd.DataFrame(rows).drop(columns="fold")
    return pd.DataFrame({"mean": df.mean(), "sd": df.std(ddof=1), "folds": df.notna().sum()})


def coverage(y, p):
    err = np.abs(np.asarray(y) - np.asarray(p))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {"RMSE": rmse, "coverage_2xRMSE": float(np.mean(err <= 2 * rmse))}


def tabular(module, target, mode, limit):
    e = spec(module, target)
    classify = module == "rp_dj"
    lib = importlib.import_module(f"train_{module}")
    df = load_data(module)
    X, y = xy(module, target, df)
    if classify:
        y = y.astype(int)
    scale = (module, target) in SCALED or module == "low_lead_zn"

    def fit_predict(make, tr, te):
        A, B = prep(X[tr], X[te], scale)
        return make().fit(A, y[tr]).predict(B)

    make = lambda: lib.build(target)
    if mode == "coverage":
        if classify:
            sys.exit("Coverage applies to regression targets only.")
        tr, te = split_indices(module, target, "train", "validation"), split_indices(module, target, "test")
        if "model" in e:
            model, scaler = load_model(module, target)
            return coverage(y[te], predict_values(module, model, scaler, X[te]))
        return coverage(y[te], fit_predict(make, tr, te))
    if mode == "repeated":
        folds = repeated(y, classify)
    elif mode == "group":
        g = np.array([lib.spacer(s) for s in df["Sample"]]) if classify else groups(module, target, len(y))
        folds = group_folds(GROUP_MODES.get(module, "group_kfold"), g)
    else:
        folds = repeated(y, classify, 3)
    rows = []
    for i, (tr, te) in enumerate(folds[:limit]):
        best = make
        if mode == "nested":
            inner = [(tr[a], tr[b]) for a, b in kfold(y[tr], classify, 3, 42 + i // 5)]
            crit = balanced_accuracy_score if classify else (lambda t, p: -mean_absolute_error(t, p))
            best = max(candidates(module, target, lib.build),
                       key=lambda c: np.mean([crit(y[b], fit_predict(c, a, b)) for a, b in inner]))
        m = score(y[te], fit_predict(best, tr, te), classify)
        show(f"  fold {i + 1}/{len(folds)}", m)
        rows.append({"fold": i, **m})
    return rows


def nested_module(module, target, mode, limit):
    import nested_pipeline as N
    train, y, test, y_test, g = N.prepare(module, target)
    if mode == "coverage":
        return coverage(y_test, N.fit_predict(module, target, train, y, test)[0])
    if mode == "nested":
        folds = N.outer_folds(len(y))
    elif mode == "group":
        folds = list(GroupKFold(min(5, len(np.unique(g)))).split(y, y, g))
    else:
        folds = repeated(y, False)
    return N.cross_validate(module, target, train, y, folds[:limit])


def recombination(target, mode, limit, data):
    """Cluster-based validation or repeated CV. Each fold trains a full Transformer."""
    import train_recombination as T
    from sklearn.cluster import MiniBatchKMeans
    from common import to_tensor_input, transformer_proba
    if mode in ("coverage", "nested"):
        sys.exit("Only --mode group and --mode repeated are defined for the recombination module.")
    X, y = xy("recombination", target, load_data("recombination", data))
    y = y.astype(np.int64)
    order = np.concatenate([np.arange(617623, len(y)), np.arange(617623)])  # train-then-test order
    X, y = X[order], y[order]
    if mode == "group":
        Z = StandardScaler().fit_transform(X)
        cid = np.zeros(len(y), dtype=int)
        for c in range(3):
            idx = np.where(y == c)[0]
            lab = MiniBatchKMeans(n_clusters=10, random_state=42, batch_size=20000, n_init=3).fit(Z[idx]).labels_
            rank = np.empty(10, int)
            rank[np.argsort(-np.bincount(lab, minlength=10))] = np.arange(10)
            cid[idx] = rank[lab]
        folds = [(np.where(cid >= 2)[0], np.where(cid < 2)[0])]  # two largest clusters per class
    else:
        folds = repeated(y, True)
    rows = []
    for i, (tr, te) in enumerate(folds[:limit]):
        a, b = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=42)
        model, scaler = T.fit(X[a], y[a], X[b], y[b])
        pred = transformer_proba(model, to_tensor_input(scaler, X[te])).argmax(1)
        m = multiclass_metrics(y[te], pred, spec("recombination", target)["classes"])[0]
        show(f"  fold {i + 1}/{len(folds)}", m)
        rows.append({"fold": i, **m})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", required=True, choices=list(REGISTRY))
    ap.add_argument("--target", required=True)
    ap.add_argument("--mode", required=True, choices=["repeated", "group", "nested", "coverage"])
    ap.add_argument("--max-folds", type=int, help="stop after this many folds (quick check)")
    ap.add_argument("--data", help="path to the recombination CSV")
    ap.add_argument("--out", default=str(OUTPUT_DIR / "cv"))
    a = ap.parse_args()
    if a.target not in REGISTRY[a.module]["targets"]:
        ap.error("choose a target from: " + ", ".join(REGISTRY[a.module]["targets"]))
    if a.module in ("composition", "htm"):
        res = nested_module(a.module, a.target, a.mode, a.max_folds)
    elif a.module == "recombination":
        res = recombination(a.target, a.mode, a.max_folds, a.data)
    else:
        res = tabular(a.module, a.target, a.mode, a.max_folds)
    title = f"{a.module}/{a.target} [{a.mode}]"
    if a.mode == "coverage":
        show(title, res)
    else:
        print(title)
        print(summarize(res).to_string(float_format=lambda v: f"{v:.4f}"))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(res).to_csv(out / f"{a.module}_{a.target}_{a.mode}.csv", index=False)
