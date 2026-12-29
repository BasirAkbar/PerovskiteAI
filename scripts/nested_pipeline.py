"""Nested cross-validation pipeline for the composition and HTM modules.

Outer loop: RepeatedKFold (5 folds x 3 repeats, seed 42) on the training split.
Inner loop: GridSearchCV (3 folds, seed 42) scoring RMSE. Imputation, variance filtering,
feature selection and scaling are fitted inside each fold.
"""
import argparse
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from common import OUTPUT_DIR, REGISTRY, groups, load_data, regression_metrics, show, spec, split_indices

warnings.filterwarnings("ignore")
SEED = 42

# Model family used for each target: (kind, [(representation, estimator), ...]).
MODELS = {
    "composition": {
        "bandgap": ("Stacking", [("composition_physics", "ElasticNet"), ("composition_physics", "XGBoost"), ("composition_physics", "Lasso")]),
        "voc": ("single", [("composition_deltas_physics_magpie", "SVR")]),
        "jsc": ("Stacking", [("composition_deltas_physics", "GradientBoosting"), ("composition_deltas_physics", "KernelRidge"), ("composition_deltas_physics", "CatBoost")]),
    },
    "htm": {
        "homo": ("Voting", [("maccs", "SVR"), ("rdkit_topological", "SVR"), ("rdkit_2d", "SVR")]),
        "lumo": ("single", [("rdkit_2d_plus_morgan", "XGBoost")]),
        "voc": ("Voting", [("rdkit_topological", "CatBoost"), ("rdkit_topological", "XGBoost"), ("rdkit_topological", "RandomForest")]),
        "jsc": ("Voting", [("rdkit_topological", "TanimotoKernelRidge"), ("morgan_ecfp4_counts", "TanimotoKernelRidge"), ("morgan_ecfp4_counts", "CatBoost")]),
        "ff": ("Voting", [("maccs", "RandomForest"), ("maccs", "TanimotoKernelRidge"), ("rdkit_2d", "GaussianProcess")]),
        "pce": ("Voting", [("rdkit_topological", "TanimotoKernelRidge"), ("morgan_ecfp4_counts", "TanimotoKernelRidge"), ("maccs", "TanimotoKernelRidge")]),
    },
}

COMP_FRACTIONS = ["MA", "FA", "Cs", "Pb", "Sn", "Br", "Cl", "I"]

# Ionic radii in angstrom. MA and FA use effective cation radii.
RADII = {
    "MA": 2.17,
    "FA": 2.53,
    "Cs": 1.88,
    "Pb": 1.19,
    "Sn": 1.18,
    "I": 2.20,
    "Br": 1.96,
    "Cl": 1.81,
}
# Electronegativities. MA and FA use an approximate value of 2.20.
EN = {
    "MA": 2.20,
    "FA": 2.20,
    "Cs": 0.79,
    "Pb": 2.33,
    "Sn": 1.96,
    "I": 2.66,
    "Br": 2.96,
    "Cl": 3.16,
}


def composition_physics(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    a = frame["MA"] + frame["FA"] + frame["Cs"]
    b = frame["Pb"] + frame["Sn"]
    x = frame["Br"] + frame["Cl"] + frame["I"]
    r_a = (frame["MA"] * RADII["MA"] + frame["FA"] * RADII["FA"] + frame["Cs"] * RADII["Cs"]) / a.replace(0, np.nan)
    r_b = (frame["Pb"] * RADII["Pb"] + frame["Sn"] * RADII["Sn"]) / b.replace(0, np.nan)
    r_x = (frame["I"] * RADII["I"] + frame["Br"] * RADII["Br"] + frame["Cl"] * RADII["Cl"]) / x.replace(0, np.nan)
    out["r_A"] = r_a
    out["r_B"] = r_b
    out["r_X"] = r_x
    out["tolerance_factor"] = (r_a + r_x) / (np.sqrt(2.0) * (r_b + r_x))
    out["octahedral_factor"] = r_b / r_x
    out["halide_Br_ratio"] = frame["Br"] / x.replace(0, np.nan)
    out["Sn_B_fraction"] = frame["Sn"] / b.replace(0, np.nan)

    def entropy(cols):
        values = frame[cols].to_numpy(dtype=float)
        site = values.sum(axis=1, keepdims=True)
        frac = np.divide(values, site, out=np.zeros_like(values), where=site > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(frac > 0, frac * np.log(frac), 0.0)
        return -terms.sum(axis=1)

    out["entropy_A"] = entropy(["MA", "FA", "Cs"])
    out["entropy_B"] = entropy(["Pb", "Sn"])
    out["entropy_X"] = entropy(["Br", "Cl", "I"])
    out["mixing_entropy"] = out["entropy_A"] + out["entropy_B"] + out["entropy_X"]
    weights = frame[COMP_FRACTIONS].to_numpy(dtype=float)
    en = np.array([EN[c] for c in COMP_FRACTIONS], dtype=float)
    out["weighted_electronegativity"] = weights @ en / weights.sum(axis=1)
    return out


def composition_formula(row: pd.Series):
    from pymatgen.core import Composition

    # One ABX3 formula unit. Organic cations are expanded to their elemental content.
    amounts = {
        "C": float(row["MA"]) * 1 + float(row["FA"]) * 1,
        "H": float(row["MA"]) * 6 + float(row["FA"]) * 5,
        "N": float(row["MA"]) * 1 + float(row["FA"]) * 2,
        "Cs": float(row["Cs"]),
        "Pb": float(row["Pb"]),
        "Sn": float(row["Sn"]),
        "Br": float(row["Br"]) * 3,
        "Cl": float(row["Cl"]) * 3,
        "I": float(row["I"]) * 3,
    }
    amounts = {k: v for k, v in amounts.items() if v > 0}
    return Composition(amounts)


def composition_magpie(frame: pd.DataFrame) -> pd.DataFrame:
    from matminer.featurizers.composition import ElementProperty

    featurizer = ElementProperty.from_preset("magpie")
    rows = []
    for _, row in frame.iterrows():
        rows.append(featurizer.featurize(composition_formula(row)))
    magpie = pd.DataFrame(rows, columns=featurizer.feature_labels(), index=frame.index)
    return magpie.apply(pd.to_numeric, errors="coerce")


def composition_feature_tables(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    base = frame[COMP_FRACTIONS + ["Delta_HOMO_eV", "Delta_LOMO_eV"]].astype(float)
    physics = pd.concat([base, composition_physics(frame)], axis=1)
    descriptors = composition_magpie(frame)
    magpie = pd.concat([physics, descriptors], axis=1)
    bandgap_base = frame[COMP_FRACTIONS].astype(float)
    bandgap_physics = pd.concat([bandgap_base, composition_physics(frame)], axis=1)
    bandgap_magpie = pd.concat([bandgap_physics, descriptors], axis=1)
    return {
        "composition_deltas": base,
        "composition_deltas_physics": physics,
        "composition_deltas_physics_magpie": magpie,
        "composition_only": bandgap_base,
        "composition_physics": bandgap_physics,
        "composition_physics_magpie": bandgap_magpie,
    }


def htm_mols(smiles: pd.Series):
    from rdkit import Chem

    return [Chem.MolFromSmiles(s) for s in smiles.astype(str)]


def htm_representations(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    from rdkit.Chem import Descriptors, MACCSkeys, RDKFingerprint
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    mols = htm_mols(frame["canonical_smiles"])
    morgan_gen = GetMorganGenerator(radius=2, fpSize=2048)
    morgan = np.vstack([morgan_gen.GetCountFingerprintAsNumPy(mol) for mol in mols]).astype(float)
    rdkit_fp = np.vstack([
        np.frombuffer(RDKFingerprint(mol, fpSize=2048).ToBitString().encode(), "u1") - ord("0")
        for mol in mols
    ]).astype(float)
    maccs = np.vstack([
        np.frombuffer(MACCSkeys.GenMACCSKeys(mol).ToBitString().encode(), "u1") - ord("0")
        for mol in mols
    ]).astype(float)

    desc_rows = []
    names = [name for name, _ in Descriptors.descList]
    for mol in mols:
        values = []
        for name, func in Descriptors.descList:
            try:
                values.append(float(func(mol)))
            except Exception:
                values.append(np.nan)
        desc_rows.append(values)
    descriptors = np.asarray(desc_rows, dtype=float)
    combined = np.hstack([descriptors, morgan])
    return {
        "morgan_ecfp4_counts": morgan,
        "rdkit_topological": rdkit_fp,
        "maccs": maccs,
        "rdkit_2d": descriptors,
        "rdkit_2d_plus_morgan": combined,
    }


def _needs_scaling(name: str) -> bool:
    return name in {
        "Ridge",
        "Lasso",
        "ElasticNet",
        "KernelRidge",
        "SVR",
        "GaussianProcess",
    }


def make_pipeline(model_name: str, estimator, n_features: int, select_k: bool) -> Pipeline:
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(threshold=0.0)),
    ]
    if select_k and n_features > 40:
        steps.append(("select", SelectKBest(score_func=f_regression, k=min(40, n_features))))
    if _needs_scaling(model_name):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def param_grid(model_name: str, n_features: int, select_k: bool) -> dict:
    grid = {}
    if select_k and n_features > 40:
        grid["select__k"] = [20, 40]
    if model_name == "Ridge":
        grid["model__alpha"] = [0.1, 1.0, 10.0, 100.0]
    elif model_name == "Lasso":
        grid["model__alpha"] = [0.001, 0.01, 0.1]
    elif model_name == "ElasticNet":
        grid["model__alpha"] = [0.01, 0.1]
        grid["model__l1_ratio"] = [0.2, 0.8]
    elif model_name == "KernelRidge":
        grid["model__alpha"] = [0.1, 1.0, 10.0]
        grid["model__gamma"] = [0.01, 0.1]
    elif model_name == "SVR":
        grid["model__C"] = [1.0, 10.0, 100.0]
        grid["model__epsilon"] = [0.05, 0.1]
    elif model_name == "GaussianProcess":
        grid["model__alpha"] = [1e-6, 1e-3]
    elif model_name in {"RandomForest", "ExtraTrees"}:
        grid["model__max_depth"] = [3, 4]
        grid["model__min_samples_leaf"] = [2, 5]
    elif model_name == "GradientBoosting":
        grid["model__max_depth"] = [2, 3]
        grid["model__learning_rate"] = [0.05, 0.1]
    elif model_name == "XGBoost":
        grid["model__max_depth"] = [2, 3]
        grid["model__learning_rate"] = [0.05, 0.1]
    elif model_name == "LightGBM":
        grid["model__max_depth"] = [2, 3]
        grid["model__learning_rate"] = [0.05, 0.1]
    elif model_name == "CatBoost":
        grid["model__depth"] = [2, 3]
        grid["model__learning_rate"] = [0.05, 0.1]
    elif model_name == "TanimotoKernelRidge":
        grid["model__alpha"] = [0.1, 1.0, 10.0]
    return grid


def base_estimators(include_linear: bool) -> dict:
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    models = {}
    if include_linear:
        models["Ridge"] = Ridge(random_state=SEED)
        models["Lasso"] = Lasso(random_state=SEED, max_iter=20000)
        models["ElasticNet"] = ElasticNet(random_state=SEED, max_iter=20000)
        models["KernelRidge"] = KernelRidge(kernel="rbf")
    models["SVR"] = SVR(kernel="rbf", gamma="scale")
    models["GaussianProcess"] = GaussianProcessRegressor(
        kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-3),
        normalize_y=True,
        random_state=SEED,
        n_restarts_optimizer=0,
    )
    models["RandomForest"] = RandomForestRegressor(
        n_estimators=200, random_state=SEED, n_jobs=-1
    )
    models["ExtraTrees"] = ExtraTreesRegressor(
        n_estimators=200, random_state=SEED, n_jobs=-1
    )
    models["GradientBoosting"] = GradientBoostingRegressor(
        n_estimators=150, random_state=SEED
    )
    models["XGBoost"] = XGBRegressor(
        n_estimators=150,
        subsample=0.9,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
    )
    models["LightGBM"] = LGBMRegressor(
        n_estimators=150,
        min_child_samples=5,
        subsample=0.9,
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
    )
    models["CatBoost"] = CatBoostRegressor(
        iterations=150,
        random_state=SEED,
        verbose=False,
        thread_count=-1,
        allow_writing_files=False,
    )
    return models


class TanimotoKernelRidge(BaseEstimator, RegressorMixin):
    """Kernel ridge regression with the Tanimoto kernel on non-negative fingerprints."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.X_fit_ = X
        kernel = tanimoto_kernel(X, X)
        kernel.flat[:: kernel.shape[0] + 1] += float(self.alpha)
        self.dual_coef_ = np.linalg.solve(kernel, y)
        return self

    def predict(self, X):
        kernel = tanimoto_kernel(np.asarray(X, dtype=float), self.X_fit_)
        return kernel @ self.dual_coef_


def tanimoto_kernel(X, Y):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    overlap = X @ Y.T
    x_norm = np.sum(X * X, axis=1)[:, None]
    y_norm = np.sum(Y * Y, axis=1)[None, :]
    denom = x_norm + y_norm - overlap
    return np.divide(overlap, denom, out=np.zeros_like(overlap), where=denom > 0)


def fit_search(X, y, model_name, estimator, select_k: bool):
    pipe = make_pipeline(model_name, clone(estimator), X.shape[1], select_k)
    grid = param_grid(model_name, X.shape[1], select_k)
    if not grid:
        pipe.fit(X, y)
        return pipe, {}
    search = GridSearchCV(
        pipe,
        grid,
        cv=KFold(n_splits=3, shuffle=True, random_state=SEED),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def fit_member(X, y, model_name: str, select_k: bool):
    estimators = base_estimators(include_linear=True)
    if model_name == "TanimotoKernelRidge":
        estimator = TanimotoKernelRidge()
        select_k = False
    else:
        estimator = estimators[model_name]
    return fit_search(X, y, model_name, estimator, select_k)


class RepresentationEnsemble(BaseEstimator, RegressorMixin):
    """Voting or stacking ensemble whose members may use different representations.

    Stacking fits the Ridge meta-model on out-of-fold member predictions, then
    refits each member on the full training matrix.
    """

    def __init__(self, kind: str = "Voting"):
        self.kind = kind

    def fit_from_matrices(self, matrices, y, member_specs):
        y = np.asarray(y, dtype=float)
        matrices = [np.asarray(matrix, dtype=float) for matrix in matrices]
        self.member_specs = [
            (spec[0], spec[1], bool(spec[3]) and spec[1] != "TanimotoKernelRidge")
            for spec in member_specs
        ]
        self.member_params_ = []
        if self.kind == "Stacking":
            oof = np.zeros((len(y), len(self.member_specs)), dtype=float)
            splitter = KFold(n_splits=3, shuffle=True, random_state=SEED)
            for tr, te in splitter.split(np.zeros(len(y))):
                for j, ((_, model_name, select_k), X) in enumerate(zip(self.member_specs, matrices)):
                    fitted, _ = fit_member(X[tr], y[tr], model_name, select_k)
                    oof[te, j] = fitted.predict(X[te])
            self.meta_ = Ridge(alpha=1.0)
            self.meta_.fit(oof, y)
        else:
            self.meta_ = None
        self.fitted_ = []
        for (_, model_name, select_k), X in zip(self.member_specs, matrices):
            fitted, params = fit_member(X, y, model_name, select_k)
            self.fitted_.append(fitted)
            self.member_params_.append(params)
        return self

    def predict_from_matrices(self, matrices):
        preds = [
            model.predict(np.asarray(X, dtype=float))
            for model, X in zip(self.fitted_, matrices)
        ]
        stacked = np.column_stack(preds)
        if self.kind == "Voting":
            return stacked.mean(axis=1)
        return self.meta_.predict(stacked)

    def predict(self, representations):
        if isinstance(representations, dict):
            matrices = [representations[rep] for rep, _, _ in self.member_specs]
            return self.predict_from_matrices(matrices)
        raise TypeError("Pass a dict of representation name to feature matrix.")


@lru_cache(maxsize=None)
def representations(module):
    df = load_data(module)
    if module == "composition":
        return {k: v.to_numpy(dtype=float) for k, v in composition_feature_tables(df).items()}
    return {k: v for k, v in htm_representations(df).items() if not k.startswith("_")}


def prepare(module, target):
    """Return train/test representations, targets and training groups.

    For HTM, repeated measurements of one molecule in the training split are averaged.
    """
    df = load_data(module)
    reps = representations(module)
    y = df[spec(module, target)["column"]].to_numpy(dtype=float)
    g = groups(module, target, len(df))
    tr, te = split_indices(module, target, "train"), split_indices(module, target, "test")
    test = {k: v[te] for k, v in reps.items()}
    if module == "composition":
        return {k: v[tr] for k, v in reps.items()}, y[tr], test, y[te], np.asarray(g[tr])
    smiles = df["canonical_smiles"].to_numpy()[tr]
    train = {}
    for k, v in reps.items():
        table = pd.DataFrame(v[tr])
        cols = list(table.columns)
        table["smiles"] = smiles
        train[k] = table.groupby("smiles", sort=False)[cols].first().to_numpy(dtype=float)
    meta = pd.DataFrame({"smiles": smiles, "y": y[tr], "g": g[tr]}).groupby("smiles", sort=False)
    return train, meta["y"].mean().to_numpy(dtype=float), test, y[te], np.asarray(meta["g"].first().to_numpy())


def fit_predict(module, target, train, y, test):
    kind, chosen = MODELS[module][target]
    members = [(r, m, train[r], train[r].shape[1] > 40 and m != "TanimotoKernelRidge") for r, m in chosen]
    if kind == "single":
        r, m, X, sel = members[0]
        fitted, _ = fit_member(X, y, m, sel)
        fitted.representation_ = r
        return np.asarray(fitted.predict(test[r]), dtype=float), fitted
    model = RepresentationEnsemble(kind).fit_from_matrices([x[2] for x in members], y, members)
    return model.predict(test), model


def predict_saved(model, test):
    """Score a model saved by train_<module>.py."""
    if hasattr(model, "member_specs"):
        return model.predict(test)
    return np.asarray(model.predict(test[model.representation_]), dtype=float)


def outer_folds(n):
    return list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(np.zeros(n)))


def cross_validate(module, target, reps, y, folds):
    rows = []
    for i, (tr, te) in enumerate(folds):
        pred, _ = fit_predict(module, target, {k: v[tr] for k, v in reps.items()}, y[tr],
                              {k: v[te] for k, v in reps.items()})
        rows.append({"fold": i, **regression_metrics(y[te], pred)})
        show(f"  fold {i + 1}/{len(folds)}", {k: v for k, v in rows[-1].items() if k != "fold"})
    return rows


def select_model(module, target, reps, y):
    """Repeat the full model search: every representation x estimator, then ensembles of the best three."""
    if module == "composition":
        names = [r for r in reps if ("deltas" in r) != (target == "bandgap")]
    else:
        names = list(reps)
    folds, scores = outer_folds(len(y)), []

    def score(kind, members):
        saved, MODELS[module][target] = MODELS[module][target], (kind, members)
        print(f"{kind}: {members}", flush=True)
        rows = cross_validate(module, target, reps, y, folds)
        MODELS[module][target] = saved
        return np.mean([r["RMSE"] for r in rows]), np.mean([r["MAE"] for r in rows])

    for r in names:
        models = list(base_estimators(include_linear=module == "composition"))
        if r in ("morgan_ecfp4_counts", "rdkit_topological", "maccs"):
            models.append("TanimotoKernelRidge")
        for m in models:
            scores.append((*score("single", [(r, m)]), (r, m)))
    scores.sort(key=lambda s: s[:2])
    top = [s[2] for s in scores[:3]]
    best = (scores[0][0], ("single", top[:1]))
    for kind in (["Stacking", "Voting"] if module == "htm" else ["Stacking"]):
        rmse, _ = score(kind, top)
        if rmse < best[0]:
            best = (rmse, (kind, top))
    print("Selected:", best[1])
    MODELS[module][target] = best[1]


def run(module):
    import joblib
    targets = list(REGISTRY[module]["targets"])
    ap = argparse.ArgumentParser(description=f"Train the {module} models on the saved split.")
    ap.add_argument("--target", choices=targets, help="default: all targets")
    ap.add_argument("--search", action="store_true", help="repeat the full model search (slow)")
    ap.add_argument("--out", default=str(OUTPUT_DIR / module))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in [a.target] if a.target else targets:
        train, y, test, y_test, _ = prepare(module, t)
        if a.search:
            select_model(module, t, train, y)
        pred, model = fit_predict(module, t, train, y, test)
        show(f"{module}/{t}", regression_metrics(y_test, pred))
        joblib.dump(model, out / f"{t}.pkl")
