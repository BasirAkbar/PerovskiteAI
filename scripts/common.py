"""Shared helpers for loading data, splits and models, and for computing metrics."""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = json.loads((ROOT / "scripts" / "model_registry.json").read_text(encoding="utf-8"))
OUTPUT_DIR = ROOT / "outputs"


def spec(module, target):
    return REGISTRY[module]["targets"][target]


def features(module):
    return list(REGISTRY[module]["features"])


def data_path(module):
    return ROOT / "data" / module / f"{module}_v1.0.csv"


def load_data(module, path=None):
    path = Path(path) if path else data_path(module)
    if not path.exists():
        url = REGISTRY[module].get("data_url")
        if url:
            sys.exit(f"Dataset not found: {path}\nDownload it from {url}\n"
                     f"and save it as {data_path(module).relative_to(ROOT).as_posix()} or pass --data PATH.")
        sys.exit(f"Dataset not found: {path}")
    if module == "recombination":
        cols = features(module) + ["label"]
        return pd.read_csv(path, usecols=cols)[cols].dropna().reset_index(drop=True)
    return pd.read_csv(path)


def load_split(module, target):
    return pd.read_csv(ROOT / "splits" / module / f"{target}_split.csv",
                       dtype={"group": str}, keep_default_na=False)


def split_indices(module, target, *sets):
    """Row indices of the requested sets, in the order used during training."""
    s = load_split(module, target)
    return np.concatenate([s.loc[s["set"] == name, "row_index"].to_numpy(dtype=int) for name in sets])


def groups(module, target, n_rows):
    s = load_split(module, target)
    g = np.empty(n_rows, dtype=object)
    g[s["row_index"].to_numpy(dtype=int)] = s["group"].to_numpy(dtype=object)
    return g


def xy(module, target, df=None):
    df = load_data(module) if df is None else df
    return df[features(module)].to_numpy(dtype=float), df[spec(module, target)["column"]].to_numpy(dtype=float)


def load_model(module, target, model_file=None):
    import joblib
    e = spec(module, target)
    if model_file:
        path = Path(model_file)
    elif "model" in e:
        path = ROOT / e["model"]
    elif "external_model" in e:
        sys.exit(f"{module}/{target} is hosted outside this repository. Download {e['external_model']} "
                 f"and pass --model-file PATH.")
    else:
        sys.exit(f"{module}/{target} is not included in this release (see README).")
    if module == "recombination":
        model = load_transformer(path)
    else:
        model = joblib.load(path)
    scaler = joblib.load(ROOT / e["scaler"]) if "scaler" in e else None
    return model, scaler


def model_input(module, X, scaler):
    if scaler is not None:
        X = scaler.transform(X)
    if module == "hysteresis":  # this model was fitted on a named DataFrame
        return pd.DataFrame(X, columns=features(module))
    return X


def predict_values(module, model, scaler, X):
    return np.asarray(model.predict(model_input(module, X, scaler)), dtype=float).ravel()


# ---------------------------------------------------------------- metrics
def regression_metrics(y, p):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {"R2": float(r2_score(y, p)), "MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p)))}


def binary_metrics(y, p):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, matthews_corrcoef
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, p)),
            "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
            "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
            "MCC": float(matthews_corrcoef(y, p))}


def multiclass_metrics(y, p, names):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, matthews_corrcoef
    cm = confusion_matrix(y, p, labels=list(range(len(names)))).astype(float)
    rows = []
    for c, name in enumerate(names):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sens, spec_ = tp / (tp + fn), tn / (tn + fp)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        rows.append({"class": name, "sensitivity": sens, "specificity": spec_,
                     "MCC": (tp * tn - fp * fn) / den if den else 0.0,
                     "balanced_accuracy": (sens + spec_) / 2})
    overall = {"accuracy": float(accuracy_score(y, p)),
               "balanced_accuracy": float(balanced_accuracy_score(y, p)),
               "MCC": float(matthews_corrcoef(y, p))}
    return overall, pd.DataFrame(rows), cm.astype(int)


def show(title, metrics):
    print(title + ": " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


# ---------------------------------------------------------------- command-line drivers
def run_evaluation(module):
    targets = REGISTRY[module]["targets"]
    ap = argparse.ArgumentParser(description=f"Hold-out test metrics for the {module} module.")
    ap.add_argument("--target", choices=list(targets), help="default: every included model")
    ap.add_argument("--model-file", help="path to an externally hosted model file (requires --target)")
    a = ap.parse_args()
    if a.model_file and not a.target:
        ap.error("--model-file requires --target")
    chosen = [a.target] if a.target else [t for t, e in targets.items() if "model" in e]
    if not chosen:
        sys.exit(f"No {module} model is included in this release. Use scripts/train_{module}.py or "
                 f"scripts/cross_validation.py, or pass --target and --model-file.")
    df = load_data(module)
    for t in chosen:
        model, scaler = load_model(module, t, a.model_file)
        if module in ("composition", "htm"):
            from nested_pipeline import predict_saved, prepare
            _, _, test, y_test, _ = prepare(module, t)
            show(f"{module}/{t} (n_test={len(y_test)})", regression_metrics(y_test, predict_saved(module, t, model, test)))
            continue
        X, y = xy(module, t, df)
        te = split_indices(module, t, "test")
        m = regression_metrics(y[te], predict_values(module, model, scaler, X[te]))
        show(f"{module}/{t} (n_test={len(te)})", m)
        print(f"  manuscript Table 3 R2={spec(module, t)['manuscript'][0]}")


def run_training(module, build):
    """Fit the fixed-hyperparameter estimator on the saved split and report test metrics."""
    import joblib
    from sklearn.preprocessing import StandardScaler
    targets = list(REGISTRY[module]["targets"])
    ap = argparse.ArgumentParser(description=f"Train the {module} models on the saved split.")
    ap.add_argument("--target", choices=targets, help="default: all targets")
    ap.add_argument("--out", default=str(OUTPUT_DIR / module), help="output folder for fitted models")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_data(module)
    for t in [a.target] if a.target else targets:
        X, y = xy(module, t, df)
        tr, te = split_indices(module, t, "train", "validation"), split_indices(module, t, "test")
        scaler = None
        if spec(module, t)["scale"]:
            scaler = StandardScaler().fit(X[tr])
            joblib.dump(scaler, out / f"{t}_scaler.pkl")
        model = build(t)
        model.fit(model_input(module, X[tr], scaler), y[tr])
        show(f"{module}/{t}", regression_metrics(y[te], predict_values(module, model, scaler, X[te])))
        joblib.dump(model, out / f"{t}.pkl")


# ---------------------------------------------------------------- transformer
def build_transformer(n_features=18, n_classes=3, embed_dim=64):
    import torch
    from torch import nn

    class TransformerBlock(nn.Module):
        def __init__(self, dim, heads, ff, dropout=0.1):
            super().__init__()
            self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.ffn = nn.Sequential(nn.Linear(dim, ff), nn.ReLU(), nn.Linear(ff, dim))
            self.layernorm1 = nn.LayerNorm(dim)
            self.layernorm2 = nn.LayerNorm(dim)
            self.dropout1 = nn.Dropout(dropout)
            self.dropout2 = nn.Dropout(dropout)

        def forward(self, x):
            att, _ = self.attention(x, x, x)
            h = self.layernorm1(x + self.dropout1(att))
            return self.layernorm2(h + self.dropout2(self.ffn(h)))

    class TransformerModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Linear(1, embed_dim)
            self.transformer1 = TransformerBlock(embed_dim, 4, 128)
            self.transformer2 = TransformerBlock(embed_dim, 4, 128)
            self.global_pool = nn.AdaptiveAvgPool1d(1)
            self.fc1 = nn.Linear(embed_dim, 128)
            self.dropout = nn.Dropout(0.1)
            self.fc2 = nn.Linear(128, n_classes)

        def forward(self, x):
            x = self.transformer2(self.transformer1(self.embedding(x)))
            x = self.global_pool(x.transpose(1, 2)).squeeze(-1)
            return self.fc2(self.dropout(torch.relu(self.fc1(x))))

    return TransformerModel()


def load_transformer(path):
    import torch
    model = build_transformer()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def to_tensor_input(scaler, X):
    return scaler.transform(X).reshape(-1, X.shape[1], 1).astype(np.float32)


def transformer_proba(model, Z, batch=8192):
    import torch
    device = next(model.parameters()).device
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(Z), batch):
            out.append(torch.softmax(model(torch.from_numpy(Z[i:i + batch]).to(device)), dim=1).cpu().numpy())
    return np.concatenate(out)
