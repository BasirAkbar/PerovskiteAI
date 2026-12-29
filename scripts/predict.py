"""Predict with a released PerovskiteAI model.

Usage:
  python scripts/predict.py --module pce --target pce --input examples/pce_pce.csv --output predictions.csv
  python scripts/predict.py --list
  python scripts/predict.py --module sofc --target bandgap --show-inputs

The input CSV must contain exactly the required columns, in the required order and units.
Classifiers return the predicted class and class probabilities.
Regressors return the prediction and an interval of +/- 2 x test RMSE.
"""
import argparse
import json
import sys
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from common import REGISTRY, ROOT, features, load_data, load_model, predict_values, spec, to_tensor_input, transformer_proba

INF = np.inf
SUNS = ["0.10", "0.18", "0.32", "0.56", "1.00"]
RECOMBINATION_RANGES = {  # training range of each input, in training units
    "n": (0.972412488386501, 2.0995423939907227),
    "Voc1.00": (0.5151, 1.3913),
    "Jsc1.00": (-219.2464, -100.1596),
    "FF1.00": (0.35, 0.9094),
    "GB_tr": (-999986829990848.0, 0.0),
    "R2w": (0.9980000496019444, 1.0),
    "Voc0.10": (0.4001, 1.3327),
    "Jsc0.10": (-21.9247, -8.0184),
    "FF0.10": (0.2101, 0.9066),
    "Voc0.18": (0.4288, 1.3473),
    "Jsc0.18": (-38.9882, -14.6552),
    "FF0.18": (0.2239999999999999, 0.9073),
    "Voc0.32": (0.4572, 1.362),
    "Jsc0.32": (-69.3318, -27.3779),
    "FF0.32": (0.2572, 0.908),
    "Voc0.56": (0.4859, 1.3766),
    "Jsc0.56": (-123.2914, -53.0869),
    "FF0.56": (0.3055, 0.9087),
}


def fail(msg):
    sys.exit(f"Input error: {msg}")


def rules(module, target):
    """column -> (unit, lower, upper, lower_inclusive, kind)."""
    out = {}
    for c in features(module):
        r = ("as in dataset", -INF, INF, True, "num")
        if module == "recombination":
            if c == "n":
                r = ("-", 0, INF, False, "num")
            elif c == "GB_tr":
                r = ("as in dataset, non-negative", 0, INF, True, "num")
            elif c == "R2w":
                r = ("-", 0, 1, True, "num")
            elif c.startswith("Voc"):
                r = ("V", 0, INF, False, "num")
            elif c.startswith("Jsc"):
                r = ("mA/cm2", 0, 100, False, "num")
            else:
                r = ("fraction", 0, 1, True, "num")
        elif module == "pce":
            r = ("label code or category name", 0, INF, True, "cat") if features(module).index(c) < 12 else ("fraction", 0, 1, True, "num")
        elif module == "hysteresis":
            r = {"scan_speed": ("mV/s", 0, INF, False, "num"), "PCE": ("%", 0, 100, True, "num"),
                 "Voc": ("V", 0, 5, True, "num"), "Jsc": ("mA/cm2", 0, 100, True, "num"),
                 "FF": ("fraction", 0, 2, True, "num")}.get(c, ("binary 0/1", 0, 1, True, "bin"))
        elif c.startswith("fraction_"):
            r = ("atomic fraction", 0, 1, True, "num")
        elif c.startswith(("stoich_", "valence_")):
            r = ("matminer descriptor", 0, INF, True, "num")
        else:
            r = ("matminer descriptor", -INF, INF, True, "num")
        out[c] = r
    return out


def bounds(lo, hi, incl):
    return f"{'[' if incl else '('}{lo:g}, {hi:g}{']' if hi < INF else ')'}"


def composition_features(formulas, cols):
    from matminer.featurizers.composition import BandCenter, ElementFraction, ElementProperty, Stoichiometry, ValenceOrbital
    from pymatgen.core import Composition
    makers = [("magpie_", ElementProperty.from_preset("magpie")), ("stoich_", Stoichiometry()),
              ("valence_", ValenceOrbital()), ("fraction_", ElementFraction()), ("band_", BandCenter())]
    rows = []
    for f in formulas:
        try:
            comp = Composition(str(f))
            row = {p + l: v for p, m in makers for l, v in zip(m.feature_labels(), m.featurize(comp))}
        except Exception as err:
            fail(f"cannot featurize formula '{f}': {err}")
        rows.append([row[c] for c in cols])
    return pd.DataFrame(rows, columns=cols)


def encode(col, values, classes):
    out = []
    for v in values:
        s = str(v).strip()
        try:
            num = float(s)
        except ValueError:
            num = None
        if num is not None:
            if num != int(num) or not 0 <= num < len(classes):
                fail(f"{col}: code {s} is outside 0-{len(classes) - 1}")
            out.append(num)
        elif s in classes:
            out.append(float(classes.index(s)))
        else:
            fail(f"{col}: unknown category '{s}' (see models/pce/pce_label_encoder.json)")
    return np.array(out)


def validate(module, target, df):
    cols = features(module)
    given = list(df.columns)
    missing = [c for c in cols if c not in given]
    extra = [c for c in given if c not in cols]
    if missing:
        fail(f"missing {len(missing)} required column(s): {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    if extra:
        fail(f"unexpected column(s): {', '.join(extra[:10])}")
    if given != cols:
        i = next(i for i, (a, b) in enumerate(zip(given, cols)) if a != b)
        fail(f"columns are out of order: position {i + 1} should be '{cols[i]}', found '{given[i]}'")
    e = spec(module, target)
    enc = json.loads((ROOT / e["encoder"]).read_text(encoding="utf-8")) if "encoder" in e else {}
    X = np.empty(df.shape)
    for j, (c, (unit, lo, hi, incl, kind)) in enumerate(rules(module, target).items()):
        if kind == "cat":
            X[:, j] = encode(c, df[c], enc[c])
            continue
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(v).all():
            fail(f"{c}: missing or non-numeric value in data row {int(np.argmin(np.isfinite(v))) + 1}")
        ok = ((v >= lo - 1e-9) if incl else (v > lo)) & (v <= hi + 1e-9)
        if kind == "bin":
            ok &= np.isin(v, (0, 1))
        if not ok.all():
            i = int(np.argmin(ok))
            fail(f"{c} = {v[i]:g} in data row {i + 1}; expected unit '{unit}' in range {bounds(lo, hi, incl)}")
        X[:, j] = v
    return X


def warn(msg):
    print(f"Warning: {msg}", file=sys.stderr)


def convert_recombination(X):
    """Web-server unit handling: Jsc in mA/cm2 -> A/m2 (negative); GB_tr -> stored negative sign."""
    cols = features("recombination")
    ix = {c: i for i, c in enumerate(cols)}
    voc = X[:, [ix["Voc" + s] for s in SUNS]]
    jsc = X[:, [ix["Jsc" + s] for s in SUNS]]
    if (np.diff(voc, axis=1) < 0).any():
        warn("Voc does not increase with light intensity; the input may be outside the training domain.")
    ratio = jsc / jsc[:, [-1]] / np.array([float(s) for s in SUNS])
    if (np.abs(ratio - 1) > 0.3).any():
        warn("Jsc is not approximately proportional to light intensity; the input may be outside the training domain.")
    X = X.copy()
    for c, i in ix.items():
        if c.startswith("Jsc"):
            X[:, i] *= -10.0
        elif c == "GB_tr":
            X[:, i] = -np.abs(X[:, i])
    r = RECOMBINATION_RANGES
    return X, np.array([r[c][0] for c in cols]), np.array([r[c][1] for c in cols])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module")
    ap.add_argument("--target")
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--list", action="store_true", help="list available models")
    ap.add_argument("--show-inputs", action="store_true", help="print required columns, units and accepted ranges")
    a = ap.parse_args()

    available = [(m, t) for m, M in REGISTRY.items() for t, e in M["targets"].items() if "model" in e]
    if a.list:
        for m, t in available:
            print(f"{m:15s} {t}")
        return
    if not a.module or not a.target:
        ap.error("--module and --target are required")
    if a.target not in REGISTRY.get(a.module, {}).get("targets", {}):
        ap.error("unknown module/target; run with --list")
    e = spec(a.module, a.target)
    if a.show_inputs:
        for c, (unit, lo, hi, incl, _) in rules(a.module, a.target).items():
            print(f"{c}\t{unit}\t{bounds(lo, hi, incl)}")
        return
    if not a.input or not a.output:
        ap.error("--input and --output are required")
    if (a.module, a.target) not in available:
        load_model(a.module, a.target)  # exits with an explanation

    df = pd.read_csv(a.input, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if df.empty:
        fail("the input file has no rows")
    cols = features(a.module)
    if a.module in ("sofc", "lead_free") and list(df.columns) == ["formula"]:
        df = composition_features(df["formula"], cols)
    X = validate(a.module, a.target, df)

    if a.module == "recombination":
        X, lo, hi = convert_recombination(X)
    else:
        ref = load_data(a.module)[cols].to_numpy(dtype=float)
        lo, hi = ref.min(0), ref.max(0)
    tol = 1e-6 * np.maximum(1, np.abs(hi - lo))
    outside = [c for c, o in zip(cols, ((X < lo - tol) | (X > hi + tol)).any(0)) if o]
    if outside:
        warn(f"outside the training range: {', '.join(outside[:10])}{' ...' if len(outside) > 10 else ''}")

    model, scaler = load_model(a.module, a.target)
    if "classes" in e:
        P = transformer_proba(model, to_tensor_input(scaler, X))
        names = e["classes"]
        out = pd.DataFrame({"predicted_label": P.argmax(1), "predicted_class": [names[i] for i in P.argmax(1)]})
        for i, n in enumerate(names):
            out[f"prob_{n}"] = P[:, i]
    else:
        p = predict_values(a.module, model, scaler, X)
        half = 2 * e["test"]["RMSE"]
        out = pd.DataFrame({"prediction": p, "plus_minus_2xRMSE": half, "lower": p - half, "upper": p + half, "unit": e["unit"]})
    out.to_csv(a.output, index=False)
    print(f"Wrote {len(out)} prediction(s) to {a.output}")


if __name__ == "__main__":
    main()
