"""Hold-out test metrics for the recombination-loss Transformer.

Usage: python scripts/evaluate_recombination.py [--data PATH_TO_CSV]
"""
import argparse
import sys
sys.dont_write_bytecode = True

from common import load_data, load_model, multiclass_metrics, show, spec, split_indices, to_tensor_input, transformer_proba, xy

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", help="path to the recombination CSV")
    a = ap.parse_args()
    X, y = xy("recombination", "recombination_type", load_data("recombination", a.data))
    te = split_indices("recombination", "recombination_type", "test")
    model, scaler = load_model("recombination", "recombination_type")
    pred = transformer_proba(model, to_tensor_input(scaler, X[te])).argmax(1)
    overall, per_class, cm = multiclass_metrics(y[te].astype(int), pred, spec("recombination", "recombination_type")["classes"])
    show(f"recombination/recombination_type (n_test={len(te)})", overall)
    print(per_class.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(cm)
    print("manuscript Table 4 accuracy=0.88")
