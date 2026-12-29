"""Hold-out test metrics for an RP/DJ classifier (0 = RP, 1 = DJ; DJ is the positive class).

No split file is provided for RP/DJ; train_rp_dj.py creates a stratified 80/20 split (seed 42).
To score a model you trained, pass --model-file and the --seed used by train_rp_dj.py.
"""
import argparse
import sys
sys.dont_write_bytecode = True

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from common import binary_metrics, load_model, show, xy

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-file")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if not a.model_file:
        sys.exit("No rp_dj model is included in this release. Use scripts/train_rp_dj.py or scripts/cross_validation.py.")
    model, _ = load_model("rp_dj", "phase", a.model_file)
    X, y = xy("rp_dj", "phase")
    y = y.astype(int)
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=a.seed, stratify=y)
    pred = model.predict(X_te)
    show("rp_dj/phase", binary_metrics(y_te, pred))
    print(confusion_matrix(y_te, pred, labels=[0, 1]))
