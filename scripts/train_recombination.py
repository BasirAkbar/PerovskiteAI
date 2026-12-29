"""Training code for the 18-input recombination-loss Transformer.

Split: predefined 75/25 partition; 10% of the training part is validation (stratified, seed 42).
Adam (lr 1e-4), batch 256, up to 50 epochs, early stopping (patience 5) and
ReduceLROnPlateau (factor 0.5, patience 2) on validation loss, gradient clipping 1.0, seed 42.

Usage: python scripts/train_recombination.py [--data PATH_TO_CSV]
"""
import argparse
import copy
import random
import sys
from pathlib import Path
sys.dont_write_bytecode = True

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import (OUTPUT_DIR, build_transformer, load_data, multiclass_metrics, show, spec,
                    split_indices, to_tensor_input, transformer_proba, xy)

SEED, BATCH_SIZE, LR, N_EPOCHS, PATIENCE = 42, 256, 1e-4, 50, 5


def set_seed(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def loader(Z, y, shuffle):
    return DataLoader(TensorDataset(torch.from_numpy(Z), torch.from_numpy(y)), batch_size=BATCH_SIZE, shuffle=shuffle)


def run_epoch(model, dl, loss_fn, device, opt=None):
    train = opt is not None
    model.train(train)
    total, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = loss_fn(out, yb)
            if train:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)
    return total / n, correct / n


def fit(X_tr, y_tr, X_val, y_val, n_epochs=N_EPOCHS):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = StandardScaler().fit(X_tr)
    dl_tr = loader(to_tensor_input(scaler, X_tr), y_tr, True)
    dl_val = loader(to_tensor_input(scaler, X_val), y_val, False)
    set_seed()
    model = build_transformer().to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    best, wait, state = float("inf"), 0, None
    for ep in range(n_epochs):
        tl, ta = run_epoch(model, dl_tr, loss_fn, device, opt)
        vl, va = run_epoch(model, dl_val, loss_fn, device)
        sched.step(vl)
        print(f"epoch {ep + 1:2d}  train loss {tl:.4f} acc {ta:.4f}  val loss {vl:.4f} acc {va:.4f}", flush=True)
        if vl < best:
            best, wait, state = vl, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(state)
    return model.eval(), scaler


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the recombination Transformer.")
    ap.add_argument("--data", help="path to the recombination CSV")
    ap.add_argument("--out", default=str(OUTPUT_DIR / "recombination"))
    a = ap.parse_args()
    mod, tgt = "recombination", "recombination_type"
    X, y = xy(mod, tgt, load_data(mod, a.data))
    y = y.astype(np.int64)
    tr, va, te = (split_indices(mod, tgt, s) for s in ("train", "validation", "test"))
    model, scaler = fit(X[tr], y[tr], X[va], y[va])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / f"{tgt}.pth")
    joblib.dump(scaler, out / f"{tgt}_scaler.pkl")
    pred = transformer_proba(model, to_tensor_input(scaler, X[te])).argmax(1)
    overall, per_class, _ = multiclass_metrics(y[te], pred, spec(mod, tgt)["classes"])
    show(f"{mod}/{tgt}", overall)
    print(per_class.to_string(index=False))
