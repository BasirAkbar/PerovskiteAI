"""Training code for the HTM structure models (leakage-safe pipeline behind Table S7).

Split: GroupShuffleSplit by canonical SMILES, 15% test, seed 42. Hyperparameters are tuned by
3-fold grid search on the training split. By default the selected model family is refitted;
--search repeats the full selection.

Usage: python scripts/train_htm.py [--target NAME] [--search]
"""
import sys
sys.dont_write_bytecode = True

from nested_pipeline import run

if __name__ == "__main__":
    run("htm")
