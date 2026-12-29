"""Training code for the composition discovery models.

Split: random 85/15, seed 42. Hyperparameters are tuned by 3-fold grid search on the training split.
By default the preset model family is fitted; --search repeats the full selection.

Usage: python scripts/train_composition.py [--target NAME] [--search]
"""
import sys
sys.dont_write_bytecode = True

from nested_pipeline import run

if __name__ == "__main__":
    run("composition")
