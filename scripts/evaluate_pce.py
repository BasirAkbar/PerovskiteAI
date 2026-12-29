"""Hold-out test metrics (R2, MAE, RMSE) for the pce module.

Usage: python scripts/evaluate_pce.py [--target NAME]
"""
import sys
sys.dont_write_bytecode = True

from common import run_evaluation

if __name__ == "__main__":
    run_evaluation("pce")
