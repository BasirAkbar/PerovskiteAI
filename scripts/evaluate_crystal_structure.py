"""Hold-out test metrics (R2, MAE, RMSE) for the crystal_structure module.

Usage: python scripts/evaluate_crystal_structure.py [--target NAME]
"""
import sys
sys.dont_write_bytecode = True

from common import run_evaluation

if __name__ == "__main__":
    run_evaluation("crystal_structure")
