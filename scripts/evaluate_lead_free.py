"""Hold-out test metrics (R2, MAE, RMSE) for the lead_free module.

Usage: python scripts/evaluate_lead_free.py [--target NAME]
"""
import sys
sys.dont_write_bytecode = True

from common import run_evaluation

if __name__ == "__main__":
    run_evaluation("lead_free")
