"""
Run backtest from current strategy and model. Requires signals.parquet (run strategy first).
Run from project root: python scripts/run_backtest.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from strategy.rules import generate_signals
from backtest.engine import run_backtest_from_config
from backtest.metrics import compute_metrics


def main():
    print("1. Generating signals from model...")
    generate_signals()
    print("2. Running backtest...")
    eq = run_backtest_from_config()
    m = compute_metrics(eq)
    print("Metrics:", m)


if __name__ == "__main__":
    main()
