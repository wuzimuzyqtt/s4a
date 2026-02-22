"""
Full pipeline: pull data -> targets -> factors -> train (optional).
Run from project root: python scripts/run_pipeline.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.pull.prices import fetch_prices
from data.pull.news import fetch_news
from data.pull.fundamentals import fetch_fundamentals
from targets.compute import compute_targets
from factors.registry import build_factor_table
from models.train import train_model


def main():
    print("1. Fetching prices...")
    fetch_prices()
    print("2. Fetching news...")
    try:
        fetch_news()
    except Exception as e:
        print("News fetch failed:", e)
    print("3. Fetching fundamentals (optional)...")
    fetch_fundamentals()
    print("4. Computing targets...")
    compute_targets()
    print("5. Building factor table...")
    build_factor_table()
    print("6. Training model...")
    train_model()
    print("Done.")


if __name__ == "__main__":
    main()
