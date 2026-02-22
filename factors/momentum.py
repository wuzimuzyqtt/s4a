"""
Momentum factors: past N-day return, volatility (e.g. 20d).
Input: prices DataFrame (date, symbol, close, ...). Output: same key cols + factor columns.
"""
from pathlib import Path

import pandas as pd
import yaml

from data.schema import PROJECT_ROOT, DATE, SYMBOL, CLOSE


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_momentum(prices: pd.DataFrame, windows: list = None) -> pd.DataFrame:
    if windows is None:
        windows = [5, 20]
    prices = prices.sort_values([SYMBOL, DATE]).copy()
    result = []
    for symbol, g in prices.groupby(SYMBOL):
        g = g.sort_values(DATE).reset_index(drop=True)
        row_base = g[[DATE, SYMBOL]].copy()
        for w in windows:
            row_base[f"ret_{w}d"] = g[CLOSE].pct_change(w).shift(1)
            row_base[f"vol_{w}d"] = g[CLOSE].pct_change().rolling(w, min_periods=1).std().shift(1)
        result.append(row_base)
    return pd.concat(result, ignore_index=True)


if __name__ == "__main__":
    config = load_config()
    prices = pd.read_parquet(PROJECT_ROOT / config["paths"]["prices"])
    prices[DATE] = pd.to_datetime(prices[DATE])
    mom = compute_momentum(prices)
    print(mom.head())
