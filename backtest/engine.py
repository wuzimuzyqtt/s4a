"""
Backtest engine: daily rebalance from (date, symbol, weight) signals + prices. Single-asset weights.
"""
from pathlib import Path

import pandas as pd
import numpy as np
import yaml

from data.schema import PROJECT_ROOT, DATE, SYMBOL, CLOSE


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_backtest(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    initial_capital: float = 1_000_000,
    cost_bps: float = 10,
) -> pd.DataFrame:
    """
    prices: date, symbol, close. signals: date, symbol, weight (-1 to 1).
    Returns DataFrame with date, portfolio_value, daily_return, cash, positions.
    """
    prices = prices.copy()
    prices[DATE] = pd.to_datetime(prices[DATE])
    signals = signals.copy()
    signals[DATE] = pd.to_datetime(signals[DATE])
    cost = cost_bps / 10000.0

    dates = sorted(prices[DATE].unique())
    cash = initial_capital
    positions = {}  # symbol -> shares
    equity_curve = []

    for d in dates:
        day_prices = prices[prices[DATE] == d].set_index(SYMBOL)[CLOSE]
        day_sigs = signals[signals[DATE] == d].set_index(SYMBOL)["weight"]

        mv = sum(positions.get(s, 0) * day_prices.get(s, 0) for s in positions if s in day_prices.index)
        total = cash + mv

        active = day_sigs[day_sigs != 0]
        # Close positions for symbols not in today's signal
        for sym in list(positions.keys()):
            if positions[sym] != 0 and (sym not in active.index or active.get(sym, 0) == 0):
                if sym in day_prices.index:
                    cash += positions[sym] * day_prices[sym] * (1 - cost)
                positions[sym] = 0

        if len(active) == 0:
            mv = sum(positions.get(s, 0) * day_prices.get(s, 0) for s in positions if s in day_prices.index)
            equity_curve.append({"date": d, "portfolio_value": cash + mv, "cash": cash})
            continue

        w_sum = active.abs().sum()
        for sym in active.index:
            w = active[sym]
            price = day_prices.get(sym)
            if price is None or price <= 0 or w_sum == 0:
                continue
            target_val = total * (w / w_sum)
            current_val = positions.get(sym, 0) * price
            trade_val = target_val - current_val
            trade_shares = trade_val / price
            if abs(trade_shares) < 1e-6:
                continue
            cost_trade = abs(trade_val) * cost
            cash -= trade_val + cost_trade
            positions[sym] = positions.get(sym, 0) + trade_shares

        mv = sum(positions.get(s, 0) * day_prices.get(s, 0) for s in positions if s in day_prices.index)
        total = cash + mv
        equity_curve.append({"date": d, "portfolio_value": total, "cash": cash})

    eq = pd.DataFrame(equity_curve)
    eq["daily_return"] = eq["portfolio_value"].pct_change()
    return eq


def run_backtest_from_config(config: dict = None) -> pd.DataFrame:
    """Load prices and signals from config paths, run backtest, save results."""
    if config is None:
        config = load_config()
    prices = pd.read_parquet(PROJECT_ROOT / config["paths"]["prices"])
    signals_path = PROJECT_ROOT / config["paths"]["data_dir"] / "signals.parquet"
    if not signals_path.exists():
        raise FileNotFoundError("Run strategy.generate_signals() first.")
    signals = pd.read_parquet(signals_path)
    bt_cfg = config.get("backtest", {})
    capital = bt_cfg.get("initial_capital", 1_000_000)
    cost_bps = bt_cfg.get("cost_bps", 10)
    result = run_backtest(prices, signals, initial_capital=capital, cost_bps=cost_bps)
    out_dir = PROJECT_ROOT / config["paths"]["backtest_results"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "latest.parquet"
    result.to_parquet(out_path, index=False)
    print(f"Backtest saved to {out_path}")
    return result


if __name__ == "__main__":
    run_backtest_from_config()
