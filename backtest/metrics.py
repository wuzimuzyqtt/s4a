"""
Backtest metrics: annualized return, Sharpe, max drawdown, win rate (from equity curve).
"""
import numpy as np
import pandas as pd


def compute_metrics(equity_curve: pd.DataFrame) -> dict:
    """
    equity_curve: DataFrame with date, portfolio_value, daily_return.
    Returns dict with total_return, annual_return, sharpe, max_drawdown, win_rate.
    """
    if equity_curve is None or len(equity_curve) < 2:
        return {}
    eq = equity_curve.copy()
    if "daily_return" not in eq.columns and "portfolio_value" in eq.columns:
        eq["daily_return"] = eq["portfolio_value"].pct_change()
    ret = eq["daily_return"].dropna()
    if ret.empty:
        return {}
    total = (1 + ret).prod() - 1
    n_days = len(ret)
    annual = (1 + total) ** (252 / max(n_days, 1)) - 1 if n_days else 0
    sharpe = (ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0
    cum = (1 + ret).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    max_dd = dd.min()
    win_rate = (ret > 0).mean() if len(ret) else 0
    return {
        "total_return": total,
        "annual_return": annual,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "n_days": n_days,
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from backtest.engine import run_backtest_from_config
    from data.schema import PROJECT_ROOT
    config = None
    try:
        import yaml
        with open(PROJECT_ROOT / "config" / "default.yaml") as f:
            config = yaml.safe_load(f)
    except Exception:
        pass
    if config:
        eq = run_backtest_from_config(config)
        print(compute_metrics(eq))
