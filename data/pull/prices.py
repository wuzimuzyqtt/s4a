"""
Pull daily OHLC from Alpaca (or fallback). Output: DataFrame with date, symbol, open, high, low, close, volume.
"""
import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml

from ..schema import PROJECT_ROOT, DATE, SYMBOL, OPEN, HIGH, LOW, CLOSE, VOLUME

try:
    from alpaca.data import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
except ImportError:
    StockHistoricalDataClient = None
    StockBarsRequest = None
    TimeFrame = None


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_prices(config: dict = None, config_path: str = None) -> pd.DataFrame:
    if config is None:
        config = load_config(config_path)
    if StockHistoricalDataClient is None:
        raise ImportError("Install alpaca-py: pip install alpaca-py")
    symbols = config["symbols"]
    years_back = config.get("years_back", 3)
    key_id = config.get("alpaca_key_id") or os.getenv(config.get("alpaca_key_id_env", "ALPACA_KEY_ID"))
    secret = config.get("alpaca_secret_key") or os.getenv(config.get("alpaca_secret_key_env", "ALPACA_SECRET_KEY"))
    if not key_id or not secret:
        raise ValueError("Set Alpaca keys in config or ALPACA_KEY_ID / ALPACA_SECRET_KEY env")
    out_path = PROJECT_ROOT / config["paths"]["prices"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    client = StockHistoricalDataClient(key_id, secret)
    end = datetime.utcnow()
    start = end - timedelta(days=365 * years_back)

    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
    )
    try:
        bars = client.get_stock_bars(request)
    except Exception as e:
        raise RuntimeError(f"Alpaca get_stock_bars failed: {e}") from e

    if bars is None or not hasattr(bars, "df") or bars.df is None or bars.df.empty:
        raise RuntimeError("No price data returned from Alpaca.")

    df = pd.DataFrame(bars.df).reset_index()
    if "symbol" not in df.columns and len(df.columns) >= 2:
        df = df.rename(columns={df.columns[0]: "symbol", df.columns[1]: "timestamp"})
    if "timestamp" in df.columns:
        df[DATE] = pd.to_datetime(df["timestamp"], utc=True).dt.strftime("%Y-%m-%d")
    else:
        ts_col = [c for c in df.columns if "time" in str(c).lower()]
        df[DATE] = pd.to_datetime(df[ts_col[0]]).dt.strftime("%Y-%m-%d") if ts_col else ""
    needed = [SYMBOL, DATE, OPEN, HIGH, LOW, CLOSE, VOLUME]
    out_cols = [c for c in needed if c in df.columns]
    df = df[out_cols].drop_duplicates(subset=[SYMBOL, DATE]).sort_values([SYMBOL, DATE]).reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No price data after normalizing.")
    df.to_parquet(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    return df


if __name__ == "__main__":
    fetch_prices()
