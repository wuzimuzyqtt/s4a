"""
Pull fundamentals (placeholder). Can be wired to FMP, yfinance, or other provider.
Output: DataFrame with date, symbol and fundamental fields for factors.
"""
from pathlib import Path

import pandas as pd
import yaml

from ..schema import PROJECT_ROOT, DATE, SYMBOL


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_fundamentals(config: dict = None, config_path: str = None) -> pd.DataFrame:
    """Fetch fundamentals. Returns empty DataFrame if no provider configured."""
    if config is None:
        config = load_config(config_path)
    out_path = PROJECT_ROOT / config["paths"]["fundamentals"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Placeholder: no API wired; return empty with expected columns
    df = pd.DataFrame(columns=[DATE, SYMBOL])
    df.to_parquet(out_path, index=False)
    print("Fundamentals: no provider configured, wrote empty schema to", out_path)
    return df


if __name__ == "__main__":
    fetch_fundamentals()
