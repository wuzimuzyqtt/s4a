"""
Fundamental factors (placeholder). Reads fundamentals from storage, returns feature DataFrame.
"""
from pathlib import Path

import pandas as pd
import yaml

from data.schema import PROJECT_ROOT, DATE, SYMBOL


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_fundamentals(config: dict = None) -> pd.DataFrame:
    """Return fundamental factors; empty if no data."""
    if config is None:
        config = load_config()
    path = PROJECT_ROOT / config["paths"]["fundamentals"]
    if not path.exists():
        return pd.DataFrame(columns=[DATE, SYMBOL])
    df = pd.read_parquet(path)
    if df.empty or len(df.columns) <= 2:
        return df
    return df


if __name__ == "__main__":
    print(compute_fundamentals().head())
