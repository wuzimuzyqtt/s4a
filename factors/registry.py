"""
Factor registry: name -> compute function. Config lists which factors to use; pipeline builds combined factor table.
"""
from pathlib import Path

import pandas as pd
import yaml

from data.schema import PROJECT_ROOT, DATE, SYMBOL
from factors.momentum import compute_momentum
from factors.fundamentals import compute_fundamentals
from factors.news import compute_news_embedding


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


REGISTRY = {
    "momentum": lambda cfg: _run_momentum(cfg),
    "fundamentals": lambda cfg: _run_fundamentals(cfg),
    "news": lambda cfg: _run_news(cfg),
}


def _run_momentum(config: dict) -> pd.DataFrame:
    prices = pd.read_parquet(PROJECT_ROOT / config["paths"]["prices"])
    prices[DATE] = pd.to_datetime(prices[DATE])
    return compute_momentum(prices)


def _run_fundamentals(config: dict) -> pd.DataFrame:
    return compute_fundamentals(config)


def _run_news(config: dict) -> pd.DataFrame:
    targets = pd.read_parquet(PROJECT_ROOT / config["paths"]["targets"])
    meta = targets[[DATE, SYMBOL]].drop_duplicates()
    return compute_news_embedding(config, meta)


def build_factor_table(config: dict = None, config_path: str = None) -> pd.DataFrame:
    """Build combined factor DataFrame from enabled factors in config."""
    if config is None:
        config = load_config(config_path)
    enabled = config.get("factors", {})
    if not isinstance(enabled, dict):
        enabled = {"momentum": True, "news": True}
    dfs = []
    for name, on in enabled.items():
        if not on or name not in REGISTRY:
            continue
        df = REGISTRY[name](config)
        if df.empty:
            continue
        dfs.append(df)
    if not dfs:
        targets = pd.read_parquet(PROJECT_ROOT / config["paths"]["targets"])
        return targets[[DATE, SYMBOL]].drop_duplicates()
    out = dfs[0]
    for d in dfs[1:]:
        out = out.merge(d, on=[DATE, SYMBOL], how="outer")
    out_path = PROJECT_ROOT / config["paths"]["factors"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"Saved factors {out.shape} to {out_path}")
    return out


if __name__ == "__main__":
    build_factor_table()
