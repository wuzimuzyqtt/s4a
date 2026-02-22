"""
Strategy rules: model prediction (prob or continuous) -> long/short/weight per (date, symbol).
"""
from pathlib import Path

import pandas as pd
import yaml
import joblib

from data.schema import PROJECT_ROOT, DATE, SYMBOL


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_strategy_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "strategy" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def model_to_signals(
    factors_df: pd.DataFrame,
    model,
    feature_cols: list,
    strategy_cfg: dict = None,
) -> pd.DataFrame:
    """
    Get model predictions and convert to positions: 1 (long), -1 (short), 0 (flat).
    Returns DataFrame with date, symbol, position, weight (optional).
    """
    if strategy_cfg is None:
        strategy_cfg = load_strategy_config()
    X = factors_df[feature_cols].fillna(0)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
    else:
        proba = model.predict(X)
    long_t = strategy_cfg.get("long_threshold", 0.6)
    short_t = strategy_cfg.get("short_threshold", 0.4)
    position = (proba >= long_t).astype(int) - (proba <= short_t).astype(int)
    out = factors_df[[DATE, SYMBOL]].copy()
    out["position"] = position
    out["weight"] = out["position"] * strategy_cfg.get("position_size", 1.0)
    return out


def generate_signals(config: dict = None) -> pd.DataFrame:
    """Load model + factors, produce signal table. Persist to data/ for backtest."""
    if config is None:
        config = load_config()
    artifacts_dir = PROJECT_ROOT / "models" / "artifacts"
    model = joblib.load(artifacts_dir / "model.joblib")
    with open(artifacts_dir / "feature_list.txt") as f:
        feature_cols = [l.strip() for l in f if l.strip()]
    factors_df = pd.read_parquet(PROJECT_ROOT / config["paths"]["factors"])
    strategy_cfg = load_strategy_config()
    signals = model_to_signals(factors_df, model, feature_cols, strategy_cfg)
    out_path = PROJECT_ROOT / config["paths"]["data_dir"] / "signals.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    signals.to_parquet(out_path, index=False)
    print(f"Saved {len(signals)} signals to {out_path}")
    return signals


if __name__ == "__main__":
    generate_signals()
