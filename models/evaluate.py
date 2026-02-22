"""
Evaluate model: load from artifacts, run on test slice, return metrics (accuracy, optional SHAP/reasoning).
"""
from pathlib import Path

import pandas as pd
import yaml
import joblib

from data.schema import PROJECT_ROOT, DATE, SYMBOL, TARGET


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_model(config: dict = None, artifacts_dir: Path = None) -> dict:
    if config is None:
        config = load_config()
    if artifacts_dir is None:
        artifacts_dir = PROJECT_ROOT / "models" / "artifacts"
    model = joblib.load(artifacts_dir / "model.joblib")
    with open(artifacts_dir / "feature_list.txt") as f:
        feature_cols = [l.strip() for l in f if l.strip()]

    factors_path = PROJECT_ROOT / config["paths"]["factors"]
    targets_path = PROJECT_ROOT / config["paths"]["targets"]
    factors_df = pd.read_parquet(factors_path)
    targets_df = pd.read_parquet(targets_path)
    merged = factors_df.merge(targets_df[[DATE, SYMBOL, TARGET]], on=[DATE, SYMBOL], how="inner")
    split = config.get("model", {}).get("train_test_split", 0.2)
    merged = merged.sort_values(DATE).reset_index(drop=True)
    n = len(merged)
    test_size = int(n * split) or 1
    test_df = merged.iloc[-test_size:]
    X = test_df[feature_cols].fillna(0)
    y = test_df[TARGET]
    pred = model.predict(X)
    acc = (pred == y.values).mean()
    return {"accuracy": acc, "n_test": len(y)}


if __name__ == "__main__":
    print(evaluate_model())
