"""
Train model: factors + target -> sklearn/xgb model. Time-based split. Save model + feature list to artifacts.
"""
from pathlib import Path

import pandas as pd
import yaml
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from data.schema import PROJECT_ROOT, DATE, SYMBOL, TARGET


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_model(config: dict = None, config_path: str = None):
    if config is None:
        config = load_config(config_path)
    factors_path = PROJECT_ROOT / config["paths"]["factors"]
    targets_path = PROJECT_ROOT / config["paths"]["targets"]
    split = config.get("model", {}).get("train_test_split", 0.2)
    model_type = config.get("model", {}).get("model_type", "sklearn")

    factors_df = pd.read_parquet(factors_path)
    targets_df = pd.read_parquet(targets_path)
    factors_df[DATE] = pd.to_datetime(factors_df[DATE])
    targets_df[DATE] = pd.to_datetime(targets_df[DATE])

    merged = factors_df.merge(
        targets_df[[DATE, SYMBOL, TARGET]],
        on=[DATE, SYMBOL],
        how="inner",
    )
    feature_cols = [c for c in merged.columns if c not in [DATE, SYMBOL, TARGET]]
    X = merged[feature_cols].fillna(0)
    y = merged[TARGET]

    merged = merged.sort_values(DATE).reset_index(drop=True)
    n = len(merged)
    test_size = int(n * split) or 1
    train_end = n - test_size
    X_train, X_test = X.iloc[:train_end], X.iloc[train_end:]
    y_train, y_test = y.iloc[:train_end], y.iloc[train_end:]

    if model_type == "sklearn":
        model = LogisticRegression(max_iter=500, random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    print(f"Test accuracy: {score:.4f}")

    artifacts_dir = PROJECT_ROOT / "models" / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifacts_dir / "model.joblib")
    with open(artifacts_dir / "feature_list.txt", "w") as f:
        f.write("\n".join(feature_cols))
    print(f"Saved model and features to {artifacts_dir}")
    return model, feature_cols, score


if __name__ == "__main__":
    train_model()
