"""
Compute target from prices: forward N-day return, optional binary (1 if return > threshold).
Output: DataFrame with date, symbol, forward_return, target (if binary).
"""
from pathlib import Path

import pandas as pd
import yaml

from data.schema import PROJECT_ROOT, DATE, SYMBOL, CLOSE, TARGET, TARGET_RAW
from targets.definition import get_target_spec


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_targets(config: dict = None, config_path: str = None) -> pd.DataFrame:
    if config is None:
        config = load_config(config_path)
    spec = get_target_spec(config)
    forward_days = spec["forward_days"]
    threshold = spec["threshold"]
    target_type = spec["type"]
    prices_path = PROJECT_ROOT / config["paths"]["prices"]
    out_path = PROJECT_ROOT / config["paths"]["targets"]

    df = pd.read_parquet(prices_path)
    df[DATE] = pd.to_datetime(df[DATE])
    df = df.sort_values([SYMBOL, DATE]).reset_index(drop=True)

    rows = []
    for symbol, g in df.groupby(SYMBOL):
        g = g.set_index(DATE).sort_index()
        close = g[CLOSE]
        n = len(g)
        for i in range(n - forward_days):
            date_i = g.index[i]
            close_t = close.iloc[i]
            if close_t <= 0:
                continue
            close_future = close.iloc[i + forward_days]
            fwd_ret = (close_future - close_t) / close_t
            row = {DATE: date_i.strftime("%Y-%m-%d"), SYMBOL: symbol, TARGET_RAW: fwd_ret}
            if target_type == "binary":
                row[TARGET] = 1 if fwd_ret >= threshold else 0
            else:
                row[TARGET] = fwd_ret
            rows.append(row)

    out_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    print(f"Saved {len(out_df)} targets to {out_path}")
    return out_df


if __name__ == "__main__":
    compute_targets()
