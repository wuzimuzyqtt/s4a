"""
Pull company news from Finnhub; aggregate by (symbol, date) into one text per day.
"""
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml

from ..schema import PROJECT_ROOT, DATE, SYMBOL

try:
    import finnhub
except ImportError:
    finnhub = None


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_news(config: dict = None, config_path: str = None) -> pd.DataFrame:
    if config is None:
        config = load_config(config_path)
    if finnhub is None:
        raise ImportError("Install finnhub-python: pip install finnhub-python")
    symbols = config["symbols"]
    years_back = config.get("years_back", 3)
    api_key = os.getenv(config.get("finnhub_api_key_env", "FINNHUB_API_KEY")) or config.get("finnhub_api_key")
    if not api_key:
        raise ValueError("Set FINNHUB_API_KEY or finnhub_api_key in config")
    out_path = PROJECT_ROOT / config["paths"]["news"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    client = finnhub.Client(api_key=api_key)
    end = datetime.utcnow()
    start = end - timedelta(days=365 * years_back)
    raw = []
    chunk_days = 14
    for symbol in symbols:
        t = start
        while t < end:
            t_end = min(t + timedelta(days=chunk_days), end)
            from_str = t.strftime("%Y-%m-%d")
            to_str = t_end.strftime("%Y-%m-%d")
            try:
                items = client.company_news(symbol, _from=from_str, to=to_str)
            except Exception as e:
                print(f"News error {symbol} {from_str}–{to_str}: {e}")
                t = t_end
                time.sleep(0.5)
                continue
            for item in items or []:
                ts = item.get("datetime") or item.get("datetime_utc") or 0
                try:
                    date_str = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")
                except Exception:
                    date_str = from_str
                raw.append({
                    SYMBOL: symbol,
                    DATE: date_str,
                    "headline": (item.get("headline") or "").strip(),
                    "summary": (item.get("summary") or "").strip(),
                })
            t = t_end
            time.sleep(0.3)
        time.sleep(0.2)

    if not raw:
        df_news = pd.DataFrame(columns=[SYMBOL, DATE, "text"])
        df_news.to_parquet(out_path, index=False)
        print("No news fetched; wrote empty schema to", out_path)
        return df_news

    df_raw = pd.DataFrame(raw)

    def concat_text(g):
        parts = []
        for _, r in g.iterrows():
            if r["headline"]:
                parts.append(r["headline"])
            if r["summary"]:
                parts.append(r["summary"])
        return " ".join(parts) if parts else ""

    df_news = df_raw.groupby([SYMBOL, DATE]).apply(concat_text, include_groups=False).reset_index(name="text")
    df_news = df_news.sort_values([SYMBOL, DATE]).reset_index(drop=True)
    df_news.to_parquet(out_path, index=False)
    print(f"Saved {len(df_news)} news rows to {out_path}")
    return df_news


if __name__ == "__main__":
    fetch_news()
