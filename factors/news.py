"""
News factor: BERT embedding aggregated per (symbol, date). Outputs one row per (date, symbol) with
embedding mean or first component as numeric feature(s) for the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data.schema import PROJECT_ROOT, DATE, SYMBOL


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_news_embedding(config: dict = None, meta: pd.DataFrame = None) -> pd.DataFrame:
    """
    meta: DataFrame with date, symbol (rows to produce). News text from config paths.
    Returns DataFrame with date, symbol and news_emb (mean of BERT embedding) or news_emb_0, ... if multi.
    """
    if config is None:
        config = load_config()
    news_path = PROJECT_ROOT / config["paths"]["news"]
    if not news_path.exists():
        return _empty_news_factor(meta)
    df_news = pd.read_parquet(news_path)
    if df_news.empty or "text" not in df_news.columns:
        return _empty_news_factor(meta)
    news_map = df_news.set_index([SYMBOL, DATE])["text"].to_dict()
    if meta is None:
        targets_path = PROJECT_ROOT / config["paths"]["targets"]
        meta = pd.read_parquet(targets_path)[[DATE, SYMBOL]].drop_duplicates()
    texts = [news_map.get((r[SYMBOL], r[DATE]), "") for _, r in meta.iterrows()]
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError:
        # No BERT: return zeros
        meta = meta.copy()
        meta["news_emb"] = 0.0
        return meta
    model = SentenceTransformer("all-MiniLM-L6-v2")
    dim = model.get_sentence_embedding_dimension()
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    non_empty = [i for i, t in enumerate(texts) if t and str(t).strip()]
    if non_empty:
        sub = model.encode([texts[i] for i in non_empty], show_progress_bar=False)
        for j, i in enumerate(non_empty):
            vecs[i] = sub[j]
    # Single feature: mean of embedding
    meta = meta.copy()
    meta["news_emb"] = vecs.mean(axis=1)
    return meta


def _empty_news_factor(meta: pd.DataFrame) -> pd.DataFrame:
    if meta is None:
        return pd.DataFrame(columns=[DATE, SYMBOL, "news_emb"])
    m = meta.copy()
    m["news_emb"] = 0.0
    return m


if __name__ == "__main__":
    config = load_config()
    targets = pd.read_parquet(PROJECT_ROOT / config["paths"]["targets"])
    meta = targets[[DATE, SYMBOL]].drop_duplicates()
    print(compute_news_embedding(config, meta).head())
