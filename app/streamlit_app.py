"""
Streamlit app: strategy overview, model predictions, backtest results.
Run: streamlit run app/streamlit_app.py (from project root quant_model/)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import yaml

st.set_page_config(page_title="Quant Model", layout="wide")

# Load config
config_path = ROOT / "config" / "default.yaml"
with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

st.title("Quant Model Dashboard")

# Sidebar: page selector
page = st.sidebar.radio("Page", ["Strategy overview", "Model & predictions", "Backtest results"])

if page == "Strategy overview":
    st.header("Strategy overview")
    st.write("**Symbols:**", config.get("symbols", []))
    st.write("**Target:**", config.get("target", {}))
    st.write("**Factors enabled:**", [k for k, v in config.get("factors", {}).items() if v])
    strategy_path = ROOT / "strategy" / "config.yaml"
    if strategy_path.exists():
        with open(strategy_path) as f:
            st.write("**Strategy config:**", yaml.safe_load(f))

elif page == "Model & predictions":
    st.header("Model & predictions")
    artifacts = ROOT / "models" / "artifacts"
    if (artifacts / "model.joblib").exists():
        st.success("Model artifact found.")
        if (artifacts / "feature_list.txt").exists():
            with open(artifacts / "feature_list.txt") as f:
                features = [l.strip() for l in f if l.strip()]
            st.write("**Features:**", features)
    else:
        st.info("Run training first (scripts/run_pipeline.py).")
    factors_path = ROOT / config["paths"]["factors"]
    if factors_path.exists():
        df = pd.read_parquet(factors_path)
        st.dataframe(df.head(100), use_container_width=True)

elif page == "Backtest results":
    st.header("Backtest results")
    bt_dir = ROOT / config["paths"]["backtest_results"]
    latest = bt_dir / "latest.parquet"
    if latest.exists():
        eq = pd.read_parquet(latest)
        eq["date"] = pd.to_datetime(eq["date"])
        st.line_chart(eq.set_index("date")[["portfolio_value"]])
        from backtest.metrics import compute_metrics
        metrics = compute_metrics(eq)
        st.metric("Total return", f"{metrics.get('total_return', 0)*100:.2f}%")
        st.metric("Sharpe", f"{metrics.get('sharpe_ratio', 0):.2f}")
        st.metric("Max drawdown", f"{metrics.get('max_drawdown', 0)*100:.2f}%")
    else:
        st.info("Run backtest first (scripts/run_backtest.py).")
