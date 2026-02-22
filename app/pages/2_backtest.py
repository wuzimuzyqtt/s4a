# Backtest results page (multipage)
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import yaml

with open(ROOT / "config" / "default.yaml") as f:
    config = yaml.safe_load(f)
bt_dir = ROOT / config["paths"]["backtest_results"]
latest = bt_dir / "latest.parquet"
if latest.exists():
    eq = pd.read_parquet(latest)
    st.line_chart(eq.set_index("date")[["portfolio_value"]])
else:
    st.write("No backtest results yet.")
