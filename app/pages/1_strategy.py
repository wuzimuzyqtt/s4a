# Strategy overview page (multipage)
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import yaml

st.header("Strategy overview")
with open(ROOT / "config" / "default.yaml") as f:
    config = yaml.safe_load(f)
st.json(config.get("target", {}))
st.json(config.get("factors", {}))
