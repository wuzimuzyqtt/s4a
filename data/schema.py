"""
Schema: date + symbol as primary key; column conventions for prices, targets, factors.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Standard column names
DATE = "date"
SYMBOL = "symbol"
OPEN = "open"
HIGH = "high"
LOW = "low"
CLOSE = "close"
VOLUME = "volume"
TARGET = "target"
TARGET_RAW = "forward_return"  # raw return before binary

# Index columns for merge
KEY_COLS = [DATE, SYMBOL]
