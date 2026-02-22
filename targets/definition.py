"""
Target variable definition: forward_return (continuous) or binary (1 if forward return > threshold).
Config-driven: target.type, target.forward_days, target.threshold.
"""
from pathlib import Path

import yaml

from data.schema import PROJECT_ROOT, TARGET, TARGET_RAW


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_target_spec(config: dict = None) -> dict:
    """Return target spec: type, forward_days, threshold."""
    if config is None:
        config = load_config()
    t = config.get("target", {})
    return {
        "type": t.get("type", "binary"),
        "forward_days": t.get("forward_days", 5),
        "threshold": t.get("threshold", 0.02),
    }
