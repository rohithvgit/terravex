"""TERRAVEX ML: road segmentation + temporal road-network change analysis."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports" / "feasibility"


def load_config(name: str = "corridor.yaml") -> dict:
    with open(ROOT / "configs" / name, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
