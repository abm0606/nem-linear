"""Load config/config.yaml and resolve paths.  (Provided: plumbing, not a learning target.)

Usage:
    from nemprice.config import load_config, get_path
    cfg = load_config()
    raw_dir = get_path(cfg, "raw_aemo")      # -> absolute Path, folder created if missing
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# src/nemprice/config.py -> parents[2] is the repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config into a nested dict."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_path(cfg: dict[str, Any], key: str, create: bool = True) -> Path:
    """Absolute path for cfg['paths'][key]; creates the folder unless create=False."""
    p = PROJECT_ROOT / cfg["paths"][key]
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p
