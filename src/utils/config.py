"""Configuration loader. All settings live in YAML (see ``config/config.yaml``)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load the YAML config.

    Resolution order: explicit ``path`` -> ``VANTARA_CONFIG`` env var -> ``config/config.yaml``.
    ``overrides`` is deep-merged on top (used for the ``--fast`` mode and in tests).
    """
    cfg_path = Path(path or os.environ.get("VANTARA_CONFIG") or DEFAULT_CONFIG)
    with open(cfg_path, encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    if overrides:
        cfg = _deep_update(copy.deepcopy(cfg), overrides)
    cfg["_root"] = str(ROOT)
    return cfg


def path_for(cfg: dict[str, Any], key: str) -> Path:
    """Return (and create) a configured directory. Relative paths are resolved from the project root."""
    p = Path(cfg["paths"][key])
    if not p.is_absolute():
        p = Path(cfg.get("_root", ROOT)) / p
    p.mkdir(parents=True, exist_ok=True)
    return p


FAST_OVERRIDES: dict[str, Any] = {
    "training": {"search_iter": 3, "cv_folds": 3},
    "deep": {"epochs": 15, "patience": 5},
    "data": {"synthetic": {"n_customers": 900}},
}
