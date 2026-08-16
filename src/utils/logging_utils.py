"""Lightweight run tracking + logging helpers.

Deliberately simple: no MLflow, no external tracking service. Each training run
gets a unique run id and a folder under ``logs/`` with its config, metrics,
feature importances and a plain-text log.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


def make_run_id(model_name: str = "run") -> str:
    """Return a unique, sortable run id like ``2026-08-16_143000_xgboost``."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return f"{stamp}_{model_name}"


def timestamp() -> str:
    """Filesystem-friendly timestamp for report file names."""
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


def setup_run_dir(base_dir: str | Path, run_id: str) -> Path:
    """Create and return ``<base_dir>/<run_id>``."""
    run_dir = Path(base_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    """Return a logger that writes to stdout and (optionally) a file."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()  # avoid duplicate handlers on repeated calls
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        fileh = logging.FileHandler(log_file)
        fileh.setFormatter(fmt)
        logger.addHandler(fileh)

    logger.propagate = False
    return logger


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)


def save_yaml(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(obj, fh, sort_keys=False)


def load_yaml(path: str | Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)
