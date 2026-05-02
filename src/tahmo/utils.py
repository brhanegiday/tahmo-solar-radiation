"""Shared utilities: paths, config, deterministic seeding."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class Paths:
    root: Path
    raw: Path
    interim: Path
    processed: Path
    submissions: Path

    def ensure(self) -> None:
        for p in (self.raw, self.interim, self.processed, self.submissions):
            p.mkdir(parents=True, exist_ok=True)


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML config. Defaults to configs/config.yaml at project root."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    logger.debug(f"Loaded config from {cfg_path}")
    return cfg


def paths(cfg: dict[str, Any] | None = None) -> Paths:
    """Resolve project paths from config (or defaults)."""
    cfg = cfg or load_config()
    p = cfg["paths"]
    return Paths(
        root=PROJECT_ROOT,
        raw=PROJECT_ROOT / p["raw"],
        interim=PROJECT_ROOT / p["interim"],
        processed=PROJECT_ROOT / p["processed"],
        submissions=PROJECT_ROOT / p["submissions"],
    )


def set_seed(seed: int) -> None:
    """Set seeds across stdlib, numpy, and common ML libs.

    Call this at the top of every entry point. Reproducibility is a
    competition rule — non-deterministic submissions can be re-ranked.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Optional libs: only seed if installed.
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    logger.info(f"Seed set to {seed}")
