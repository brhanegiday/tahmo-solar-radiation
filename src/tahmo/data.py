"""Data loading and basic cleaning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
from loguru import logger

from tahmo.utils import load_config, paths


def _read_csv(path: Path) -> pl.DataFrame:
    """Polars CSV read with reasonable defaults."""
    if not path.exists():
        raise FileNotFoundError(f"Expected file not found: {path}. Place Zindi data in data/.")
    df = pl.read_csv(path, try_parse_dates=True, infer_schema_length=10_000)
    logger.info(f"Read {path.name}: {df.shape[0]:,} rows x {df.shape[1]} cols")
    return df


def load_train(cfg: dict[str, Any] | None = None) -> pl.DataFrame:
    """Load the training table."""
    cfg = cfg or load_config()
    return _read_csv(paths(cfg).root / cfg["paths"]["train_file"])


def load_test(cfg: dict[str, Any] | None = None) -> pl.DataFrame:
    """Load the test table."""
    cfg = cfg or load_config()
    return _read_csv(paths(cfg).root / cfg["paths"]["test_file"])


def load_station_metadata(cfg: dict[str, Any] | None = None) -> pl.DataFrame:
    """Derive per-station metadata from the train file.

    No separate StationMetadata.csv exists - lat/lon/elevation/country are
    constant per station and embedded in every train row.
    """
    cfg = cfg or load_config()
    train = load_train(cfg)
    station_col = cfg["columns"]["station_id"]
    candidate_meta = [
        "station_name",
        "country",
        "installation_height",
        cfg["columns"]["elevation"],
        cfg["columns"]["latitude"],
        cfg["columns"]["longitude"],
    ]
    meta_cols = [c for c in candidate_meta if c in train.columns]
    return (
        train.group_by(station_col)
        .agg([pl.col(c).drop_nulls().first() for c in meta_cols])
        .sort(station_col)
    )


def load_sample_submission(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load the sample submission so we can match its exact ID order/format."""
    cfg = cfg or load_config()
    p = paths(cfg).root / cfg["paths"]["sample_submission"]
    if not p.exists():
        raise FileNotFoundError(f"Sample submission missing: {p}")
    return pd.read_csv(p)


def parse_timestamps(df: pl.DataFrame, ts_col: str) -> pl.DataFrame:
    """Ensure the timestamp column is a proper datetime in UTC."""
    if df.schema[ts_col] != pl.Datetime:
        df = df.with_columns(pl.col(ts_col).str.to_datetime(strict=False))
    return df.with_columns(pl.col(ts_col).dt.replace_time_zone("UTC"))


def add_station_meta(
    df: pl.DataFrame,
    meta: pl.DataFrame,
    station_col: str = "station",
) -> pl.DataFrame:
    """Left-join station metadata onto an observation table."""
    return df.join(meta, on=station_col, how="left")


if __name__ == "__main__":
    cfg = load_config()
    train = load_train(cfg)
    print(train.head())
