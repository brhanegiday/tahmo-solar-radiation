"""Validation strategy.

The Zindi test set covers the *missing even months of year 1* per station.
Training data contains only odd months, so we mimic the competition split
with leave-one-odd-month-out CV: hold out one odd month, train on the rest.

A naive random k-fold leaks neighbouring 15-min observations into both
train and validation, which over-estimates performance dramatically.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from loguru import logger


def leave_one_odd_month_out(
    df: pd.DataFrame,
    ts_col: str = "timestamp",
    holdout_months: tuple[int, ...] = (1, 3, 5, 7, 9, 11),
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, valid_idx) pairs, one per odd month.

    For each odd month M:
      - valid_idx: rows where month == M
      - train_idx: rows in the remaining odd months only (even months excluded)

    This mirrors the competition structure — we never train on even months and
    simulate predicting an unseen month from its temporal neighbours.
    """
    months = pd.to_datetime(df[ts_col]).dt.month.to_numpy()
    odd_mask = np.isin(months, holdout_months)

    for m in holdout_months:
        valid_mask = months == m
        train_mask = odd_mask & ~valid_mask
        valid_idx = np.where(valid_mask)[0]
        train_idx = np.where(train_mask)[0]
        if len(valid_idx) == 0:
            logger.warning(f"No rows for month {m}; skipping fold.")
            continue
        yield train_idx, valid_idx


def time_series_walkforward(
    df: pd.DataFrame,
    ts_col: str = "timestamp",
    n_folds: int = 5,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Forward-chaining splits ordered by global timestamp.

    Useful as a secondary check that you generalize forward in time, not
    just to held-out months.
    """
    order = np.argsort(pd.to_datetime(df[ts_col]).to_numpy())
    n = len(order)
    fold_size = n // (n_folds + 1)
    for k in range(1, n_folds + 1):
        train_idx = order[: k * fold_size]
        valid_idx = order[k * fold_size : (k + 1) * fold_size]
        yield train_idx, valid_idx


# --------------------------------------------------------------------------
# Metric helpers
# --------------------------------------------------------------------------


def mbe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Bias Error (signed)."""
    return float(np.mean(y_pred - y_true))


def abs_mbe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """|MBE| — what the leaderboard actually scores."""
    return abs(mbe(y_true, y_pred))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def competition_score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Weighted Zindi metric: 0.5 * |MBE| + 0.5 * RMSE."""
    a = abs_mbe(y_true, y_pred)
    r = rmse(y_true, y_pred)
    return {"abs_mbe": a, "rmse": r, "weighted": 0.5 * a + 0.5 * r}
