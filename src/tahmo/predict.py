"""Build a Zindi-formatted submission CSV from trained fold models.

Output columns: ID, TargetMBE, TargetRMSE — with TargetMBE == TargetRMSE for
each row, as required by the multi-metric evaluation.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from loguru import logger

from tahmo.data import load_sample_submission
from tahmo.utils import load_config, paths, set_seed


def predict_submission(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    set_seed(cfg["seed"])

    artifacts_path = paths(cfg).root / "artifacts" / "lgbm_baseline.joblib"
    if not artifacts_path.exists():
        raise FileNotFoundError(f"{artifacts_path} missing. Run `make train` first.")
    artifacts = joblib.load(artifacts_path)
    models = artifacts["models"]
    feat_cols = artifacts["feat_cols"]
    cat_cols = artifacts["cat_cols"]

    feat_path = paths(cfg).processed / "features.parquet"
    full = pd.read_parquet(feat_path)
    test_df = full.loc[full["__split__"] == "test"].reset_index(drop=True)

    X_test = test_df[feat_cols].copy()
    for c in cat_cols:
        X_test[c] = X_test[c].astype("category")

    # Add fold-aware feature: station_month_clearsky_ratio from all training data
    from tahmo.features import compute_station_clearsky_ratios

    train_df = full.loc[full["__split__"] == "train"]
    station_col = cfg["columns"]["station_id"]
    target_col = cfg["columns"]["target"]
    station_ratios = compute_station_clearsky_ratios(train_df, station_col, target_col)
    X_test["station_month_clearsky_ratio"] = test_df[station_col].map(station_ratios)

    # Average predictions across fold models (a simple blended ensemble)
    preds = np.zeros(len(X_test), dtype=np.float64)
    for m in models:
        preds += m.predict(X_test, num_iteration=m.best_iteration)
    preds /= len(models)

    # Clip to [0, ∞) — negative radiation is physically impossible.
    clearsky = test_df["clearsky_ghi"].to_numpy()
    n_clipped_0 = int(np.sum(preds < 0))
    n_above_cs = int(np.sum(preds > clearsky))
    preds = np.clip(preds, 0, None)

    logger.info(f"Clipped {n_clipped_0} predictions below 0")
    logger.info(f"{n_above_cs} predictions exceed clearsky_ghi (not clipped)")

    # Map predictions to the sample-submission ID order so we can't drift.
    sample = load_sample_submission(cfg)
    id_col = cfg["columns"]["id"]
    if id_col not in test_df.columns:
        raise KeyError(
            f"ID column '{id_col}' not in test features. "
            "Confirm the column name in configs/config.yaml."
        )
    pred_df = pd.DataFrame({id_col: test_df[id_col].to_numpy(), "pred": preds})
    submission = sample[[id_col]].merge(pred_df, on=id_col, how="left")
    if submission["pred"].isna().any():
        n_missing = submission["pred"].isna().sum()
        logger.warning(f"{n_missing} IDs from sample submission had no prediction.")
        submission["pred"] = submission["pred"].fillna(submission["pred"].mean())

    # Multi-metric format: TargetMBE == TargetRMSE for each row.
    submission_out = pd.DataFrame(
        {
            "ID": submission[id_col],
            "TargetMBE": submission["pred"],
            "TargetRMSE": submission["pred"],
        }
    )

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = paths(cfg).submissions / f"submission_{stamp}.csv"
    submission_out.to_csv(out_path, index=False)
    logger.success(f"Wrote submission → {out_path} ({len(submission_out):,} rows)")
    return submission_out


if __name__ == "__main__":
    predict_submission()
