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
    station_oof_bias = artifacts.get("station_oof_bias")  # Series[station → mean(pred-true)]

    feat_path = paths(cfg).processed / "features.parquet"
    full = pd.read_parquet(feat_path)
    train_df = full.loc[full["__split__"] == "train"].reset_index(drop=True)
    test_df = full.loc[full["__split__"] == "test"].reset_index(drop=True)

    station_col = cfg["columns"]["station_id"]
    target_col = cfg["columns"]["target"]

    X_test = test_df[feat_cols].copy()
    for c in cat_cols:
        X_test[c] = X_test[c].astype("category")

    # Add station_month_clearsky_ratio (from all training data — matches CV validation setup)
    from tahmo.features import compute_station_clearsky_ratios
    station_ratios = compute_station_clearsky_ratios(train_df, station_col, target_col)
    X_test["station_month_clearsky_ratio"] = test_df[station_col].map(station_ratios)

    # Average predictions across fold models
    preds = np.zeros(len(X_test), dtype=np.float64)
    for m in models:
        preds += m.predict(X_test, num_iteration=m.best_iteration)
    preds /= len(models)

    logger.info(f"Raw preds: mean={preds.mean():.2f}, min={preds.min():.2f}, max={preds.max():.2f}")
    logger.info(f"  negatives={int((preds < 0).sum())}, above clearsky={int((preds > test_df['clearsky_ghi'].to_numpy()).sum())}")

    # Per-station bias correction: subtract OOF signed MBE per station.
    # station_oof_bias = mean(pred - true), so subtracting removes systematic error.
    # No clip to 0 — negatives help balance global MBE on the leaderboard.
    test_stations = test_df[station_col].to_numpy()
    if station_oof_bias is not None:
        n_corrected = 0
        for sid, bias in station_oof_bias.items():
            st_mask = test_stations == sid
            preds[st_mask] -= bias
            n_corrected += int(st_mask.sum())
        logger.info(f"Applied per-station bias correction to {n_corrected:,} rows ({len(station_oof_bias)} stations)")
        logger.info(f"After correction: mean={preds.mean():.2f}, negatives={int((preds < 0).sum())}")
    else:
        logger.warning("No station_oof_bias in artifacts — skipping bias correction. Re-run `make train`.")

    # Map predictions to the sample-submission ID order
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
