"""Bias-corrected submission: subtract OOF signed MBE from test predictions.

Generates two submissions:
1. Global bias correction (single offset for all predictions)
2. Per-station bias correction (per-station offset)
"""

from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from loguru import logger

from tahmo.data import load_sample_submission
from tahmo.features import compute_station_clearsky_ratios
from tahmo.utils import load_config, paths, set_seed
from tahmo.validation import mbe

cfg = load_config()
set_seed(cfg["seed"])

cols = cfg["columns"]
station_col = cols["station_id"]
target_col = cols["target"]
ts_col = cols["timestamp"]
id_col = cols["id"]

# --- Load artifacts and feature table ---
artifacts = joblib.load(paths(cfg).root / "artifacts" / "lgbm_baseline.joblib")
models = artifacts["models"]
feat_cols = artifacts["feat_cols"]
cat_cols = artifacts["cat_cols"]
oof = artifacts["oof"]

feat_path = paths(cfg).processed / "features.parquet"
full = pd.read_parquet(feat_path)
train_df = full.loc[full["__split__"] == "train"].reset_index(drop=True)
test_df = full.loc[full["__split__"] == "test"].reset_index(drop=True)

y_train = train_df[target_col].to_numpy()

# --- Compute OOF biases ---
mask = ~np.isnan(oof)

# Global signed MBE
global_bias = mbe(y_train[mask], oof[mask])  # mean(pred - actual)
logger.info(f"Global OOF signed MBE: {global_bias:+.4f}")

# Per-station signed MBE
station_biases = {}
for sid in train_df[station_col].unique():
    st_mask = mask & (train_df[station_col].to_numpy() == sid)
    if st_mask.sum() > 0:
        station_biases[sid] = mbe(y_train[st_mask], oof[st_mask])

station_bias_series = pd.Series(station_biases)
logger.info(
    f"Per-station biases: mean={station_bias_series.mean():+.4f}, "
    f"std={station_bias_series.std():.4f}, "
    f"min={station_bias_series.min():+.4f}, max={station_bias_series.max():+.4f}"
)

# --- Generate test predictions ---
X_test = test_df[feat_cols].copy()
for c in cat_cols:
    X_test[c] = X_test[c].astype("category")

# Add station_month_clearsky_ratio (same as predict.py does)
station_ratios = compute_station_clearsky_ratios(train_df, station_col, target_col)
X_test["station_month_clearsky_ratio"] = test_df[station_col].map(station_ratios)

preds_raw = np.zeros(len(X_test), dtype=np.float64)
for m in models:
    preds_raw += m.predict(X_test, num_iteration=m.best_iteration)
preds_raw /= len(models)

logger.info(
    f"Raw test preds: mean={preds_raw.mean():.4f}, min={preds_raw.min():.4f}, max={preds_raw.max():.4f}"
)

# --- Apply bias corrections ---
sample = load_sample_submission(cfg)


def make_submission(preds, label):
    preds_clipped = np.clip(preds, 0, None)  # no negatives
    n_neg = (preds < 0).sum()

    pred_df = pd.DataFrame({id_col: test_df[id_col].to_numpy(), "pred": preds_clipped})
    submission = sample[[id_col]].merge(pred_df, on=id_col, how="left")
    if submission["pred"].isna().any():
        n_missing = submission["pred"].isna().sum()
        logger.warning(f"[{label}] {n_missing} IDs missing, filling with mean")
        submission["pred"] = submission["pred"].fillna(submission["pred"].mean())

    out = pd.DataFrame(
        {
            "ID": submission[id_col],
            "TargetMBE": submission["pred"],
            "TargetRMSE": submission["pred"],
        }
    )

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = paths(cfg).submissions / f"submission_{label}_{stamp}.csv"
    out.to_csv(out_path, index=False)

    logger.success(
        f"[{label}] Wrote {out_path} ({len(out):,} rows) | "
        f"mean={preds_clipped.mean():.2f}, clipped_neg={n_neg}"
    )
    return out_path


# 1. No correction (raw baseline)
make_submission(preds_raw, "raw")

# 2. Global bias correction
preds_global = preds_raw - global_bias
make_submission(preds_global, "global_bias")

# 3. Per-station bias correction
preds_station = preds_raw.copy()
for sid, bias in station_biases.items():
    st_mask = test_df[station_col].to_numpy() == sid
    preds_station[st_mask] -= bias
make_submission(preds_station, "station_bias")

# 4. Per-station bias correction WITHOUT clipping (let negatives through for MBE balance)
pred_df = pd.DataFrame({id_col: test_df[id_col].to_numpy(), "pred": preds_station})
submission = sample[[id_col]].merge(pred_df, on=id_col, how="left")
submission["pred"] = submission["pred"].fillna(submission["pred"].mean())
out = pd.DataFrame(
    {
        "ID": submission[id_col],
        "TargetMBE": submission["pred"],
        "TargetRMSE": submission["pred"],
    }
)
stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
out_path = paths(cfg).submissions / f"submission_station_bias_noclip_{stamp}.csv"
out.to_csv(out_path, index=False)
n_neg = (preds_station < 0).sum()
logger.success(
    f"[station_bias_noclip] Wrote {out_path} ({len(out):,} rows) | "
    f"mean={preds_station.mean():.2f}, negatives={n_neg}"
)
