"""Clearsky-ratio model: predict target/clearsky_ghi instead of raw W/m².

This removes the deterministic solar geometry variance and lets LightGBM
focus on clouds, sensor drift, and atmospheric conditions.
"""

from datetime import UTC, datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from loguru import logger

from tahmo.data import load_sample_submission
from tahmo.utils import load_config, paths, set_seed
from tahmo.validation import competition_score, leave_one_odd_month_out, mbe

cfg = load_config()
set_seed(cfg["seed"])

cols = cfg["columns"]
station_col = cols["station_id"]
target_col = cols["target"]
ts_col = cols["timestamp"]
id_col = cols["id"]

# --- Load feature table ---
feat_path = paths(cfg).processed / "features.parquet"
full = pd.read_parquet(feat_path)
train_df = full.loc[full["__split__"] == "train"].reset_index(drop=True)
test_df = full.loc[full["__split__"] == "test"].reset_index(drop=True)

# --- Create ratio target ---
MIN_GHI = 10.0  # threshold to avoid divide-by-noise
daytime_mask_train = train_df["clearsky_ghi"] > MIN_GHI
daytime_mask_test = test_df["clearsky_ghi"] > MIN_GHI

logger.info(
    f"Train daytime rows: {daytime_mask_train.sum():,} / {len(train_df):,} "
    f"({daytime_mask_train.mean() * 100:.1f}%)"
)
logger.info(
    f"Test daytime rows:  {daytime_mask_test.sum():,} / {len(test_df):,} "
    f"({daytime_mask_test.mean() * 100:.1f}%)"
)

# Ratio target for training (only daytime)
train_ratio = (
    train_df.loc[daytime_mask_train, target_col] / train_df.loc[daytime_mask_train, "clearsky_ghi"]
)
logger.info(
    f"Ratio target stats: mean={train_ratio.mean():.3f}, std={train_ratio.std():.3f}, "
    f"min={train_ratio.min():.3f}, max={train_ratio.max():.3f}"
)

# --- Feature selection (same as models.py) ---
EXCLUDE_COLS = {"ID", "id", "__split__", "timestamp", "station_name"}
feat_cols = [c for c in train_df.columns if c not in EXCLUDE_COLS and c != target_col]
cat_cols = [c for c in [station_col, "country"] if c in feat_cols]
logger.info(f"Using {len(feat_cols)} features ({len(cat_cols)} categorical)")

# --- Train on daytime rows only, predict ratio ---
train_day = train_df.loc[daytime_mask_train].reset_index(drop=True)
X_day = train_day[feat_cols]
y_ratio = (train_day[target_col] / train_day["clearsky_ghi"]).to_numpy()
y_raw = train_day[target_col].to_numpy()

params = dict(cfg["lgbm"])
num_round = params.pop("num_boost_round", 5000)
early_stop = params.pop("early_stopping_rounds", 200)
params["seed"] = cfg["seed"]

holdout_months = tuple(cfg["validation"]["holdout_months"])

oof_ratio = np.full(len(train_day), np.nan)
oof_raw = np.full(len(train_df), np.nan)  # full-length for nighttime = 0
fold_models = []
fold_scores_before = []
fold_scores_after = []

for fold_i, (tr_idx, va_idx) in enumerate(
    leave_one_odd_month_out(train_day, ts_col=ts_col, holdout_months=holdout_months), start=1
):
    X_tr = X_day.iloc[tr_idx].copy()
    X_va = X_day.iloc[va_idx].copy()

    # Set categoricals with shared levels
    for c in cat_cols:
        cat_type = pd.CategoricalDtype(categories=train_day[c].unique())
        X_tr[c] = X_tr[c].astype(cat_type)
        X_va[c] = X_va[c].astype(cat_type)

    dtrain = lgb.Dataset(X_tr, y_ratio[tr_idx], categorical_feature=cat_cols)
    dvalid = lgb.Dataset(X_va, y_ratio[va_idx], reference=dtrain)

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_round,
        valid_sets=[dtrain, dvalid],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(early_stop, verbose=False),
            lgb.log_evaluation(period=500),
        ],
    )

    # Predict ratio, convert back to W/m²
    pred_ratio = model.predict(X_va, num_iteration=model.best_iteration)
    clearsky_va = train_day["clearsky_ghi"].iloc[va_idx].to_numpy()
    pred_wm2 = pred_ratio * clearsky_va

    # Score BEFORE bias correction (in W/m² against raw target)
    score_before = competition_score(y_raw[va_idx], pred_wm2)
    fold_scores_before.append(score_before)

    oof_ratio[va_idx] = pred_ratio
    fold_models.append(model)

    logger.info(
        f"Fold {fold_i} raw   | |MBE|={score_before['abs_mbe']:.4f} "
        f"RMSE={score_before['rmse']:.4f} weighted={score_before['weighted']:.4f}"
    )

# --- OOF overall (daytime only, in W/m²) ---
mask = ~np.isnan(oof_ratio)
oof_wm2 = oof_ratio[mask] * train_day["clearsky_ghi"].to_numpy()[mask]
y_oof = y_raw[mask]

overall_before = competition_score(y_oof, oof_wm2)
logger.success(
    f"OOF (daytime) before bias | |MBE|={overall_before['abs_mbe']:.4f} "
    f"RMSE={overall_before['rmse']:.4f} weighted={overall_before['weighted']:.4f}"
)

# --- Per-station bias correction on OOF ---
stations_day = train_day[station_col].to_numpy()
station_biases = {}
for sid in np.unique(stations_day):
    st_mask = mask & (stations_day == sid)
    if st_mask.sum() > 0:
        station_biases[sid] = mbe(
            y_oof[mask][stations_day[mask] == sid], oof_wm2[stations_day[mask] == sid]
        )

logger.info(
    f"Per-station biases: mean={np.mean(list(station_biases.values())):+.2f}, "
    f"std={np.std(list(station_biases.values())):.2f}"
)

oof_corrected = oof_wm2.copy()
for sid, bias in station_biases.items():
    st_mask_oof = stations_day[mask] == sid
    oof_corrected[st_mask_oof] -= bias

overall_after = competition_score(y_oof, oof_corrected)
logger.success(
    f"OOF (daytime) after bias  | |MBE|={overall_after['abs_mbe']:.4f} "
    f"RMSE={overall_after['rmse']:.4f} weighted={overall_after['weighted']:.4f}"
)

# --- Include nighttime rows (predicted as 0, actual should be ~0) ---
# Build full OOF including nighttime
train_day_indices = train_df.index[daytime_mask_train].to_numpy()
full_oof = np.zeros(len(train_df))
full_oof_corrected = np.zeros(len(train_df))

# Map daytime OOF back
day_oof_idx = 0
for i, orig_idx in enumerate(train_day_indices):
    if mask[i]:
        full_oof[orig_idx] = oof_wm2[day_oof_idx]
        full_oof_corrected[orig_idx] = oof_corrected[day_oof_idx]
        day_oof_idx += 1

# Full OOF score (including nighttime = 0)
full_mask = np.zeros(len(train_df), dtype=bool)
full_mask[train_day_indices[mask]] = True
# Also mark nighttime rows as valid (predicted 0)
nighttime_mask = ~daytime_mask_train
full_mask = full_mask | nighttime_mask.to_numpy()

y_full = train_df[target_col].to_numpy()
overall_full = competition_score(y_full[full_mask], full_oof[full_mask])
overall_full_corr = competition_score(y_full[full_mask], full_oof_corrected[full_mask])
logger.success(
    f"OOF (full incl night) before bias | |MBE|={overall_full['abs_mbe']:.4f} "
    f"RMSE={overall_full['rmse']:.4f} weighted={overall_full['weighted']:.4f}"
)
logger.success(
    f"OOF (full incl night) after bias  | |MBE|={overall_full_corr['abs_mbe']:.4f} "
    f"RMSE={overall_full_corr['rmse']:.4f} weighted={overall_full_corr['weighted']:.4f}"
)

# --- Generate test predictions ---
logger.info("Generating test predictions...")

X_test_all = test_df[feat_cols].copy()
for c in cat_cols:
    cat_type = pd.CategoricalDtype(categories=train_day[c].unique())
    X_test_all[c] = X_test_all[c].astype(cat_type)

# Average fold model predictions (ratio)
test_ratio = np.zeros(len(test_df), dtype=np.float64)
for m in fold_models:
    test_ratio += m.predict(X_test_all, num_iteration=m.best_iteration)
test_ratio /= len(fold_models)

# Convert to W/m²
test_wm2 = test_ratio * test_df["clearsky_ghi"].to_numpy()

# Nighttime: force to 0
test_wm2[~daytime_mask_test] = 0.0

# Per-station bias correction
test_stations = test_df[station_col].to_numpy()
for sid, bias in station_biases.items():
    st_mask = test_stations == sid
    test_wm2[st_mask] -= bias

logger.info(
    f"Test preds: mean={test_wm2.mean():.2f}, min={test_wm2.min():.2f}, "
    f"max={test_wm2.max():.2f}, negatives={(test_wm2 < 0).sum()}"
)

# --- Write submission ---
sample = load_sample_submission(cfg)
pred_df = pd.DataFrame({id_col: test_df[id_col].to_numpy(), "pred": test_wm2})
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
out_path = paths(cfg).submissions / f"submission_ratio_model_{stamp}.csv"
out.to_csv(out_path, index=False)
logger.success(f"Wrote {out_path} ({len(out):,} rows)")

# Save artifacts
artifacts_dir = paths(cfg).root / "artifacts"
joblib.dump(
    {
        "models": fold_models,
        "feat_cols": feat_cols,
        "cat_cols": cat_cols,
        "station_biases": station_biases,
        "oof_ratio": oof_ratio,
        "config": cfg,
    },
    artifacts_dir / "ratio_model.joblib",
)
logger.info("Saved ratio model artifacts")
