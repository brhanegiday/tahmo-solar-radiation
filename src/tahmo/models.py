"""LightGBM baseline.

A single global model with `station` encoded as a categorical. Trained
with leave-one-odd-month-out CV, producing out-of-fold predictions for honest
local scoring and a model per fold for ensembling on the test set.
"""

from __future__ import annotations

from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from loguru import logger

from tahmo.utils import load_config, paths, set_seed
from tahmo.validation import competition_score, leave_one_odd_month_out, per_station_score

# --------------------------------------------------------------------------
# Feature selection helpers
# --------------------------------------------------------------------------

EXCLUDE_COLS = {
    "ID",
    "id",
    "__split__",
    "timestamp",
    "station_name",  # human-readable alias for station — redundant with station categorical
}


def select_features(df: pd.DataFrame, target_col: str, station_col: str) -> list[str]:
    """All numeric/categorical columns except metadata, ID, and the target itself."""
    feats = [c for c in df.columns if c not in EXCLUDE_COLS and c != target_col]
    # Keep station_id — LightGBM will treat it as categorical.
    return feats


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def train_lgbm(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train LightGBM with even-month CV. Returns models, OOF preds, and scores."""
    cfg = cfg or load_config()
    set_seed(cfg["seed"])

    cols = cfg["columns"]
    target_col = cols["target"]
    station_col = cols["station_id"]
    ts_col = cols["timestamp"]

    feat_path = paths(cfg).processed / "features.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"{feat_path} missing. Run `make features` first to build the feature table."
        )
    full = pd.read_parquet(feat_path)
    train_df = full.loc[full["__split__"] == "train"].reset_index(drop=True)
    if target_col not in train_df.columns:
        raise KeyError(
            f"Target column '{target_col}' not found in train. "
            "Update `columns.target` in configs/config.yaml."
        )

    feat_cols = select_features(train_df, target_col, station_col)
    cat_cols = [c for c in [station_col, "country"] if c in feat_cols]
    logger.info(f"Using {len(feat_cols)} features ({len(cat_cols)} categorical)")

    X = train_df[feat_cols]
    y = train_df[target_col].to_numpy()

    # LightGBM needs categorical columns as `category` dtype.
    # Conversion happens inside the CV loop to ensure train/valid share category levels.

    params = dict(cfg["lgbm"])
    num_round = params.pop("num_boost_round", 5000)
    early_stop = params.pop("early_stopping_rounds", 200)
    params["seed"] = cfg["seed"]

    holdout_months = tuple(cfg["validation"]["holdout_months"])
    oof = np.full(len(train_df), np.nan)
    fold_models: list[lgb.Booster] = []
    fold_scores: list[dict[str, float]] = []

    for fold_i, (tr_idx, va_idx) in enumerate(
        leave_one_odd_month_out(train_df, ts_col=ts_col, holdout_months=holdout_months), start=1
    ):
        # --- Fold-aware station clearsky ratio (leave-one-month-out) ---
        from tahmo.features import compute_station_clearsky_ratios

        tr_data = train_df.iloc[tr_idx]
        tr_months = pd.to_datetime(tr_data[ts_col]).dt.month.to_numpy()

        X_tr = X.iloc[tr_idx].copy()
        X_va = X.iloc[va_idx].copy()

        # Use raw station strings for map lookups (before category conversion)
        tr_stations = train_df[station_col].iloc[tr_idx]
        va_stations = train_df[station_col].iloc[va_idx]

        # Training rows: leave-one-month-out to avoid target leakage
        smcr_tr = np.full(len(tr_idx), np.nan)
        for m in np.unique(tr_months):
            exclude_m = tr_data[tr_months != m]
            ratios_excl = compute_station_clearsky_ratios(exclude_m, station_col, target_col)
            mask_m = tr_months == m
            smcr_tr[mask_m] = tr_stations.iloc[np.where(mask_m)[0]].map(ratios_excl).to_numpy()
        X_tr["station_month_clearsky_ratio"] = smcr_tr

        # Validation rows: use all training fold data (no leakage — held-out month)
        station_ratios_all = compute_station_clearsky_ratios(tr_data, station_col, target_col)
        X_va["station_month_clearsky_ratio"] = va_stations.map(station_ratios_all).to_numpy()

        # Set categorical columns with shared category set
        for c in cat_cols:
            cat_type = pd.CategoricalDtype(categories=train_df[c].unique())
            X_tr[c] = X_tr[c].astype(cat_type)
            X_va[c] = X_va[c].astype(cat_type)

        dtrain = lgb.Dataset(X_tr, y[tr_idx], categorical_feature=cat_cols)
        dvalid = lgb.Dataset(X_va, y[va_idx], reference=dtrain)

        model = lgb.train(
            params,
            dtrain,
            num_boost_round=num_round,
            valid_sets=[dtrain, dvalid],
            valid_names=["train", "valid"],
            callbacks=[
                lgb.early_stopping(early_stop, verbose=False),
                lgb.log_evaluation(period=200),
            ],
        )
        preds = model.predict(X_va, num_iteration=model.best_iteration)

        score_before = competition_score(y[va_idx], preds)

        # Clip to [0, ∞) — negative radiation is physically impossible.
        # We don't clip to clearsky_ghi upper bound because real radiation
        # can exceed Ineichen clear-sky during cloud-edge enhancement events.
        preds_clipped = np.clip(preds, 0, None)

        score_after = competition_score(y[va_idx], preds_clipped)

        oof[va_idx] = preds_clipped
        fold_scores.append(score_after)
        fold_models.append(model)

        logger.info(
            f"Fold {fold_i} before | |MBE|={score_before['abs_mbe']:.4f} "
            f"RMSE={score_before['rmse']:.4f} weighted={score_before['weighted']:.4f}"
        )
        logger.info(
            f"Fold {fold_i}  after | |MBE|={score_after['abs_mbe']:.4f} "
            f"RMSE={score_after['rmse']:.4f} weighted={score_after['weighted']:.4f}"
        )

    # OOF rows that were ever in a validation fold
    mask = ~np.isnan(oof)
    overall = competition_score(y[mask], oof[mask])
    logger.success(
        f"OOF | |MBE|={overall['abs_mbe']:.4f} "
        f"RMSE={overall['rmse']:.4f} weighted={overall['weighted']:.4f}"
    )

    # Per-station OOF score — mirrors the Zindi leaderboard aggregation
    ps = per_station_score(train_df[mask], y[mask], oof[mask], station_col=station_col)
    logger.success(
        f"OOF per-station | |MBE|={ps['per_station_abs_mbe']:.4f} "
        f"RMSE={ps['per_station_rmse']:.4f} "
        f"weighted={ps['per_station_weighted']:.4f}  ← local leaderboard estimate"
    )
    logger.info("\n" + ps["detail"].to_string())

    artifacts_dir = paths(cfg).root / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    joblib.dump(
        {
            "models": fold_models,
            "feat_cols": feat_cols,
            "cat_cols": cat_cols,
            "oof": oof,
            "fold_scores": fold_scores,
            "overall_score": overall,
            "per_station_score": {k: v for k, v in ps.items() if k != "detail"},
            "station_oof_bias": ps["detail"]["mbe"],  # Series[station → mean(pred-true)]
            "config": cfg,
        },
        artifacts_dir / "lgbm_baseline.joblib",
    )
    logger.info(f"Saved models → {artifacts_dir / 'lgbm_baseline.joblib'}")

    return {
        "models": fold_models,
        "oof": oof,
        "fold_scores": fold_scores,
        "overall_score": overall,
        "per_station_score": ps,
    }


if __name__ == "__main__":
    train_lgbm()
