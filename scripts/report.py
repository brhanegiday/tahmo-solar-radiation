"""Extract feature importance and fold details from saved artifacts."""

import joblib
import numpy as np
import pandas as pd

artifacts = joblib.load("artifacts/lgbm_baseline.joblib")
models = artifacts["models"]

# Use feature names from the first model (includes CV-injected features)
feat_names = models[0].feature_name()
n_feats = len(feat_names)

# Feature importance (average gain across all fold models)
importance = np.zeros(n_feats)
for m in models:
    importance += m.feature_importance(importance_type="gain")
importance /= len(models)

fi = pd.DataFrame({"feature": feat_names, "gain": importance})
fi = fi.sort_values("gain", ascending=False).reset_index(drop=True)

print("=== TOP 25 FEATURES BY GAIN ===")
for i, row in fi.head(25).iterrows():
    marker = ""
    if "clearsky" in row["feature"] and "ratio" in row["feature"]:
        marker = " <-- clearsky_ratio"
    elif "since_first" in row["feature"]:
        marker = " <-- sensor_age"
    print(f"  {i + 1:2d}. {row['feature']:40s} {row['gain']:12.1f}{marker}")

print(f"\nTotal features: {n_feats}")

# Rank specific features
for feat_name in [
    "station_month_clearsky_ratio",
    "station_overall_clearsky_ratio",
    "days_since_first_obs",
    "hours_since_first_obs",
]:
    if feat_name in fi["feature"].values:
        rank = fi[fi["feature"] == feat_name].index[0] + 1
        gain = fi[fi["feature"] == feat_name]["gain"].values[0]
        print(f"  {feat_name}: rank #{rank}/{n_feats}, gain={gain:.1f}")

# Fold scores
print("\n=== FOLD SCORES (current model) ===")
holdout_months = [1, 3, 5, 7, 9, 11]
for i, s in enumerate(artifacts["fold_scores"]):
    month = holdout_months[i]
    month_name = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ][month - 1]
    print(
        f"  Fold {i + 1} (month {month:2d} {month_name}): |MBE|={s['abs_mbe']:.4f}  RMSE={s['rmse']:.4f}  weighted={s['weighted']:.4f}"
    )

ov = artifacts["overall_score"]
print(
    f"  OOF overall:             |MBE|={ov['abs_mbe']:.4f}  RMSE={ov['rmse']:.4f}  weighted={ov['weighted']:.4f}"
)
