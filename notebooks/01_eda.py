"""Starter EDA - open in VS Code, run cells with Shift+Enter (Interactive Window).

This is a `.py` file with `# %%` cell markers, not a `.ipynb`. Cleaner diffs,
runs as a script too, and you can convert with:
    jupyter nbconvert --to notebook --execute notebooks/01_eda.py
"""

# %% Imports
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from tahmo.data import load_station_metadata, load_test, load_train, parse_timestamps
from tahmo.features import compute_solar_features_for_station
from tahmo.utils import load_config

cfg = load_config()
cols = cfg["columns"]
sns.set_theme(context="notebook", style="whitegrid")

# %% Load
train = parse_timestamps(load_train(cfg), cols["timestamp"]).to_pandas()
test = parse_timestamps(load_test(cfg), cols["timestamp"]).to_pandas()
meta = load_station_metadata(cfg).to_pandas()

print("Train:", train.shape, "| Test:", test.shape, "| Stations:", meta.shape)
train.head()

# %% Schema check - what columns do we actually have?
print("Train columns:", list(train.columns))
print("Test columns: ", list(test.columns))
print("Meta columns: ", list(meta.columns))

# %% Coverage map — when does each station have data?
coverage = (
    train.assign(date=lambda d: pd.to_datetime(d[cols["timestamp"]]).dt.date)
    .groupby([cols["station_id"], "date"])
    .size()
    .reset_index(name="n_obs")
)
print(coverage.head())
print(f"Stations: {coverage[cols['station_id']].nunique()}")
print(f"Date range: {coverage['date'].min()} -> {coverage['date'].max()}")

# %% Pick a station and look at observed vs pvlib clear-sky
station_id = meta[cols["station_id"]].iloc[0]
station = meta.loc[meta[cols["station_id"]] == station_id].iloc[0]
sub = train.loc[train[cols["station_id"]] == station_id].copy()
sub = sub.sort_values(cols["timestamp"]).reset_index(drop=True)

solar = compute_solar_features_for_station(
    pd.DatetimeIndex(sub[cols["timestamp"]]),
    latitude=float(station[cols["latitude"]]),
    longitude=float(station[cols["longitude"]]),
    elevation=float(station[cols["elevation"]]),
).reset_index(drop=True)

sub = sub.join(solar)
sub.head()

# %% Plot a representative week - observed vs clear-sky GHI
window = sub.iloc[: 96 * 7]  # one week of 15-min data
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(window[cols["timestamp"]], window["clearsky_ghi"], label="Clear-sky GHI (pvlib)", lw=1.2)
if cols["target"] in window.columns:
    ax.plot(window[cols["timestamp"]], window[cols["target"]], label="Observed", lw=1.0, alpha=0.8)
ax.set_title(f"Station {station_id} - first week")
ax.set_ylabel("Shortwave radiation (W/m2)")
ax.legend()
plt.tight_layout()
plt.show()

# %% Drift signature: monthly mean residual (observed - clearsky) over time
if cols["target"] in sub.columns:
    sub["residual"] = sub[cols["target"]] - sub["clearsky_ghi"]
    monthly = (
        sub.assign(month=pd.to_datetime(sub[cols["timestamp"]]).dt.to_period("M"))
        .groupby("month")["residual"]
        .mean()
        .reset_index()
    )
    monthly["month"] = monthly["month"].dt.to_timestamp()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(monthly["month"], monthly["residual"], marker="o")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(f"Station {station_id} - monthly mean (observed - clear-sky)")
    ax.set_ylabel("Residual (W/m2)")
    plt.tight_layout()
    plt.show()

# %% Distribution of values
if cols["target"] in train.columns:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(train[cols["target"]].dropna(), bins=80, ax=ax)
    ax.set_title("Target distribution (training)")
    plt.tight_layout()
    plt.show()

# %% Map of stations
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(meta[cols["longitude"]], meta[cols["latitude"]], s=14, alpha=0.7)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title(f"TAHMO stations in dataset (n={len(meta)})")
plt.tight_layout()
plt.show()

# %% Save a small per-station summary for later reference
out_dir = Path("data/interim")
out_dir.mkdir(parents=True, exist_ok=True)
summary = (
    train.groupby(cols["station_id"])
    .agg(
        n_obs=(cols["timestamp"], "count"),
        first_ts=(cols["timestamp"], "min"),
        last_ts=(cols["timestamp"], "max"),
    )
    .reset_index()
)
summary.to_csv(out_dir / "station_coverage.csv", index=False)
print(f"Wrote {out_dir / 'station_coverage.csv'}")
