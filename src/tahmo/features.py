"""Feature engineering.

The most informative features for this challenge come from solar physics:
given a station's lat/lon/elevation and a timestamp, `pvlib` tells us what
the radiation *should* be under clear-sky conditions. Deviations from that
encode both real weather (clouds) and sensor drift — which is exactly what
we're trying to disentangle.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pvlib
from loguru import logger
from pvlib.location import Location
from tqdm import tqdm

from tahmo.utils import load_config, paths

# --------------------------------------------------------------------------
# Solar geometry & clear-sky
# --------------------------------------------------------------------------

SOLAR_FEATURES = [
    "apparent_zenith",
    "zenith",
    "elevation_angle",
    "azimuth",
    "equation_of_time",
    "clearsky_ghi",
    "clearsky_dni",
    "clearsky_dhi",
    "airmass_relative",
    "is_daytime",
]


def compute_solar_features_for_station(
    timestamps: pd.DatetimeIndex,
    latitude: float,
    longitude: float,
    elevation: float,
) -> pd.DataFrame:
    """Compute pvlib solar geometry & clear-sky features for one station.

    Parameters
    ----------
    timestamps : tz-aware DatetimeIndex (UTC recommended)
    latitude, longitude : decimal degrees
    elevation : meters above sea level

    Returns
    -------
    DataFrame indexed by `timestamps`, with the columns in `SOLAR_FEATURES`.
    """
    if timestamps.tz is None:
        timestamps = timestamps.tz_localize("UTC")

    loc = Location(latitude=latitude, longitude=longitude, altitude=elevation, tz="UTC")
    sp = loc.get_solarposition(timestamps)
    cs = loc.get_clearsky(timestamps, model="ineichen")  # GHI / DNI / DHI

    airmass_rel = pvlib.atmosphere.get_relative_airmass(sp["apparent_zenith"])
    airmass_rel = airmass_rel.fillna(0.0)  # nighttime → undefined → 0

    out = pd.DataFrame(
        {
            "apparent_zenith": sp["apparent_zenith"].to_numpy(),
            "zenith": sp["zenith"].to_numpy(),
            "elevation_angle": sp["elevation"].to_numpy(),
            "azimuth": sp["azimuth"].to_numpy(),
            "equation_of_time": sp["equation_of_time"].to_numpy(),
            "clearsky_ghi": cs["ghi"].to_numpy(),
            "clearsky_dni": cs["dni"].to_numpy(),
            "clearsky_dhi": cs["dhi"].to_numpy(),
            "airmass_relative": airmass_rel.to_numpy(),
            "is_daytime": (sp["elevation"].to_numpy() > 0).astype(np.int8),
        },
        index=timestamps,
    )
    return out


def add_solar_features(
    df: pd.DataFrame,
    station_meta: pd.DataFrame,
    station_col: str = "station",
    ts_col: str = "timestamp",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    elev_col: str = "elevation",
) -> pd.DataFrame:
    """Add per-station solar geometry features to a long-format observation table.

    Groups by station so pvlib only needs to run once per station rather than
    per row — a meaningful speedup on millions of 15-min records.
    """
    meta_indexed = station_meta.set_index(station_col)
    out_chunks = []
    for sid, group in tqdm(df.groupby(station_col), desc="solar features"):
        if sid not in meta_indexed.index:
            logger.warning(f"No metadata for station {sid}; skipping.")
            continue
        m = meta_indexed.loc[sid]
        ts = pd.DatetimeIndex(group[ts_col])
        feats = compute_solar_features_for_station(
            ts,
            latitude=float(m[lat_col]),
            longitude=float(m[lon_col]),
            elevation=float(m[elev_col]),
        ).reset_index(drop=True)
        chunk = group.reset_index(drop=True).join(feats)
        out_chunks.append(chunk)
    return pd.concat(out_chunks, axis=0, ignore_index=True)


# --------------------------------------------------------------------------
# Temporal cyclic encodings
# --------------------------------------------------------------------------


def add_temporal_cyclics(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """Sin/cos encodings for hour-of-day and day-of-year so the model
    naturally sees periodicity without month/day step boundaries."""
    ts = pd.to_datetime(df[ts_col])
    hour = ts.dt.hour + ts.dt.minute / 60.0
    doy = ts.dt.dayofyear

    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["month"] = ts.dt.month.astype(np.int8)
    df["year"] = ts.dt.year.astype(np.int16)
    return df


# --------------------------------------------------------------------------
# Rolling / lag features per station
# --------------------------------------------------------------------------


def add_rolling_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    station_col: str = "station",
    ts_col: str = "timestamp",
    windows: tuple[int, ...] = (4, 16, 96),
) -> pd.DataFrame:
    """Rolling means/stds of auxiliary weather columns within each station.

    Rolls weather variables (temperature, humidity) rather than the target,
    so features are valid for both train and test rows. Window units are
    15-min steps: 4 = 1 hour, 16 = 4 hours, 96 = 1 day.
    """
    df = df.sort_values([station_col, ts_col]).copy()
    for col in feature_cols:
        grouped = df.groupby(station_col, group_keys=False)[col]
        short = col.split("(")[0].strip().replace(" ", "_").lower()
        for w in windows:
            df[f"{short}_rollmean_{w}"] = grouped.transform(
                lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean()
            )
            df[f"{short}_rollstd_{w}"] = grouped.transform(
                lambda s, w=w: s.shift(1).rolling(w, min_periods=1).std()
            )
    return df


# --------------------------------------------------------------------------
# Weather interaction features
# --------------------------------------------------------------------------


def add_weather_interactions(
    df: pd.DataFrame,
    temp_col: str = "temperature (degrees Celsius)",
    humidity_col: str = "relativehumidity (-)",
    precip_col: str = "precipitation (mm)",
    station_col: str = "station",
    ts_col: str = "timestamp",
) -> pd.DataFrame:
    """Add physically motivated weather interaction features.

    - rainfall_rolling_1h / _4h: recent precipitation lowers radiation via cloud cover
    - humidity_x_temp: proxy for atmospheric precipitable water vapor
    - diurnal_temp_range: large DTR → clear-sky day; uses previous day's value to avoid leakage
    """
    df = df.sort_values([station_col, ts_col]).copy()

    df["humidity_x_temp"] = df[humidity_col] * df[temp_col]

    grouped_p = df.groupby(station_col, group_keys=False)[precip_col]
    df["rainfall_rolling_1h"] = grouped_p.transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).sum()
    )
    df["rainfall_rolling_4h"] = grouped_p.transform(
        lambda s: s.shift(1).rolling(16, min_periods=1).sum()
    )

    # Previous calendar day's (max - min) temp per station.
    # First day of each station has no prior day → NaN (LightGBM handles this fine).
    df["__date__"] = pd.to_datetime(df[ts_col]).dt.normalize()
    daily_dtr = (
        df.groupby([station_col, "__date__"])[temp_col]
        .agg(lambda x: x.max() - x.min())
        .rename("diurnal_temp_range")
        .reset_index()
    )
    daily_dtr["__date__"] = daily_dtr["__date__"] + pd.Timedelta(days=1)
    df = df.merge(daily_dtr, on=[station_col, "__date__"], how="left")
    df = df.drop(columns=["__date__"])

    return df


# --------------------------------------------------------------------------
# Sensor age (drift proxy)
# --------------------------------------------------------------------------


def add_sensor_age(
    df: pd.DataFrame,
    station_col: str = "station",
    ts_col: str = "timestamp",
) -> pd.DataFrame:
    """Add sensor age features relative to each station's first observation.

    Computes `days_since_first_obs` and `hours_since_first_obs` per station.
    The reference timestamp is the earliest observation for each station
    across the entire dataset (train + test combined), so both splits share
    the same origin.
    """
    df = df.copy()
    ts = pd.to_datetime(df[ts_col])

    # Per-station earliest timestamp
    first_obs = ts.groupby(df[station_col]).transform("min")
    delta = ts - first_obs

    df["days_since_first_obs"] = delta.dt.total_seconds() / 86400.0
    df["hours_since_first_obs"] = delta.dt.total_seconds() / 3600.0

    logger.info(
        f"Sensor age: max {df['days_since_first_obs'].max():.0f} days, "
        f"min {df['days_since_first_obs'].min():.0f} days"
    )
    return df


# --------------------------------------------------------------------------
# Clearsky ratio features
# --------------------------------------------------------------------------

MIN_CLEARSKY_GHI = 50.0  # avoid divide-by-tiny noise


def compute_station_clearsky_ratios(
    df: pd.DataFrame,
    station_col: str,
    target_col: str,
    min_ghi: float = MIN_CLEARSKY_GHI,
) -> pd.Series:
    """Per-station mean(target / clearsky_ghi) from daytime rows.

    Returns a Series indexed by station.
    """
    mask = (df["is_daytime"] == 1) & (df["clearsky_ghi"] > min_ghi) & df[target_col].notna()
    sub = df.loc[mask]
    ratio = sub[target_col] / sub["clearsky_ghi"]
    return ratio.groupby(sub[station_col]).mean()


def add_station_overall_clearsky_ratio(
    df: pd.DataFrame,
    station_col: str,
    target_col: str,
    split_col: str = "__split__",
    min_ghi: float = MIN_CLEARSKY_GHI,
) -> pd.DataFrame:
    """Add per-station overall clearsky ratio (safe — no month-level leakage).

    Computed from training daytime rows only, mapped to all rows.
    """
    df = df.copy()
    train_mask = df[split_col] == "train"
    station_ratios = compute_station_clearsky_ratios(
        df.loc[train_mask], station_col, target_col, min_ghi
    )
    df["station_overall_clearsky_ratio"] = df[station_col].map(station_ratios)
    logger.info(
        f"station_overall_clearsky_ratio: "
        f"mean={df['station_overall_clearsky_ratio'].mean():.3f}, "
        f"std={df['station_overall_clearsky_ratio'].std():.3f}"
    )
    return df


def add_station_month_clearsky_ratio(
    df: pd.DataFrame,
    station_col: str,
    target_col: str,
    ts_col: str = "timestamp",
    split_col: str = "__split__",
    min_ghi: float = MIN_CLEARSKY_GHI,
) -> pd.DataFrame:
    """Per-station × calendar-month clearsky ratio as a static feature.

    Odd months: computed directly from training daytime rows.
    Even months: average of the two neighboring odd months (e.g. Feb = mean(Jan, Mar)).
    This lets the model see seasonal cloud climatology per station without leaking
    even-month targets (which don't exist in training data).
    """
    df = df.copy()
    train_rows = df[split_col] == "train"
    df["_month"] = pd.to_datetime(df[ts_col]).dt.month

    sub = df.loc[
        train_rows
        & (df["is_daytime"] == 1)
        & (df["clearsky_ghi"] > min_ghi)
        & df[target_col].notna()
    ]
    sub_month = pd.to_datetime(sub[ts_col]).dt.month
    ratio = sub[target_col] / sub["clearsky_ghi"]

    sm = ratio.groupby([sub[station_col], sub_month]).mean().unstack(level=1)
    sm.columns = sm.columns.astype(int)

    # Interpolate even months from neighboring odd months
    for even_m, (lo, hi) in {2: (1, 3), 4: (3, 5), 6: (5, 7), 8: (7, 9), 10: (9, 11), 12: (11, 1)}.items():
        lo_col = sm[lo] if lo in sm.columns else pd.Series(np.nan, index=sm.index)
        hi_col = sm[hi] if hi in sm.columns else pd.Series(np.nan, index=sm.index)
        avg = (lo_col + hi_col) / 2
        sm[even_m] = avg.fillna(lo_col).fillna(hi_col)

    # Melt to (station, month) → ratio for merge
    sm_long = sm.stack(future_stack=True).rename("station_month_clearsky_ratio").reset_index()
    sm_long.columns = [station_col, "_month", "station_month_clearsky_ratio"]
    sm_long["_month"] = sm_long["_month"].astype(int)

    df = df.merge(sm_long, on=[station_col, "_month"], how="left")
    df = df.drop(columns=["_month"])

    n_null = int(df["station_month_clearsky_ratio"].isna().sum())
    logger.info(
        f"station_month_clearsky_ratio: "
        f"mean={df['station_month_clearsky_ratio'].mean():.3f}, "
        f"std={df['station_month_clearsky_ratio'].std():.3f}, "
        f"nulls={n_null}"
    )
    return df


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------


def build_features(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Build the full feature table and write it to data/processed/."""
    from tahmo.data import (
        load_station_metadata,
        load_test,
        load_train,
        parse_timestamps,
    )

    cfg = cfg or load_config()
    cols = cfg["columns"]
    feat_cfg = cfg["features"]

    train = parse_timestamps(load_train(cfg), cols["timestamp"]).to_pandas()
    test = parse_timestamps(load_test(cfg), cols["timestamp"]).to_pandas()
    meta = load_station_metadata(cfg).to_pandas()

    # Tag splits then concat so feature engineering is consistent across both.
    train["__split__"] = "train"
    test["__split__"] = "test"
    full = pd.concat([train, test], axis=0, ignore_index=True)

    if feat_cfg.get("solar_geometry", True) or feat_cfg.get("clearsky", True):
        full = add_solar_features(
            full,
            station_meta=meta,
            station_col=cols["station_id"],
            ts_col=cols["timestamp"],
            lat_col=cols["latitude"],
            lon_col=cols["longitude"],
            elev_col=cols["elevation"],
        )

    if feat_cfg.get("temporal_cyclics", True):
        full = add_temporal_cyclics(full, ts_col=cols["timestamp"])

    if feat_cfg.get("rolling_stats", True):
        weather_roll_cols = [
            c
            for c in ["temperature (degrees Celsius)", "relativehumidity (-)"]
            if c in full.columns
        ]
        full = add_rolling_features(
            full,
            feature_cols=weather_roll_cols,
            station_col=cols["station_id"],
            ts_col=cols["timestamp"],
            windows=tuple(feat_cfg.get("rolling_windows", [4, 16, 96])),
        )

    if feat_cfg.get("weather_interactions", True):
        full = add_weather_interactions(
            full,
            station_col=cols["station_id"],
            ts_col=cols["timestamp"],
        )

    if feat_cfg.get("sensor_age", True):
        full = add_sensor_age(
            full,
            station_col=cols["station_id"],
            ts_col=cols["timestamp"],
        )

    if feat_cfg.get("clearsky_ratio", True):
        full = add_station_overall_clearsky_ratio(
            full,
            station_col=cols["station_id"],
            target_col=cols["target"],
        )

    if feat_cfg.get("station_month_clearsky_ratio", True):
        full = add_station_month_clearsky_ratio(
            full,
            station_col=cols["station_id"],
            target_col=cols["target"],
            ts_col=cols["timestamp"],
        )

    out_path = paths(cfg).processed / "features.parquet"
    full.to_parquet(out_path, index=False)
    logger.success(f"Wrote {out_path} ({len(full):,} rows, {full.shape[1]} cols)")
    return full


if __name__ == "__main__":
    build_features()
