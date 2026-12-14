"""Forecast features known at issue time t: PM2.5 lags, current weather, recent weather changes, and calendar."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.aqpmb_config import PM_LAGS, WIND_DIRECTIONS


def build_issue_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per issue hour t, using only information available at t."""
    log_pm = hourly["log_pm25"]
    lags = {f"log_pm_lag_{k}h": log_pm.shift(k) for k in PM_LAGS}
    rolling = {"log_pm_mean_24h": log_pm.rolling(24, min_periods=18).mean()}
    changes = {"pressure_change_3h": hourly["pressure"].diff(3), "dew_point_change_3h": hourly["dew_point"].diff(3),
               "dew_point_change_24h": hourly["dew_point"].diff(24)}
    directions = {f"wind_{d}": (hourly["wind_dir"] == d).astype(float) for d in WIND_DIRECTIONS}
    angle = 2 * np.pi * hourly["timestamp"].dt.hour / 24
    calendar = {"hour_sin": np.sin(angle), "hour_cos": np.cos(angle), "month": hourly["timestamp"].dt.month.astype(float),
                "day_of_week": hourly["timestamp"].dt.dayofweek.astype(float)}
    weather = hourly[["dew_point", "temperature", "pressure", "snow_hours", "rain_hours"]].assign(
        log_wind_hours_speed=np.log1p(hourly["wind_hours_speed"]))
    return pd.concat([weather, pd.DataFrame({**lags, **rolling, **changes, **directions, **calendar})], axis=1)


def add_horizon_target(hourly: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Issue time, target time, PM2.5 at t + horizon (in log and in µg/m³), and whether that value was interpolated."""
    return pd.DataFrame({
        "issue_time": hourly["timestamp"], "target_time": hourly["timestamp"].shift(-horizon),
        "target_log": hourly["log_pm25"].shift(-horizon), "target_pm25": hourly["pm25"].shift(-horizon),
        "target_interpolated": hourly["pm25_interpolated"].shift(-horizon).fillna(True).astype(bool),
        "target_month": hourly["timestamp"].shift(-horizon).dt.month, "target_hour": hourly["timestamp"].shift(-horizon).dt.hour,
    })


def build_horizon_frame(hourly: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Features at t and target at t + horizon; rows with a missing target or current PM2.5 are dropped."""
    frame = pd.concat([add_horizon_target(hourly, horizon), build_issue_features(hourly)], axis=1)
    usable = frame["target_log"].notna() & frame["log_pm_lag_0h"].notna()
    return frame[usable].reset_index(drop=True)


def model_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Every column built by build_issue_features."""
    excluded = {"issue_time", "target_time", "target_log", "target_pm25", "target_interpolated", "target_month", "target_hour"}
    return [c for c in frame.columns if c not in excluded]
