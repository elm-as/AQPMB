"""Persistence, month x hour climatology, ridge, and LightGBM PM2.5 forecasts with yearly forward refits."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.aqpmb_config import HORIZONS, MODEL_NAMES, TEST_YEARS, AqpmbModelConfig
from src.features.air_features import build_horizon_frame, model_feature_columns

PERSISTENCE, CLIMATOLOGY, RIDGE, LGBM = MODEL_NAMES


def build_lgbm_model(config: AqpmbModelConfig) -> lgb.LGBMRegressor:
    """LightGBM regressor on log PM2.5."""
    return lgb.LGBMRegressor(
        n_estimators=config.lgbm_rounds, learning_rate=config.lgbm_learning_rate, num_leaves=config.lgbm_num_leaves,
        min_child_samples=config.lgbm_min_child_samples, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=config.seed, verbose=-1,
    )


def build_ridge_model(config: AqpmbModelConfig):
    """Median imputation with missing flags, scaling, and ridge regression."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=config.ridge_alpha))


def predict_climatology(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Mean log PM2.5 of the training years for the target month and hour."""
    table = train.groupby(["target_month", "target_hour"])["target_log"].mean()
    keys = pd.MultiIndex.from_arrays([test["target_month"], test["target_hour"]])
    return table.reindex(keys).fillna(train["target_log"].mean()).to_numpy()


def split_by_year(frame: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on targets before the year; test on measured (not interpolated) targets inside it."""
    start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
    train = frame[frame["target_time"] < start]
    in_year = (frame["target_time"] >= start) & (frame["target_time"] < end)
    return train, frame[in_year & ~frame["target_interpolated"]]


def predict_year(frame: pd.DataFrame, year: int, config: AqpmbModelConfig) -> pd.DataFrame:
    """All four models for one test year, back in µg/m³, long format."""
    train, test = split_by_year(frame, year)
    columns = model_feature_columns(frame)
    logs = {
        PERSISTENCE: test["log_pm_lag_0h"].to_numpy(),
        CLIMATOLOGY: predict_climatology(train, test),
        RIDGE: build_ridge_model(config).fit(train[columns], train["target_log"]).predict(test[columns]),
        LGBM: build_lgbm_model(config).fit(train[columns], train["target_log"]).predict(test[columns]),
    }
    return pd.concat([
        pd.DataFrame({"target_time": test["target_time"].to_numpy(), "year": year, "model": name,
                      "actual": test["target_pm25"].to_numpy(), "prediction": np.expm1(np.clip(values, 0, None))})
        for name, values in logs.items()
    ], ignore_index=True)


def run_horizon_forecasts(hourly: pd.DataFrame, config: AqpmbModelConfig) -> pd.DataFrame:
    """Forecasts for every horizon and test year."""
    parts = []
    for horizon in HORIZONS:
        frame = build_horizon_frame(hourly, horizon)
        parts += [predict_year(frame, year, config).assign(horizon=horizon) for year in TEST_YEARS]
    return pd.concat(parts, ignore_index=True)
