"""Errors and skill per horizon, exceedance alerts, wind-direction effect, and the month x hour profile."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.core.aqpmb_config import ALERT_THRESHOLD
from src.core.aqpmb_contracts import AqpmbEvaluationReport
from src.modeling.pm_models import PERSISTENCE

WIND_BINS: tuple[float, ...] = (0, 5, 20, 50, 1e9)
WIND_LABELS: tuple[str, ...] = ("< 5", "5-20", "20-50", "> 50")


def score_forecasts(group: pd.DataFrame) -> pd.Series:
    """RMSE, MAE, and RMSE on log scale."""
    errors = group["prediction"] - group["actual"]
    log_errors = np.log1p(group["prediction"]) - np.log1p(group["actual"])
    return pd.Series({"rmse": float(np.sqrt((errors ** 2).mean())), "mae": float(errors.abs().mean()),
                      "rmse_log": float(np.sqrt((log_errors ** 2).mean())), "n_hours": len(group)})


def build_error_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Errors per horizon and model over 2013-2014, with RMSE skill against persistence."""
    table = forecasts.groupby(["horizon", "model"]).apply(score_forecasts, include_groups=False).reset_index()
    base = table[table["model"] == PERSISTENCE].set_index("horizon")["rmse"]
    return table.assign(skill_vs_persistence_pct=100 * (1 - table["rmse"] / table["horizon"].map(base)))


def score_alerts(group: pd.DataFrame) -> pd.Series:
    """AUC, recall, precision, and false-alarm rate when the forecast crosses the threshold."""
    actual = group["actual"] > ALERT_THRESHOLD
    alert = group["prediction"] > ALERT_THRESHOLD
    hits = int((actual & alert).sum())
    return pd.Series({
        "auc": float(roc_auc_score(actual, group["prediction"])), "recall_pct": 100 * hits / max(int(actual.sum()), 1),
        "precision_pct": 100 * hits / max(int(alert.sum()), 1), "false_alarm_pct": 100 * float(alert[~actual].mean()),
        "exceedance_pct": 100 * float(actual.mean()),
    })


def build_alert_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Alert quality per horizon and model."""
    return forecasts.groupby(["horizon", "model"]).apply(score_alerts, include_groups=False).reset_index()


def summarize_wind_effect(hourly: pd.DataFrame) -> pd.DataFrame:
    """Median PM2.5 by wind direction and cumulated wind speed; cells under 200 hours are dropped."""
    bands = pd.cut(hourly["wind_hours_speed"], WIND_BINS, labels=WIND_LABELS, right=False)
    frame = hourly.assign(wind_band=bands).dropna(subset=["pm25"])
    table = frame.groupby(["wind_dir", "wind_band"], observed=True)["pm25"].agg(["median", "size"]).reset_index()
    table = table.rename(columns={"median": "median_pm25", "size": "n_hours"})
    return table[table["n_hours"] >= 200].reset_index(drop=True)


def summarize_month_hour(hourly: pd.DataFrame) -> pd.DataFrame:
    """Median PM2.5 for each month and hour of day."""
    frame = hourly.assign(month=hourly["timestamp"].dt.month, hour=hourly["timestamp"].dt.hour)
    return frame.groupby(["month", "hour"], as_index=False)["pm25"].median()


def build_aqpmb_evaluation_report(hourly: pd.DataFrame, forecasts: pd.DataFrame) -> AqpmbEvaluationReport:
    """Assemble every evaluation table."""
    return AqpmbEvaluationReport(errors_df=build_error_table(forecasts), alerts_df=build_alert_table(forecasts),
                                 wind_df=summarize_wind_effect(hourly), profile_df=summarize_month_hour(hourly))
