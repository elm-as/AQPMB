"""Unit tests for AQPMB gap handling, issue-time features, forward splits, and scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.aqpmb_config import AqpmbModelConfig
from src.core.aqpmb_contracts import AqpmbDataError
from src.evaluation.pm_evaluation import build_error_table, score_alerts
from src.features.air_features import build_horizon_frame, model_feature_columns
from src.ingestion.air_loader import fill_short_gaps, gap_lengths, read_air_csv
from src.modeling.pm_models import PERSISTENCE, predict_climatology, split_by_year

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "PRSA_data_2010.1.1-2014.12.31.csv"


def _hourly(n: int = 24 * 400) -> pd.DataFrame:
    """Synthetic hourly frame with the renamed schema."""
    rng = np.random.default_rng(0)
    stamps = pd.date_range("2012-06-01", periods=n, freq="h")
    pm = rng.gamma(2, 40, n)
    frame = pd.DataFrame({"timestamp": stamps, "year": stamps.year, "month": stamps.month, "hour": stamps.hour, "pm25": pm,
                          "dew_point": rng.normal(0, 10, n), "temperature": rng.normal(12, 10, n), "pressure": rng.normal(1016, 8, n),
                          "wind_dir": rng.choice(["NW", "NE", "SE", "cv"], n), "wind_hours_speed": rng.uniform(0, 100, n),
                          "snow_hours": 0, "rain_hours": 0, "pm25_interpolated": False})
    return frame.assign(log_pm25=np.log1p(frame["pm25"]))


def test_missing_file_raises() -> None:
    with pytest.raises(AqpmbDataError):
        read_air_csv(Path("nope.csv"))


def test_gap_lengths_and_short_gap_fill() -> None:
    frame = pd.DataFrame({"pm25": [10, np.nan, 30, np.nan, np.nan, np.nan, np.nan, 80.0]})
    assert gap_lengths(frame["pm25"].isna()).tolist() == [0, 1, 0, 4, 4, 4, 4, 0]
    filled = fill_short_gaps(frame, AqpmbModelConfig())
    assert filled.loc[1, "pm25"] == 20 and filled["pm25"].isna().sum() == 4
    assert filled["pm25_interpolated"].sum() == 1


def test_target_is_future_and_features_are_past() -> None:
    hourly = _hourly()
    frame = build_horizon_frame(hourly, 6)
    assert ((frame["target_time"] - frame["issue_time"]) == pd.Timedelta(hours=6)).all()
    row = frame.iloc[100]
    position = hourly.index[hourly["timestamp"] == row["issue_time"]][0]
    assert row["log_pm_lag_0h"] == hourly.loc[position, "log_pm25"]
    assert "target_log" not in model_feature_columns(frame)


def test_split_by_year_has_no_overlap() -> None:
    frame = build_horizon_frame(_hourly(), 24)
    train, test = split_by_year(frame, 2013)
    assert train["target_time"].max() < pd.Timestamp("2013-01-01") <= test["target_time"].min()


def test_climatology_uses_month_and_hour() -> None:
    train = pd.DataFrame({"target_month": [1, 1], "target_hour": [0, 1], "target_log": [2.0, 4.0]})
    test = pd.DataFrame({"target_month": [1, 2], "target_hour": [1, 5]})
    assert predict_climatology(train, test).tolist() == [4.0, 3.0]


def test_error_table_skill_and_alert_scores() -> None:
    forecasts = pd.DataFrame({"horizon": 1, "model": [PERSISTENCE, PERSISTENCE, "Other", "Other"],
                              "actual": [10.0, 100.0, 10.0, 100.0], "prediction": [20.0, 80.0, 10.0, 100.0]})
    table = build_error_table(forecasts).set_index("model")
    assert table.loc["Other", "skill_vs_persistence_pct"] == 100.0
    alerts = score_alerts(forecasts[forecasts["model"] == "Other"])
    assert alerts["recall_pct"] == 100.0 and alerts["auc"] == 1.0


@pytest.mark.skipif(not RAW.exists(), reason="raw file not present")
def test_real_file_schema() -> None:
    assert len(read_air_csv(RAW)) == 43824
