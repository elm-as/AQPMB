"""Beijing PM2.5 ingestion: schema checks, timestamps, gap audit, and short-gap interpolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.core.aqpmb_config import COLUMN_NAMES, RAW_COLUMNS, AqpmbModelConfig
from src.core.aqpmb_contracts import AirRecords, AqpmbDataError

SOURCE_HINT = "UCI 'Beijing PM2.5 Data' (id 381), US Embassy station; see the README for the source."


def read_air_csv(path: Path) -> pd.DataFrame:
    """Read the PRSA file, check columns, rename, and build timestamps."""
    if not path.exists():
        raise AqpmbDataError(f"Missing {path.name}. Source: {SOURCE_HINT}")
    frame = pd.read_csv(path)
    if tuple(frame.columns) != RAW_COLUMNS:
        raise AqpmbDataError(f"Unexpected columns: {list(frame.columns)}")
    stamps = pd.to_datetime(frame[["year", "month", "day", "hour"]])
    return frame.rename(columns=COLUMN_NAMES).assign(timestamp=stamps).drop(columns=["No", "day"])


def gap_lengths(missing: pd.Series) -> pd.Series:
    """Length of the run of consecutive missing values each missing hour belongs to (0 when observed)."""
    run_id = (missing != missing.shift()).cumsum()
    lengths = missing.groupby(run_id).transform("size")
    return lengths.where(missing, 0)


def fill_short_gaps(frame: pd.DataFrame, config: AqpmbModelConfig) -> pd.DataFrame:
    """Linear interpolation of PM2.5 inside gaps of at most a few hours; longer gaps stay missing."""
    lengths = gap_lengths(frame["pm25"].isna())
    short = (lengths > 0) & (lengths <= config.max_interpolated_gap_hours)
    interpolated = frame["pm25"].interpolate(limit_area="inside")
    return frame.assign(pm25=frame["pm25"].mask(short, interpolated), pm25_interpolated=short)


def audit_air(frame: pd.DataFrame, config: AqpmbModelConfig) -> pd.DataFrame:
    """Missing PM2.5 hours by gap length, the longest gap, zero readings, and calendar continuity."""
    lengths = gap_lengths(frame["pm25"].isna())
    expected = pd.date_range(frame["timestamp"].min(), frame["timestamp"].max(), freq="h")
    longest = int(lengths.max())
    first_day = frame.loc[lengths == longest, "timestamp"].min()
    return pd.DataFrame([
        {"check": "Hours missing from the calendar", "count": len(expected) - len(frame), "action": "none needed"},
        {"check": "PM2.5 missing", "count": int(frame["pm25"].isna().sum()), "action": "see the next two rows"},
        {"check": f"in gaps of {config.max_interpolated_gap_hours} h or less", "count": int(((lengths > 0) & (lengths <= config.max_interpolated_gap_hours)).sum()),
         "action": "linear interpolation, flagged"},
        {"check": "in longer gaps", "count": int((lengths > config.max_interpolated_gap_hours).sum()),
         "action": f"left missing; longest gap {longest} h from {first_day:%Y-%m-%d}"},
        {"check": "PM2.5 equal to 0", "count": int((frame["pm25"] == 0).sum()), "action": "kept (instrument floor)"},
    ])


def load_air_records(path: Path, config: AqpmbModelConfig) -> AirRecords:
    """Read, audit, and fill short gaps."""
    raw = read_air_csv(path)
    audit = audit_air(raw, config)
    hourly = fill_short_gaps(raw.sort_values("timestamp").reset_index(drop=True), config)
    return AirRecords(hourly=hourly.assign(log_pm25=np.log1p(hourly["pm25"])), audit_df=audit)
