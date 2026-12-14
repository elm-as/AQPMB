"""Immutable domain contracts and custom exception for AQPMB."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class AqpmbDataError(ValueError):
    """Raised when the PRSA file is missing or fails schema checks."""


@dataclass(frozen=True)
class AirRecords:
    """Hourly observations (short gaps filled, flag kept) and the audit table."""

    hourly: pd.DataFrame
    audit_df: pd.DataFrame


@dataclass(frozen=True)
class AqpmbEvaluationReport:
    """Errors per horizon and model, alert scores, wind effect, and the month x hour profile."""

    errors_df: pd.DataFrame
    alerts_df: pd.DataFrame
    wind_df: pd.DataFrame
    profile_df: pd.DataFrame
