"""Frozen configuration dataclasses, column registry, horizons, and model names for AQPMB."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RAW_COLUMNS: tuple[str, ...] = ("No", "year", "month", "day", "hour", "pm2.5", "DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir")
COLUMN_NAMES: dict[str, str] = {
    "pm2.5": "pm25", "DEWP": "dew_point", "TEMP": "temperature", "PRES": "pressure", "cbwd": "wind_dir",
    "Iws": "wind_hours_speed", "Is": "snow_hours", "Ir": "rain_hours",
}
WIND_DIRECTIONS: tuple[str, ...] = ("NW", "NE", "SE", "cv")
HORIZONS: tuple[int, ...] = (1, 6, 24)
PM_LAGS: tuple[int, ...] = (0, 1, 2, 3, 6, 12, 24)
MODEL_NAMES: tuple[str, ...] = ("Persistence", "Climatology (month x hour)", "Ridge on logs", "LightGBM on logs")
TEST_YEARS: tuple[int, ...] = (2013, 2014)
ALERT_THRESHOLD: float = 75.0


@dataclass(frozen=True)
class AqpmbPathConfig:
    """Filesystem paths for the PRSA file, artifacts, and figures."""

    project_root: Path
    raw_csv_path: Path
    artifacts_dir: Path
    images_dir: Path
    results_json_path: Path


@dataclass(frozen=True)
class AqpmbModelConfig:
    """Gap limits and model settings."""

    max_interpolated_gap_hours: int = 3
    ridge_alpha: float = 1.0
    lgbm_rounds: int = 500
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_min_child_samples: int = 50
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Air-quality palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    violet: str = "#7C3AED"
    dpi: int = 300


@dataclass(frozen=True)
class AqpmbPipelineConfig:
    """Master immutable configuration for AQPMB."""

    paths: AqpmbPathConfig
    model: AqpmbModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> AqpmbPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        artifacts = root / "artifacts"
        paths = AqpmbPathConfig(project_root=root, raw_csv_path=root / "data" / "raw" / "PRSA_data_2010.1.1-2014.12.31.csv",
                                artifacts_dir=artifacts, images_dir=root / "images", results_json_path=artifacts / "results.json")
        return cls(paths=paths, model=AqpmbModelConfig(), theme=PlotThemeConfig())
