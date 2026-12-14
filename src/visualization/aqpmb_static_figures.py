"""Static 300 DPI figures: skill by horizon, wind-direction effect, and the month x hour profile."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.aqpmb_config import MODEL_NAMES, PlotThemeConfig
from src.core.aqpmb_contracts import AqpmbEvaluationReport
from src.evaluation.pm_evaluation import WIND_LABELS

FIGURE_FILES: tuple[str, ...] = ("aqpmb_horizon_errors.png", "aqpmb_wind_cleaning.png", "aqpmb_month_hour_profile.png")


def _style_axis(axis, theme: PlotThemeConfig) -> None:
    """Shared axis styling."""
    axis.set_facecolor(theme.surface_bg)
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def plot_horizon_errors(report: AqpmbEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """RMSE and alert AUC per horizon and model."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=theme.page_bg)
    colors = dict(zip(MODEL_NAMES, (theme.slate, theme.amber, theme.violet, theme.teal)))
    for name in MODEL_NAMES:
        errors = report.errors_df[report.errors_df["model"] == name]
        alerts = report.alerts_df[report.alerts_df["model"] == name]
        axes[0].plot(errors["horizon"], errors["rmse"], marker="o", color=colors[name], linewidth=2, label=name)
        axes[1].plot(alerts["horizon"], alerts["auc"], marker="o", color=colors[name], linewidth=2, label=name)
    axes[0].set_ylabel("RMSE (µg/m³), 2013-2014")
    axes[0].set_title("Forecast error", loc="left", fontweight="bold", color=theme.navy)
    axes[1].set_ylabel("AUC, PM2.5 above 75 µg/m³")
    axes[1].set_title("Exceedance alert", loc="left", fontweight="bold", color=theme.navy)
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xticks([1, 6, 24], ["1 h", "6 h", "24 h"])
        axis.set_xlabel("Horizon")
        _style_axis(axis, theme)
    axes[0].legend(frameon=False, fontsize=8)
    return fig


def plot_wind_cleaning(report: AqpmbEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Median PM2.5 by wind direction and hours of sustained wind."""
    pivot = report.wind_df.pivot(index="wind_band", columns="wind_dir", values="median_pm25").reindex(list(WIND_LABELS))
    fig, axis = plt.subplots(figsize=(9, 4.8), facecolor=theme.page_bg)
    colors = {"NW": theme.teal, "NE": theme.navy, "SE": theme.crimson, "cv": theme.amber}
    for direction in pivot.columns:
        axis.plot(range(len(pivot)), pivot[direction], marker="o", linewidth=2.2, color=colors[direction],
                  label="calm or variable" if direction == "cv" else direction)
    axis.set_xticks(range(len(pivot)), pivot.index)
    axis.set_xlabel("Cumulated wind speed since the wind turned (m/s x hours)")
    axis.set_ylabel("Median PM2.5 (µg/m³)")
    axis.axhline(75, color=theme.slate, linestyle="--", linewidth=1)
    axis.set_title("North winds clean the air, south-east winds bring it back", loc="left", fontweight="bold", color=theme.navy)
    axis.legend(frameon=False)
    _style_axis(axis, theme)
    return fig


def plot_month_hour(report: AqpmbEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Heatmap of median PM2.5 by month and hour."""
    pivot = report.profile_df.pivot(index="month", columns="hour", values="pm25")
    fig, axis = plt.subplots(figsize=(12, 4.8), facecolor=theme.page_bg)
    image = axis.imshow(pivot.to_numpy(), aspect="auto", cmap="magma_r")
    axis.set_yticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    axis.set_xticks(range(0, 24, 3), range(0, 24, 3))
    axis.set_xlabel("Hour of day")
    axis.set_title("Median PM2.5 (µg/m³), 2010-2014", loc="left", fontweight="bold", color=theme.navy)
    fig.colorbar(image, ax=axis, fraction=0.03)
    return fig


def render_aqpmb_figures(report: AqpmbEvaluationReport, images_dir: Path, theme: PlotThemeConfig) -> list[Path]:
    """Write the three figures and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, builder in zip(FIGURE_FILES, (plot_horizon_errors, plot_wind_cleaning, plot_month_hour)):
        fig = builder(report, theme)
        fig.tight_layout()
        fig.savefig(images_dir / name, dpi=theme.dpi, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(images_dir / name)
    return paths
