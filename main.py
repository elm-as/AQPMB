"""End-to-end CLI orchestrator for AQPMB: gap audit, 1-24 h PM2.5 forecasts, exceedance alerts, and wind effect."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.aqpmb_config import AqpmbPipelineConfig
from src.core.aqpmb_contracts import AqpmbEvaluationReport
from src.evaluation.pm_evaluation import build_aqpmb_evaluation_report
from src.ingestion.air_loader import load_air_records
from src.modeling.pm_models import CLIMATOLOGY, LGBM, PERSISTENCE, run_horizon_forecasts
from src.visualization.aqpmb_static_figures import FIGURE_FILES, render_aqpmb_figures


def _value(table: pd.DataFrame, key: tuple[int, str, str]) -> float:
    """One metric from (horizon, model, column)."""
    horizon, model, column = key
    row = table[(table["horizon"] == horizon) & (table["model"] == model)]
    return round(float(row[column].iloc[0]), 3)


def _primary_kpis(report: AqpmbEvaluationReport) -> dict[str, float]:
    """Headline numbers quoted in the README and the hub."""
    errors, alerts = report.errors_df, report.alerts_df
    wind = report.wind_df.set_index(["wind_dir", "wind_band"])["median_pm25"]
    kpis = {f"lgbm_skill_{h}h_pct": _value(errors, (h, LGBM, "skill_vs_persistence_pct")) for h in (1, 6, 24)}
    kpis.update({
        "persistence_rmse_1h": _value(errors, (1, PERSISTENCE, "rmse")), "lgbm_rmse_1h": _value(errors, (1, LGBM, "rmse")),
        "persistence_rmse_24h": _value(errors, (24, PERSISTENCE, "rmse")), "lgbm_rmse_24h": _value(errors, (24, LGBM, "rmse")),
        "climatology_rmse_24h": _value(errors, (24, CLIMATOLOGY, "rmse")),
        "lgbm_alert_auc_24h": _value(alerts, (24, LGBM, "auc")), "lgbm_alert_recall_24h": _value(alerts, (24, LGBM, "recall_pct")),
        "median_pm_nw_strong": float(wind[("NW", "> 50")]), "median_pm_se_calm": float(wind[("SE", "< 5")]),
    })
    return kpis


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows with rounded floats."""
    return json.loads(table.round(4).to_json(orient="records", date_format="iso"))


def execute_aqpmb_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = AqpmbPipelineConfig.create_default(root_dir)
    records = load_air_records(config.paths.raw_csv_path, config.model)
    forecasts = run_horizon_forecasts(records.hourly, config.model)
    report = build_aqpmb_evaluation_report(records.hourly, forecasts)
    results = {
        "dataset": {"hours": len(records.hourly), "first_hour": str(records.hourly["timestamp"].min()),
                    "last_hour": str(records.hourly["timestamp"].max()),
                    "pm25_median": float(records.hourly["pm25"].median()),
                    "hours_above_75_pct": round(100 * float((records.hourly["pm25"].dropna() > 75).mean()), 1)},
        "audit": _records(records.audit_df),
        "kpis": _primary_kpis(report),
        "errors": _records(report.errors_df),
        "alerts": _records(report.alerts_df),
        "wind": _records(report.wind_df),
    }
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_aqpmb_figures(report, config.paths.images_dir, config.theme)
    return results


if __name__ == "__main__":
    output = execute_aqpmb_pipeline(Path(__file__).parent)
    print(json.dumps({"dataset": output["dataset"], "audit": output["audit"], "kpis": output["kpis"]}, indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
