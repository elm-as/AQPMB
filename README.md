<div align="center">

# AQPMB - Beijing PM2.5: Gap Audit, 1-24 h Forecasts, Exceedance Alerts and Wind Cleaning
### 43,824 Hourly Readings of the US Embassy Monitor (2010-2014), Persistence vs Climatology vs Ridge vs LightGBM, Yearly Forward Refits, 75 µg/m³ Alerts

<br/>

![Data](https://img.shields.io/badge/Data-UCI%20Beijing%20PM2.5-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Models](https://img.shields.io/badge/Models-Persistence%20%7C%20Ridge%20%7C%20LightGBM-0F766E?style=flat-square)
![Skill](https://img.shields.io/badge/24h%20skill%20vs%20persistence-11%25-B91C1C?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**How well can tomorrow's fine-particle pollution in Beijing be forecast from today's readings? This project audits the gaps in the monitor record, forecasts PM2.5 1, 6 and 24 hours ahead against the hard-to-beat "same as now" baseline, scores alerts above 75 µg/m³, and shows how much the wind direction decides.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>48.5%</h2><sub>hours above 75 µg/m³, 2010-2014</sub></td>
<td align="center"><h2>-1% / 6% / 11%</h2><sub>LightGBM RMSE skill vs persistence at 1 h / 6 h / 24 h</sub></td>
<td align="center"><h2>0.98 → 0.68</h2><sub>alert AUC, 1 h vs 24 h ahead</sub></td>
<td align="center"><h2>15 vs 97</h2><sub>median µg/m³, sustained north-west wind vs calm south-east</sub></td>
<td align="center"><h2>155 h</h2><sub>longest gap in the record</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Data Dictionary & Audit](#data-dictionary--audit)
6. [Models & Hyperparameters](#models--hyperparameters)
7. [Mathematical Formulation](#mathematical-formulation)
8. [Results](#results)
9. [Visual Evidence](#visual-evidence)
10. [Quickstart & Reproduction](#quickstart--reproduction)
11. [Project Structure](#project-structure)
12. [Scientific Conclusion](#scientific-conclusion)
13. [Roadmap](#roadmap)
14. [Author](#author)

---

## Problem & Protocol

The **UCI Beijing PM2.5 Data** (id 381, Liang et al., 2015) combine the hourly PM2.5 readings of the US Embassy monitor with weather from Beijing Capital International Airport, from January 2010 to December 2014. A health alert or a traffic restriction has to be decided hours ahead, so the question is how far ahead the concentration can be forecast.

- **Audit first.** Rebuild the hourly calendar, measure the gaps in PM2.5, interpolate only gaps of 3 hours or less (flagged), leave longer gaps missing.
- **Issue-time features only.** At hour $t$: PM2.5 now and 1, 2, 3, 6, 12, 24 h ago, 24 h mean, current weather, 3 h and 24 h changes in pressure and dew point, wind direction and cumulated wind speed, calendar. No future weather: an honest setup without a weather forecast.
- **Four models, three horizons.** Persistence (PM2.5 now), month × hour climatology, ridge on logs, LightGBM on logs, for $t+1$, $t+6$ and $t+24$ h.
- **Yearly forward refits.** Fit on targets before 2013, test on 2013; fit before 2014, test on 2014. Only measured (not interpolated) targets are scored.
- **Alerts.** A forecast above 75 µg/m³ (the Chinese Grade II 24-hour limit, applied here to hourly values) triggers an alert; AUC, recall, precision and false-alarm rate.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Gap Audit** | Run-length of missing hours | 176 hours filled in short gaps, 1,891 left missing, longest gap 155 h (September 2010) |
| **No Look-Ahead** | Features from $t$ and before, targets at $t+h$, train targets end before the test year | Scores match what a forecaster would have had |
| **Hard Baseline** | Persistence and climatology reported next to the models | Shows that 1 h ahead no model beats "same as now" |
| **Alert View** | Threshold scores per horizon | Translates RMSE into missed episodes and false alarms |
| **Wind Analysis** | Median PM2.5 by direction and cumulated wind speed | Identifies the main physical driver of the episodes |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `pandas`, `numpy` |
| **Models** | `scikit-learn` (`SimpleImputer` with missing flags, `StandardScaler`, `Ridge`, `roc_auc_score`), `lightgbm` |
| **Visualization** | `matplotlib` (300 DPI PNG) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (11 tests: schema, gap lengths and short-gap fill, target in the future and features in the past, yearly split, climatology, skill and alerts, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["PRSA csv (43,824 hours)"] --> B["Audit: calendar, gaps, zeros"]
    B --> C["Short gaps interpolated and flagged"]
    C --> D["Issue-time features at t"]
    D --> E["Targets t+1, t+6, t+24"]
    E --> F["Persistence, climatology, ridge, LightGBM"]
    F --> G["Refit end 2012 → test 2013, refit end 2013 → test 2014"]
    G --> H["RMSE, skill, alert AUC / recall"]
    C --> I["Wind direction x cumulated speed"]
    H --> J["results.json, 300 DPI PNGs"]
    I --> J

    style B fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style G fill:#CCFBF1,stroke:#0F766E,color:#0F172A
```

### Forecast Sequence

```mermaid
sequenceDiagram
    autonumber
    participant P as Past hours (≤ t)
    participant M as Model
    participant F as Hour t + h
    P->>M: PM2.5 lags, weather now, wind direction and run
    Note over M: no weather after t is used
    M-->>F: PM2.5 forecast and alert if > 75 µg/m³
    F-->>M: Measured value, used only for scoring
```

---

## Data Dictionary & Audit

| Column | Meaning |
|---|---|
| `pm25` | PM2.5 concentration (µg/m³), US Embassy |
| `dew_point`, `temperature`, `pressure` | °C, °C, hPa |
| `wind_dir` | Combined wind direction: NW, NE, SE, cv (calm or variable) |
| `wind_hours_speed` | Wind speed cumulated since the direction last changed (m/s × hours) |
| `snow_hours`, `rain_hours` | Cumulated hours of snow and rain |

| Check | Count | Action |
|---|---:|---|
| Hours missing from the calendar | 0 | none needed |
| PM2.5 missing | 2,067 | see the next two rows |
| in gaps of 3 h or less | 176 | linear interpolation, flagged |
| in longer gaps | 1,891 | left missing; longest gap 155 h from 2010-09-21 |
| PM2.5 equal to 0 | 2 | kept |

---

## Models & Hyperparameters

| Model | Settings |
|---|---|
| Persistence | $\hat y_{t+h} = y_t$ |
| Climatology | Mean of $\log(1+y)$ by target month and hour over the training years |
| Ridge on logs | Median imputation with missing flags, standardization, `alpha = 1` |
| LightGBM on logs | 500 trees, learning rate 0.05, 63 leaves, min 50 rows per leaf, 80% subsampling |

Both learned models predict $\log(1+y_{t+h})$ and are transformed back.

---

## Mathematical Formulation

RMSE skill against persistence at horizon $h$:

$$S_h = 1 - \frac{\text{RMSE}_h(\text{model})}{\text{RMSE}_h(\text{persistence})}$$

Alert at threshold $c = 75$ µg/m³: $a_{t+h} = \mathbb{1}[\hat y_{t+h} > c]$; recall $= P(a = 1 \mid y > c)$, false-alarm rate $= P(a = 1 \mid y \le c)$.

---

## Results

2013-2014, about 17,300 measured hours per horizon:

| Horizon | Persistence RMSE | Climatology | Ridge | LightGBM | LightGBM skill |
|---|---:|---:|---:|---:|---:|
| 1 h | 23.5 | 102.6 | **23.3** | 23.7 | -1.3% |
| 6 h | 65.6 | 102.6 | 61.9 | **61.6** | 6.0% |
| 24 h | 104.6 | 102.9 | **92.7** | 93.1 | 11.0% |

| Horizon | Alert AUC (LightGBM) | Recall | Precision | False alarms |
|---|---:|---:|---:|---:|
| 1 h | 0.984 | 93.7% | 93.4% | 6.1% |
| 6 h | 0.894 | 81.1% | 80.4% | 18.2% |
| 24 h | 0.677 | 56.2% | 62.2% | 31.6% |

- **One hour ahead, persistence is the model.** PM2.5 changes slowly; ridge gains 0.5%, LightGBM loses 1%.
- **The gain grows with the horizon but stays small.** At 24 h the models gain 11% over persistence and are barely better than the seasonal average. Ridge and LightGBM are tied: there is little non-linear signal to find in the current state.
- **Alerts a day ahead are weak.** Without weather forecasts, an alert issued 24 h ahead catches 56% of exceedance hours with 32% false alarms.
- **The wind decides.** Under a sustained north-west or north-east wind (more than 20 m/s·h) the median falls to 15-22 µg/m³; under south-east wind it stays at 85-97 whatever the speed, because it carries pollution from the industrial plain. Episodes end when the cold northern air arrives, which is a weather-forecast question.

---

## Visual Evidence

<p align="center"><img src="images/aqpmb_horizon_errors.png" width="95%"/></p>
<p align="center"><img src="images/aqpmb_wind_cleaning.png" width="80%"/></p>
<p align="center"><img src="images/aqpmb_month_hour_profile.png" width="95%"/></p>

Winter nights are the most polluted (heating and a shallow boundary layer); summer afternoons the cleanest.

---

## Quickstart & Reproduction

```powershell
pip install -r requirements.txt
.\run.ps1                       # or: python main.py  (about 1 minute)
python -m pytest -q             # 11 tests
jupyter notebook notebooks/aqpmb_beijing_pm25_study.ipynb
```

The raw file is included in `data/raw/` (UCI, CC BY 4.0).

---

## Project Structure

```text
AQPMB/
├── main.py
├── data/raw/PRSA_data_2010.1.1-2014.12.31.csv
├── src/
│   ├── core/                          # frozen config, contracts
│   ├── ingestion/air_loader.py        # schema, gap audit, short-gap fill
│   ├── features/air_features.py       # issue-time features, horizon targets
│   ├── modeling/pm_models.py          # persistence, climatology, ridge, LightGBM, yearly refits
│   ├── evaluation/pm_evaluation.py    # RMSE, skill, alerts, wind and seasonal tables
│   └── visualization/aqpmb_static_figures.py
├── notebooks/aqpmb_beijing_pm25_study.ipynb
├── tests/
└── images/
```

---

## Scientific Conclusion

From the monitor's own history and the current weather, Beijing PM2.5 can be forecast a few hours ahead, but not much better than by assuming it stays the same: the best model gains 0% at 1 h, 6% at 6 h and 11% at 24 h, and a 24-hour alert misses almost half of the exceedances. The physics explain why: polluted air accumulates under calm or south-east winds and is swept away when a northern wind arrives, an event the current state does not announce. A useful day-ahead system needs weather forecasts, in particular wind direction, as inputs.

---

## Roadmap

- Add archived numerical weather forecasts (wind, boundary-layer height) as day-ahead inputs.
- Multi-station data (UCI Beijing Multi-Site, 12 stations) for spatial transport features.
- Probabilistic forecasts and cost-weighted alert thresholds.

---

## Author

**elm-as** · ElmasCore, "From Data to Systems" · part of the [DataScience hub](https://github.com/elm-as/DataScience)

Data: Liang, X. et al. (2015). *Assessing Beijing's PM2.5 pollution: severity, weather impact, APEC and winter heating*. Proc. R. Soc. A 471. UCI Machine Learning Repository, Beijing PM2.5 Data (id 381), CC BY 4.0.
