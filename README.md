# Oil and Gas Production Forecasting

Forecast next-record oil production from the Equinor Volve field daily production data. The project cleans operational producer wells, builds lag and calendar features, and compares a lag baseline with Random Forest, XGBoost, Prophet, ARIMA, and LSTM.

## Dataset

Source file: `data/raw/Volve production data.xlsx`

| Item | Value |
|---|---|
| Records | 15,634 |
| Columns | 24 |
| Grain | One row per well per day |
| Modeling population | `WELL_TYPE == "OP"` and `FLOW_KIND == "production"` (9,143 rows) |

Water-injection wells and the 18 `WI` + `production` records are kept out of the forecasting set.

**Target:** `TARGET_OIL_VOL`, the next recorded `BORE_OIL_VOL` for the same well.

## Pipeline

Run the scripts from the project root, in this order:

1. `main.py` — inspect the raw Excel file (shape, missing values, well type, zero oil, pressure gaps).
2. `data_cleaning.py` — filter to operational producers, drop `BORE_WI_VOL`, set negative water volumes to missing, engineer features, and write the chronological train/test split.
3. `model_preprocessing.py` — median-impute numeric features, one-hot encode `WELL_BORE_CODE`, and save the processed datasets.
4. Train and evaluate a model:
   - `naive_forecasting.py`
   - `random_forest_model.py`
   - `xgboost_model.py`
   - `prophet_model.py`
   - `arima_model.py`
   - `lstm_model.py`
5. `model_comparison.py` — bar charts of MAE, RMSE, and R² for the naive, Random Forest, and XGBoost models.

Exploratory findings are written up in `reports/EDA_Report.md`.

## Features

Models use 19 inputs:

- Calendar: `YEAR`, `MONTH`, `DAY_OF_YEAR`, `DAYS_SINCE_START`
- Oil history: `OIL_LAG_1`, `OIL_LAG_2`, `OIL_LAG_3`, `OIL_ROLLING_MEAN_3`
- Gas history: `GAS_LAG_1`, `GAS_LAG_2`, `GAS_LAG_3`, `GAS_ROLLING_MEAN_3`
- Water history: `WATER_LAG_1`, `WATER_LAG_2`, `WATER_LAG_3`, `WATER_ROLLING_MEAN_3`
- Operations: `ON_STREAM_HRS`, `OPERATING_TIME_PCT`
- Well id: `WELL_BORE_CODE` (one-hot encoded)

Lags and rolling means are computed inside each well. Rolling means use only past volumes. Same-day oil, gas, water, percent changes, and per-hour rates are built during feature engineering and excluded from the model inputs.

Rows missing oil lag history or the target are dropped. The remaining rows are split **80/20 by date**, and a calendar date stays entirely in train or test.

| Split | Rows | Period |
|---|---:|---|
| Train | 7,293 | 15 Feb 2008 – 15 Sep 2015 |
| Test | 1,826 | 16 Sep 2015 – 16 Sep 2016 |

## Results

Naive, Random Forest, and XGBoost share the 1,826-row test set. Prophet and ARIMA are single-well runs on `NO 15/9-F-12 H`. LSTM uses 1,820 test sequences.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive forecast (`OIL_LAG_1`) | 25.48 | 86.51 | 0.919 |
| Tuned XGBoost | 61.59 | 94.09 | 0.904 |
| Tuned Random Forest | 65.68 | 98.00 | 0.896 |
| LSTM (7-step sequences) | 183.35 | 209.02 | 0.529 |
| ARIMA(1,1,1) | 372.63 | 439.29 | −2.40 |
| Prophet | 557.40 | 609.71 | −25.67 |

Tuned XGBoost is the best machine-learning model. The lag baseline still has the lowest error: successive oil volumes change slowly, so the previous oil volume is already a strong forecast.

The naive forecast predicts the next oil volume from `OIL_LAG_1` (the previous recorded volume). It does not use the current row’s `BORE_OIL_VOL`.

## Outputs

| Path | Contents |
|---|---|
| `data/processed/volve_cleaned_production.csv` | Cleaned OP production records |
| `data/processed/ml_datasets/train_dataset.csv` | Features, target, and date before encoding |
| `data/processed/ml_datasets/test_dataset.csv` | Held-out period before encoding |
| `data/processed/ml_datasets/train_dataset_processed.csv` | Imputed and one-hot encoded train set |
| `data/processed/ml_datasets/test_dataset_processed.csv` | Imputed and one-hot encoded test set |

Model write-ups: `model_comparison_summary.md`, `xgboost_summary.md`, `random_forest_summary.md`, `lstm_model_summary.md`.

## Requirements

- Python 3
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- openpyxl (to read the Excel source)
- xgboost
- statsmodels
- prophet
- tensorflow

Prophet, statsmodels, and TensorFlow are only needed for `prophet_model.py`, `arima_model.py`, and `lstm_model.py`.

## Project layout

```
main.py                      raw-data inspection
data_cleaning.py             cleaning, features, train/test split
model_preprocessing.py       imputation and one-hot encoding
naive_forecasting.py
random_forest_model.py
xgboost_model.py
prophet_model.py             well NO 15/9-F-12 H only
arima_model.py               well NO 15/9-F-12 H only
lstm_model.py
model_comparison.py
reports/EDA_Report.md
data/raw/                    source Excel file
data/processed/              cleaned data and ML datasets
```

## Future work

Cleaning, exploratory analysis, feature engineering, and model evaluation are in place. The next stages extend that foundation into decline analysis, anomaly detection, a monitoring dashboard, and a cleaner, reproducible repository.

### 1. Production decline analysis

Measure how oil production changes over time on each well. Well-level statistics and annual trends have already been reviewed, and F-14 H is the first well selected for a closer look: its annual averages fall sharply after the peak. The decline rate and the shape of that decline still need to be measured.

- **Decline rates.** Calculate decline over selected periods. Test decline-curve methods, including exponential decline, where the production history supports the assumptions.
- **Well comparison.** Repeat the analysis for all six wells and compare histories, decline patterns, and operating behaviour.
- **Trend plots.** Show historical oil production, annual averages, and fitted decline curves for each well.
- **Interruptions vs decline.** Separate zero production, short fluctuations, and gaps in the record from a longer-term decline.
- **Interpretation.** Flag wells with large reductions and read those reductions against each well’s history.

**Outcome:** well-level decline rates, comparisons, and plots for the Volve producers.

### 2. Production anomaly detection

Flag oil-production changes that sit outside normal fluctuation and need a closer look.

- **Expected production.** Use the forecasting models to set an expected level for each well.
- **Actual vs predicted.** Compare observed oil with the prediction and mark large residuals.
- **Sudden drops.** Detect production that falls sharply over a short period.
- **Detection methods.** Residual analysis, rolling statistical thresholds, and the interquartile range (IQR).
- **Event types.** Group events by size, duration, and whether the move is a drop or an unusual increase.
- **Charts.** Mark detected events on the production time series.

**Outcome:** an anomaly check that compares actual production with expected behaviour and highlights unusual changes.

### 3. Interactive production monitoring dashboard

One interface for forecasts, trends, decline, and anomalies, so results do not have to be read from separate files and plots.

- **Well selection.** Pick a well and view its history.
- **Production trends.** Historical oil over a chosen period.
- **Forecast view.** Actual and predicted production on the same chart.
- **Model comparison.** MAE, RMSE, and R² for the models already evaluated.
- **Decline view.** Annual averages, decline trends, and calculated decline rates.
- **Anomaly view.** Unusual observations and the size of each deviation.
- **Summary stats.** Maximum production, average production, and zero-production counts.

**Outcome:** one place to inspect production, forecasts, decline, and anomalies.

### 4. Final evaluation, documentation, and repository

Tighten how the finished project is evaluated, explained, and shared.

- **Evaluation review.** Check that model comparisons use the same dataset, target, and time period whenever the scores are meant to be ranked against each other. Prophet, ARIMA, and LSTM currently use different evaluation setups from the shared test set.
- **Interpretation.** Explain why some models beat others, and why the statistical and deep-learning runs were weaker.
- **Figures.** Actual-versus-predicted plots, residual analysis, model comparison charts, and decline graphs.
- **Code structure.** Cut repeated code, tighten names, and pull shared preprocessing and evaluation into reusable functions.
- **Technical docs.** Workflow, dataset preparation, feature engineering, model settings, metrics, and findings.
- **Repository.** Finish this README, list dependencies, organise files, and add selected results and figures so the project can be rerun and read on its own.

**Outcome:** a documented, reproducible project that shows the full path from raw Volve records to a forecast.
