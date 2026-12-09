# Oil and Gas Production Forecasting

Analysis of daily production from the Equinor Volve field. The project cleans operational producer wells, forecasts the next recorded oil volume, measures historical decline on well F-14 H, and screens unusual production behaviour across all six producers.

## What has been done

### 1. Data inspection and exploratory analysis

`main.py` inspects the raw Excel file: shape, missing values, well type, flow kind, zero oil, and missing downhole pressure and temperature.

`reports/EDA_Report.md` records the findings. The raw file has 15,634 daily records and 24 columns. Oil production on operational producers is right-skewed (mean about 1,097, median about 559). Oil and gas move together. Large blocks of missing pressure and volume are tied to well type and flow kind, not to random gaps. Four water volumes are negative. Eighteen records are classified as water injection with a production flow and are kept out of the modeling set.

### 2. Cleaning, features, and the forecast split

`data_cleaning.py` keeps only `WELL_TYPE == "OP"` and `FLOW_KIND == "production"` (9,143 rows). It drops `BORE_WI_VOL`, which is empty on producers, and sets negative water volumes to missing. The cleaned table is `data/processed/volve_cleaned_production.csv`.

Features are built inside each well:

- Calendar: year, month, day of year, and days since that well’s first date
- Oil, gas, and water lags of 1, 2, and 3 records, plus a 3-record rolling mean of past volumes
- On-stream hours and operating-time percentage

The target, `TARGET_OIL_VOL`, is the next recorded oil volume for the same well. Same-day oil, gas, water, percent changes, and per-hour rates are calculated and then left out of the model inputs. Rows missing oil-lag history or a target are dropped.

The remaining rows are split 80/20 by date. A calendar date stays entirely in train or test.

| Split | Rows | Period |
|---|---:|---|
| Train | 7,293 | 15 Feb 2008 – 15 Sep 2015 |
| Test | 1,826 | 16 Sep 2015 – 16 Sep 2016 |

`model_preprocessing.py` median-imputes numeric features, one-hot encodes `WELL_BORE_CODE`, and writes the processed train and test files.

### 3. Oil production forecasting

Six approaches were trained and scored with MAE, RMSE, and R².

| Model | Script | Setup | MAE | RMSE | R² |
|---|---|---|---:|---:|---:|
| Naive forecast (`OIL_LAG_1`) | `naive_forecasting.py` | Shared 1,826-row test set | 25.48 | 86.51 | 0.919 |
| Tuned XGBoost | `xgboost_model.py` | Shared test set | 61.59 | 94.09 | 0.904 |
| Tuned Random Forest | `random_forest_model.py` | Shared test set | 65.68 | 98.00 | 0.896 |
| LSTM | `lstm_model.py` | 7-step sequences, 1,820 test sequences | 183.35 | 209.02 | 0.529 |
| ARIMA(1,1,1) | `arima_model.py` | Well NO 15/9-F-12 H only | 372.63 | 439.29 | −2.40 |
| Prophet | `prophet_model.py` | Well NO 15/9-F-12 H only | 557.40 | 609.71 | −25.67 |

Naive, Random Forest, and XGBoost use the same test set, so those three scores can be ranked together. Prophet and ARIMA are single-well experiments on a different evaluation window. LSTM is close to the shared test set: well F-5 AH has no training history, so its first test points cannot form a full 7-step sequence.

Tuned XGBoost is the best machine-learning model. The lag baseline still has the lowest error, because successive oil volumes change slowly. The naive forecast uses the previous recorded volume (`OIL_LAG_1`) to predict the next volume. It does not use the current row’s oil volume.

Write-ups: `model_comparison_summary.md`, `xgboost_summary.md`, `random_forest_summary.md`, `lstm_model_summary.md`. `model_comparison.py` charts MAE, RMSE, and R² for the naive, Random Forest, and XGBoost models.

### 4. Production decline analysis

`production_decline_analysis.py` studies historical decline on the cleaned producer set (6 wells, 12 Feb 2008 – 17 Sep 2016). It does not estimate reserves.

Annual averages differ by well. F-1 C, F-12 H, and F-15 D decline over their observed years. F-11 H rises from 2013 to 2015, then falls in 2016. F-5 AH has only 2016 data. F-14 H peaks in 2009 (annual average 3,209.53) and then falls every year, to 88.23 in the partial year 2016.

F-14 H was modeled in detail over January 2013 – June 2016 (99.06% date coverage). Monthly positive-production averages fall from 973.70 to 102.50, about 89.5%. Zero-production days are excluded from the fitted averages. Missing dates are not treated as zero.

| Model | qi | Decline | MAE | RMSE | R² | Log-scale R² |
|---|---:|---|---:|---:|---:|---:|
| Exponential | 1,037.43 | 0.001796 per day (48.11% effective annual) | 28.57 | 47.58 | 0.966 | 0.983 |
| Hyperbolic | 992.09 | Di 0.001688, b = 0.01 (lower bound) | 28.84 | 44.71 | 0.970 | 0.976 |

The exponential curve is the preferred preliminary fit: lower MAE and higher log-scale R², and a reasonable match to the later part of the period. The hyperbolic curve is better on RMSE and original-scale R², and its exponent sits on the lower fitting bound, so it is close to the exponential case. Both fits are in-sample historical curves, not validated forecasts.

Report: `reports/Production_Decline_Analysis_Report.md`. Figures and tables: `results/production_decline/`.

### 5. Anomaly detection and production-change screening

`Anomaly_detection.py` screens the same 9,143 producer records. A flagged row is a candidate for review, not a confirmed operational failure.

Three detectors were compared:

| Method | Rule | Records flagged |
|---|---|---:|
| IQR | Outside Q1 − 1.5×IQR to Q3 + 1.5×IQR | 100 |
| Z-score | Absolute z-score greater than 3 | 31 |
| Isolation Forest | Contamination 0.05, oil/gas/water features | 460 |
| Any method | Union | 486 |
| All three methods | Intersection | 31 |

Every Z-score flag is also an IQR flag. The 31 records flagged by all three methods are the priority review set. Isolation Forest flags many more rows because of the 0.05 contamination setting; that count is a screening output, not a count of incidents. Four rows with missing water volume were not scored by Isolation Forest.

Consecutive records within each well were also classified with a 30% change threshold:

| Category | Records |
|---|---:|
| No significant change | 8,077 |
| Sudden increase | 407 |
| Sudden decrease | 340 |
| Production stopped | 121 |
| Production restarted | 121 |
| Change across a time gap longer than one day | 71 |
| First record of a well (not evaluated) | 6 |

Stops and restarts are nearly balanced on every well. Seventy-one changes sit across gaps of 2 to 12 days and are kept separate from one-day jumps.

Report: `reports/Anomaly_Detection_Report.md`. Figures and tables: `results/anomaly_detection/`.

## Dataset

Source file: `data/raw/Volve production data.xlsx`

| Item | Value |
|---|---|
| Records | 15,634 |
| Columns | 24 |
| Grain | One row per well per day |
| Forecasting and analysis population | `WELL_TYPE == "OP"` and `FLOW_KIND == "production"` (9,143 rows) |
| Wells | NO 15/9-F-1 C, F-11 H, F-12 H, F-14 H, F-15 D, F-5 AH |

Water-injection wells and the 18 `WI` + `production` records stay out of this population.

## How to run

Run the scripts from the project root, in this order:

1. `main.py` — inspect the raw Excel file.
2. `data_cleaning.py` — clean, engineer features, and write the chronological train/test split.
3. `model_preprocessing.py` — impute and one-hot encode.
4. Any forecasting script: `naive_forecasting.py`, `random_forest_model.py`, `xgboost_model.py`, `prophet_model.py`, `arima_model.py`, `lstm_model.py`.
5. `model_comparison.py` — comparison charts for the three models on the shared test set.
6. `production_decline_analysis.py` — annual trends and the F-14 H decline curves. Needs the cleaned CSV from step 2.
7. `Anomaly_detection.py` — IQR, Z-score, Isolation Forest, and production-change categories. Needs the cleaned CSV from step 2.

## Outputs

| Path | Contents |
|---|---|
| `data/processed/volve_cleaned_production.csv` | Cleaned OP production records |
| `data/processed/ml_datasets/train_dataset.csv` | Features, target, and date before encoding |
| `data/processed/ml_datasets/test_dataset.csv` | Held-out period before encoding |
| `data/processed/ml_datasets/train_dataset_processed.csv` | Imputed and one-hot encoded train set |
| `data/processed/ml_datasets/test_dataset_processed.csv` | Imputed and one-hot encoded test set |
| `results/production_decline/` | Decline figures and CSV summaries |
| `results/anomaly_detection/` | Anomaly figures and CSV summaries |
| `reports/EDA_Report.md` | Exploratory analysis |
| `reports/Production_Decline_Analysis_Report.md` | Decline analysis |
| `reports/Anomaly_Detection_Report.md` | Anomaly and production-change analysis |

## Requirements

- Python 3
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- scipy (decline-curve fitting)
- openpyxl (to read the Excel source)
- xgboost
- statsmodels
- prophet
- tensorflow

Prophet, statsmodels, and TensorFlow are only needed for `prophet_model.py`, `arima_model.py`, and `lstm_model.py`.

## Project layout

```
main.py                         raw-data inspection
data_cleaning.py                cleaning, features, train/test split
model_preprocessing.py          imputation and one-hot encoding
naive_forecasting.py
random_forest_model.py
xgboost_model.py
prophet_model.py                well NO 15/9-F-12 H only
arima_model.py                  well NO 15/9-F-12 H only
lstm_model.py
model_comparison.py
production_decline_analysis.py  annual trends and F-14 H decline curves
Anomaly_detection.py            IQR, Z-score, Isolation Forest, change categories
reports/                        EDA, decline, and anomaly write-ups
data/raw/                       source Excel file
data/processed/                 cleaned data and ML datasets
results/production_decline/     decline figures and tables
results/anomaly_detection/      anomaly figures and tables
```

## Still to do

Decline analysis and anomaly screening are complete. Two pieces from the original plan are still open.

### Interactive production monitoring dashboard

One interface for the results that now live in separate reports, scripts, and figure folders:

- Select a well and view its history
- Plot historical oil, and plot actual against predicted production
- Show MAE, RMSE, and R² for the forecasting models
- Show annual averages and the F-14 H decline curves
- Highlight anomaly flags and production-change categories
- Summarise maximum production, average production, and zero-production counts

### Repository and evaluation cleanup

- Keep direct model rankings on a shared dataset, target, and time period. Prophet, ARIMA, and LSTM still use different evaluation setups from the 1,826-row test set.
- Add a pinned dependency file.
- Pull repeated preprocessing and metric code into shared functions.
- Save the actual-versus-predicted and residual figures next to the decline and anomaly figures.
