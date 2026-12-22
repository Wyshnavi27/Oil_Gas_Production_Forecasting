# Oil & Gas Production Forecasting and Anomaly Analysis

An end-to-end industrial data analytics project using historical production data from Equinor’s Volve oil field. The project combines data preparation, time-series forecasting, production decline analysis, anomaly detection, and an interactive Power BI dashboard to support production monitoring and operational decision-making.

The analysis covers six producer wells and examines historical oil production behaviour, forecasting performance, production decline patterns, and unusual operational changes.

## Project Highlights

- Processed **15,634 raw records** to obtain **9,143 production observations** across six producer wells.
- Developed and evaluated multiple forecasting approaches, including Naive Forecasting, Random Forest, XGBoost, LSTM, ARIMA, and Prophet.
- Conducted production decline analysis using exponential and hyperbolic decline models.
- Applied IQR, Z-score, and Isolation Forest methods to identify unusual production observations.
- Developed an interactive **Power BI dashboard** for production monitoring, forecasting evaluation, decline analysis, and anomaly investigation.

## Key Results

### Forecasting Performance

A naive forecast beat XGBoost and Random Forest on the shared test set (MAE 25.48 vs. 61.59 and 65.68).

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive Forecast | 25.48 | 86.51 | 0.9192 |
| XGBoost | 61.59 | 94.09 | 0.9044 |
| Random Forest | 65.68 | 98.00 | 0.8963 |

The Naive, XGBoost, and Random Forest models were evaluated on the same chronological test set of 1,826 observations. The naive baseline uses the previous recorded oil production value (`OIL_LAG_1`) to predict the next recorded value.

LSTM, ARIMA, and Prophet were evaluated separately because their test scopes and modelling approaches differed.

### Production Decline Analysis

- Analysed the F14 H producer well from January 2013 to June 2016.
- Compared exponential and hyperbolic decline models.
- Both models achieved strong historical fit, with R² values of 0.9658 and 0.9698, respectively.
- Monthly average positive oil production declined from 973.70 to 102.50 Sm³/day over the analysed period.

These results highlight the importance of monitoring long-term production decline and reviewing wells that show sustained reductions in output.

### Anomaly Detection

Applied three methods to identify unusual production observations:

| Detection Method | Flagged Observations |
|---|---:|
| IQR | 100 |
| Z-score | 31 |
| Isolation Forest | 460 |
| Unique observations flagged | 486 |

**Flagged 31 observations by all three anomaly methods as priorities for review.**

The Isolation Forest model used a contamination setting of 0.05. Therefore, its flagged observations should be treated as candidates for investigation rather than confirmed operational incidents.

### Production Change Analysis

Production changes were examined by comparing consecutive recorded observations for each well. A **30% change threshold** was used to identify significant production movements.

| Production Change Category | Observations |
|---|---:|
| Sudden increase | 407 |
| Sudden decrease | 340 |
| Production stopped | 121 |
| Production restarted | 121 |
| Multi-day production gaps | 71 |
| First observation per well | 6 |
| No significant change | 8,077 |

These findings can help prioritise well-level production reviews, identify potential interruptions, and investigate unusual increases or decreases in output.

## Industrial and Business Insights

The analysis demonstrates how production data analytics can support operational monitoring and decision-making in the oil and gas industry.

- **Production monitoring:** Forecasting results provide a baseline for comparing expected and recorded production behaviour.
- **Well performance review:** Decline analysis helps identify sustained reductions in production and supports well-level performance assessments.
- **Operational investigation:** Anomaly detection highlights unusual observations that may require further technical review.
- **Production continuity:** Stop, restart, and production-gap patterns can help identify periods requiring operational investigation.
- **Decision support:** The interactive dashboard brings forecasting, decline, and anomaly findings together to support data-driven production reviews.

The analysis identifies opportunities for further investigation; actual maintenance savings or cost reductions were not calculated because operational cost and maintenance data were not included.

## Power BI Dashboard

The project includes an interactive Power BI dashboard developed with a dark industrial theme.

**Power BI dashboard file:** [Oil & Gas Production Dashboard (.pbix)](power%20bi/Oil_Gas_Production_Dashboard.pbix)

### Dashboard Preview

![Production Overview](power%20bi/screenshots/production_overview.png)

### Additional Dashboard Views

![Forecasting Performance](power%20bi/screenshots/forecasting_performance.png)

![Production Decline Analysis](power%20bi/screenshots/production_decline_analysis.png)

![Anomaly Detection](power%20bi/screenshots/anomaly_detection.png)

## Dataset

The project uses historical production data from the **Equinor Volve Field**.

- Raw dataset: 15,634 records and 24 columns.
- Production observations after filtering and preparation: 9,143.
- Producer wells analysed: F12 H, F14 H, F11 H, F15 D, F1 C, and F5 AH.
- Production period: February 2008 to September 2016.
- Forecasting target: `TARGET_OIL_VOL`, representing the next recorded oil production value.

## Methodology

### 1. Data Inspection and Cleaning
- Inspected the raw production dataset using Python and Pandas.
- Filtered production records and assessed missing values.
- Performed data validation and prepared the cleaned production dataset.

### 2. Feature Engineering and Preprocessing
- Created oil, gas, and water lag features.
- Calculated rolling averages over three recorded observations.
- Included calendar features and operating-time information.
- Applied chronological train-test splitting to avoid random mixing of historical and future observations.

The forecasting dataset contains 19 input features.

| Dataset | Observations | Period |
|---|---:|---|
| Training | 7,293 | 2008-02-15 to 2015-09-15 |
| Testing | 1,826 | 2015-09-16 to 2016-09-16 |

### 3. Forecasting Models
- Naive Forecasting
- Random Forest
- XGBoost
- LSTM
- ARIMA
- Prophet

Models were assessed using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R².

### 4. Production Decline Analysis
- Analysed historical production trends for the F14 H well.
- Compared exponential and hyperbolic decline models.
- Evaluated model fit using MAE, RMSE, and R².

### 5. Anomaly and Production Change Analysis
- Applied IQR, Z-score, and Isolation Forest detection methods.
- Compared flagged observations across detection methods.
- Classified production movements using a 30% change threshold.

## Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy, SciPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Deep Learning:** TensorFlow / Keras
- **Time-Series Analysis:** Statsmodels, Prophet
- **Visualisation:** Matplotlib, Seaborn
- **Business Intelligence:** Microsoft Power BI
- **Development Environment:** PyCharm, Jupyter Notebook
- **Version Control:** Git and GitHub

## Project Reports

Detailed analytical reports are available in the `reports` folder:

- [Exploratory Data Analysis Report](reports/EDA_Report.md)
- [Anomaly Detection Report](reports/Anomaly_Detection_Report.md)
- [Production Decline Analysis Report](reports/Production_Decline_Analysis_Report.md)

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/Wyshnavi27/Oil_Gas_Production_Forecasting.git
cd Oil_Gas_Production_Forecasting
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Analysis

Run the scripts in the following order:

1. `main.py` – Initial dataset inspection.
2. `data_cleaning.py` – Data cleaning and preparation.
3. `model_preprocessing.py` – Feature engineering and train-test preparation.
4. `naive_forecasting.py` – Naive baseline forecasting.
5. `random_forest_model.py` – Random Forest forecasting.
6. `xgboost_model.py` – XGBoost forecasting.
7. `lstm_model.py` – LSTM forecasting.
8. `arima_model.py` – ARIMA forecasting.
9. `prophet_model.py` – Prophet forecasting.
10. `model_comparison.py` – Forecasting model evaluation and comparison.
11. `production_decline_analysis.py` – Production decline analysis.
12. `Anomaly_detection.py` – Anomaly and production change analysis.

The Power BI dashboard can be opened separately using the `.pbix` file in the `power bi` folder.

## Project Status

<badge color="success">Completed</badge>

The forecasting, production decline analysis, anomaly detection, and interactive Power BI dashboard have been developed as part of this project.
