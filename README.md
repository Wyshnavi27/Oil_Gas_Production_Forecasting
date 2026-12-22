# Oil & Gas Production Forecasting and Operational Analytics

An industrial data science project focused on oil production forecasting, well performance analysis, production decline modelling, anomaly detection, and interactive Power BI reporting using the Equinor Volve field dataset.

This project combines Python, machine learning, statistical analysis, time-series forecasting, and business intelligence to transform historical production data into actionable operational insights. The objective is to support production monitoring, identify unusual well behaviour, improve production planning, and explore opportunities for operational efficiency and cost optimisation.

---

## 1. Project Overview

Oil and gas production operations require continuous monitoring to understand well performance, anticipate production changes, identify operational irregularities, and support efficient resource utilisation.

This project analyses historical production data from the Equinor Volve field across six operational producer wells.

The project covers:

- Data cleaning, validation, and feature engineering.
- Exploratory data analysis of well production behaviour.
- Oil production forecasting using six modelling approaches.
- Machine learning model evaluation and comparison.
- Historical production decline analysis.
- Statistical and machine learning-based anomaly detection.
- Production-change classification and operational screening.
- Interactive Power BI dashboard development.
- Industrial business insights and production optimisation recommendations.

**Business objective:** Demonstrate how data analytics can support well performance monitoring, production planning, early identification of unusual production behaviour, and potential production cost-control initiatives.

## 2. Interactive Power BI Dashboard

An interactive Power BI dashboard was developed to consolidate production forecasting, historical trends, decline analysis, and anomaly detection into a unified analytical interface.

The dashboard consists of four analytical pages:

### Production Overview
- Historical oil production trends.
- Well-level production comparisons.
- Key production performance indicators.
- Interactive production analysis.

### Forecasting Performance
- Actual versus predicted production.
- Forecasting model selection.
- MAE, RMSE, and R² performance indicators.
- Model performance comparison.

### Production Decline Analysis
- Historical production decline trends.
- Exponential and hyperbolic decline-curve analysis.
- Detailed performance assessment of well F-14 H.
- Historical decline insights.

### Anomaly Detection
- Comparison of IQR, Z-score, and Isolation Forest.
- Anomaly observations by well.
- Interactive well and detection-method filtering.
- Production-change classification.
- Identification of unusual production behaviour for further investigation.

**Dashboard file:** `power bi/Oil_Gas_Production_Dashboard.pbix`

## 3. Technologies and Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy, OpenPyXL |
| Data Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow, Keras |
| Time-Series Analysis | ARIMA, Prophet, LSTM |
| Statistical Analysis | SciPy, Statsmodels |
| Business Intelligence | Microsoft Power BI |
| Development Environment | PyCharm, Jupyter Notebook |
| Version Control | Git, GitHub |

## 4. Dataset Overview

**Dataset:** Equinor Volve Field Production Data

The original dataset contains daily operational measurements from the Volve oil field.

| Attribute | Description |
|---|---|
| Raw records | 15,634 |
| Original columns | 24 |
| Data frequency | Daily |
| Production observations | 9,143 |
| Operational producer wells | 6 |
| Data period | 12 February 2008 – 17 September 2016 |
| Source format | Excel |

### Analytical Population

The forecasting and operational analysis focus on records satisfying:

- `WELL_TYPE == "OP"`
- `FLOW_KIND == "production"`

The six producer wells are:

- NO 15/9-F-1 C
- NO 15/9-F-11 H
- NO 15/9-F-12 H
- NO 15/9-F-14 H
- NO 15/9-F-15 D
- NO 15/9-F-5 AH

Water-injection records are excluded from the production modelling population.

## 5. Data Cleaning and Feature Engineering

Data preparation was performed using Python, Pandas, and OpenPyXL.

Key activities included:

- Filtering operational producer wells and production-flow records.
- Assessing missing values and identifying structurally empty columns.
- Removing the empty `BORE_WI_VOL` column.
- Handling negative water-volume observations.
- Inspecting zero-production observations and calendar gaps.
- Preparing well-level chronological datasets.

The cleaned dataset contains **9,143 production observations across six producer wells**.

### Feature Engineering

Historical production measurements were transformed into forecasting features:

- Calendar features: year, month, day of year, and days since the first well observation.
- Oil, gas, and water production lags (1, 2, and 3 records).
- Three-record rolling averages of historical production.
- On-stream hours and operating-time percentage.
- Well-level categorical information.

The forecasting target, `TARGET_OIL_VOL`, represents the next recorded oil production volume for the same well.

### Training and Testing

An 80:20 chronological split was applied to prevent future observations from entering the training dataset.

| Dataset | Records | Period |
|---|---:|---|
| Training | 7,293 | 15 Feb 2008 – 15 Sep 2015 |
| Testing | 1,826 | 16 Sep 2015 – 16 Sep 2016 |

Numeric features were median-imputed and well identifiers were one-hot encoded during preprocessing.

## 6. Oil Production Forecasting and Model Evaluation

Six forecasting approaches were implemented to evaluate their ability to predict the next recorded oil production volume.

### Models Implemented

1. Naive Forecasting
2. Random Forest
3. XGBoost
4. Long Short-Term Memory (LSTM)
5. ARIMA
6. Prophet

### Model Performance Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive Forecast | 25.48 | 86.51 | 0.919 |
| XGBoost | 61.59 | 94.09 | 0.904 |
| Random Forest | 65.68 | 98.00 | 0.896 |
| LSTM | 183.35 | 209.02 | 0.529 |
| ARIMA | 372.63 | 439.29 | -2.400 |
| Prophet | 557.40 | 609.71 | -25.668 |

*Evaluation considerations:*

- Naive Forecast, Random Forest, and XGBoost use the same 1,826-observation test set and can be directly compared.
- LSTM uses seven-step sequences with 1,820 test sequences.
- ARIMA and Prophet were evaluated separately on well NO 15/9-F-12 H using different evaluation setups.

### Key Modelling Findings

- The Naive Forecast achieved the lowest prediction error among the models evaluated on the shared test set.
- XGBoost achieved the strongest performance among the machine learning models.
- Random Forest also demonstrated strong predictive performance.
- LSTM did not outperform the simpler forecasting approaches.
- ARIMA and Prophet produced substantially higher errors in their respective single-well experiments.

The results demonstrate that increased model complexity does not necessarily produce better forecasting accuracy.

The strong naive baseline also suggests that recent production history provides substantial predictive information for short-term forecasting.

## 7. Production Decline Analysis

Historical production decline analysis was conducted to investigate long-term well performance and understand changes in production behaviour.

The analysis covered all six operational producer wells, with detailed decline-curve modelling of well F-14 H.

### F-14 H Decline Analysis

The detailed modelling period covered January 2013 to June 2016, with approximately 99.06% date coverage.

Monthly positive-production averages decreased from 973.70 to 102.50, representing an approximate 89.5% reduction.

Two decline-curve models were evaluated:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Exponential | 28.57 | 47.58 | 0.966 |
| Hyperbolic | 28.84 | 44.71 | 0.970 |

### Key Findings

- Both decline models provided a strong fit to the historical production pattern.
- The exponential model achieved a lower MAE.
- The hyperbolic model achieved a lower RMSE and higher original-scale R².
- The fitted hyperbolic exponent reached its lower fitting boundary, making it close to the exponential case.
- Both models represent in-sample historical fits rather than validated future production forecasts.

### Industrial Relevance

Production decline analysis can support:

- Monitoring long-term well performance.
- Identifying wells requiring further engineering assessment.
- Evaluating changes in production potential.
- Supporting production planning and resource allocation.
- Identifying candidates for further investigation of operating conditions and production optimisation opportunities.

Decline curves describe historical production behaviour and do not independently establish the cause of production decline or estimate reserves.

## 8. Anomaly Detection and Production-Change Analysis

Anomaly detection was performed to identify unusual production observations that may require further operational investigation.

Three approaches were implemented:

1. Interquartile Range (IQR)
2. Z-score
3. Isolation Forest

### Anomaly Detection Results

| Detection Method | Flagged Observations |
|---|---:|
| IQR | 100 |
| Z-score | 31 |
| Isolation Forest | 460 |
| Unique observations flagged | 486 |
| Observations flagged by all three | 31 |

### Key Findings

- Isolation Forest identified the largest number of unusual observations.
- Z-score identified the smallest number.
- All 31 Z-score flags were also identified by IQR.
- The 31 observations flagged by all three methods form a priority group for further investigation.
- Differences between detection methods demonstrate the importance of combining complementary anomaly detection approaches.

Isolation Forest used a contamination setting of 0.05 and oil, gas, and water production features. Four observations with missing water measurements were not scored by this method.

Anomaly flags indicate unusual data behaviour and should not automatically be interpreted as equipment failures or confirmed operational incidents.

### Production-Change Classification

Consecutive observations within each well were classified using a 30% production-change threshold.

| Production Change Category | Records |
|---|---:|
| No significant change | 8,077 |
| Sudden increase | 407 |
| Sudden decrease | 340 |
| Production stopped | 121 |
| Production restarted | 121 |
| Changes across multi-day gaps | 71 |
| First observation of a well | 6 |

### Industrial Relevance

Production-change analysis can help identify:

- Sudden reductions in production requiring investigation.
- Unexpected increases that may indicate changes in operating conditions.
- Production stoppages and subsequent restarts.
- Irregular production behaviour across individual wells.
- Observations that deserve further technical review.

These findings can support operational monitoring and help prioritise investigations rather than treating every flagged observation as an operational failure.

## 9. Key Industrial Business Insights and Production Optimisation Opportunities

The analytical results provide insights that can support production monitoring, operational decision-making, and potential cost-control initiatives.

### 9.1 Production Performance and Forecasting

**Finding:** Recent production history provided a strong baseline for predicting the next recorded oil volume, while XGBoost performed best among the evaluated machine learning models.

**Business implications:**

- Use historical production patterns to support short-term production planning.
- Compare actual production against expected production.
- Investigate significant deviations between observed and predicted output.
- Avoid adopting more complex models without demonstrating measurable forecasting improvements.

### 9.2 Early Identification of Production Irregularities

**Finding:** The three anomaly detection approaches identified different sets of unusual observations, with 31 records flagged by all three methods.

**Business implications:**

- Prioritise observations identified by multiple detection methods.
- Investigate sudden production reductions and unexpected changes.
- Introduce routine anomaly monitoring to support earlier operational review.
- Improve investigation efficiency by prioritising stronger anomaly signals.

### 9.3 Well Performance and Production Decline

**Finding:** Well F-14 H experienced a substantial reduction in monthly average positive production during the detailed analysis period.

**Business implications:**

- Monitor wells showing sustained production decline.
- Prioritise technical reviews of wells with significant historical performance deterioration.
- Evaluate whether operating-condition changes, maintenance requirements, or other engineering factors contribute to the observed decline.
- Use historical decline behaviour to support production planning.

### 9.4 Production Cost-Control Opportunities

Although actual operating expenditure was not available in the dataset, the findings suggest several opportunities for further investigation.

| Opportunity | Analytical Support | Potential Business Benefit |
|---|---|---|
| Production deviation monitoring | Forecasting and anomaly detection | Earlier identification of unusual production behaviour |
| Maintenance prioritisation | Anomaly and production-change analysis | Better targeting of technical inspections |
| Well performance optimisation | Production decline analysis | Identification of wells requiring engineering review |
| Operational resource planning | Historical production trends and forecasts | Better alignment of resources with production expectations |
| Downtime investigation | Production stoppage and restart patterns | Identification of potential avoidable downtime |
| Monitoring efficiency | Interactive Power BI reporting | Faster access to production performance information |

### 9.5 Recommended Production Enhancement Strategies

Based on the analysis, the following opportunities could be explored in an industrial production environment:

1. **Establish production monitoring thresholds:** Use historical production behaviour and forecasting outputs to identify significant deviations that require investigation.

2. **Prioritise maintenance investigations:** Combine anomaly detection results with maintenance records and equipment-condition data to identify potentially high-priority inspection candidates.

3. **Review declining well performance:** Investigate sustained production reductions to determine whether operational adjustments, maintenance interventions, or other engineering measures could improve performance.

4. **Improve production planning:** Use short-term forecasting and historical production trends to support production expectations and operational resource allocation.

5. **Develop cost-aware production analytics:** Integrate operating expenditure, energy consumption, maintenance costs, and downtime data with production measurements to evaluate production efficiency and identify potential cost-saving opportunities.

**Business impact:** These strategies provide a foundation for data-driven production monitoring and operational optimisation. Actual production improvements and cost savings would require engineering validation and additional operational and financial data.

## 10. Key Project Outcomes

- Processed 15,634 raw operational records into 9,143 production observations.
- Developed six oil production forecasting approaches.
- Evaluated forecasting performance using MAE, RMSE, and R².
- Identified XGBoost as the strongest evaluated machine learning model.
- Conducted exponential and hyperbolic production decline analysis.
- Implemented three complementary anomaly detection methods.
- Classified production changes across six producer wells.
- Developed an interactive Power BI dashboard for production monitoring and analytical reporting.
- Translated analytical findings into industrial performance and cost-control recommendations.

## 11. Project Structure

```text
Oil_Gas_Production_Forecasting/
│
├── data/
│   ├── raw/
│   │   └── Volve production data.xlsx
│   └── processed/
│       ├── ml_datasets/
│       │   ├── train_dataset.csv
│       │   ├── test_dataset.csv
│       │   ├── train_dataset_processed.csv
│       │   └── test_dataset_processed.csv
│       └── volve_cleaned_production.csv
│
├── note books/
│   └── Oil_Gas_Production_Analysis_(3) (3).ipynb
│
├── power bi/
│   ├── Oil_Gas_Dark_Industrial_Theme.json
│   └── Oil_Gas_Production_Dashboard.pbix
│
├── reports/
│   ├── Anomaly_Detection_Report.md
│   ├── EDA_Report.md
│   └── Production_Decline_Analysis_Report.md
│
├── results/
│   ├── anomaly_detection/
│   │   ├── figures/
│   │   └── tables/
│   ├── forecasting/
│   │   ├── figures/
│   │   └── tables/
│   └── production_decline/
│       ├── figures/
│       └── tables/
│
├── Anomaly_detection.py
├── arima_model.py
├── data_cleaning.py
├── lstm_model.py
├── main.py
├── model_comparison.py
├── model_preprocessing.py
├── naive_forecasting.py
├── production_decline_analysis.py
├── prophet_model.py
├── random_forest_model.py
├── xgboost_model.py
│
├── lstm_model_summary.md
├── model_comparison_summary.md
├── random_forest_summary.md
├── xgboost_summary.md
│
├── README.md
└── requirements.txt
```

## 12. Installation and Execution

### Prerequisites

- Python 3
- Git
- PyCharm or Jupyter Notebook
- Microsoft Power BI Desktop (for opening the dashboard)

### Clone the Repository

```bash
git clone https://github.com/Wyshnavi27/Oil_Gas_Production_Forecasting.git

cd Oil_Gas_Production_Forecasting
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Execution Workflow

Run the Python scripts from the project root in the following order:

1. `main.py` – Inspect the raw production dataset.
2. `data_cleaning.py` – Clean the data, engineer features, and create chronological training and testing datasets.
3. `model_preprocessing.py` – Perform missing-value imputation and categorical encoding.
4. Run the forecasting models:
   - `naive_forecasting.py`
   - `random_forest_model.py`
   - `xgboost_model.py`
   - `lstm_model.py`
   - `arima_model.py`
   - `prophet_model.py`
5. `model_comparison.py` – Compare forecasting performance on the shared test set.
6. `production_decline_analysis.py` – Perform historical production decline analysis.
7. `Anomaly_detection.py` – Perform anomaly detection and production-change classification.

The production decline and anomaly detection scripts use the cleaned production dataset.

### Power BI Dashboard

Open the following file in Microsoft Power BI Desktop:

```text
power bi/Oil_Gas_Production_Dashboard.pbix
```

The dashboard provides interactive exploration of production performance, forecasting results, decline analysis, and anomaly detection.

## 13. Requirements

The project uses the following Python libraries:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- scipy
- openpyxl
- xgboost
- statsmodels
- prophet
- tensorflow

See `requirements.txt` for the project dependencies.

## 14. Limitations and Future Improvements

Potential extensions include:

- Integrating real-time production data for continuous monitoring.
- Incorporating maintenance and equipment-condition records.
- Integrating operating expenditure and energy consumption data.
- Developing cost-per-unit-production analysis.
- Evaluating maintenance and production optimisation scenarios.
- Exploring additional forecasting and anomaly detection approaches.
- Establishing a common evaluation framework across all forecasting models.
- Developing predictive maintenance and operational decision-support capabilities.

These extensions could further develop the project into a cost-aware production monitoring and optimisation system.

## 15. Data Source and Acknowledgement

The project uses the Equinor Volve field dataset, released for research and educational purposes.

The dataset provides historical production and operational measurements for exploring industrial data analytics, forecasting, and production performance assessment.

---

**Project Focus:** Oil & Gas Analytics | Production Forecasting | Machine Learning | Anomaly Detection | Production Decline Analysis | Power BI | Industrial Decision Support