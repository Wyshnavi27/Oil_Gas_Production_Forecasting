# Overall Model Comparison

## 1. Introduction

The purpose of this analysis is to compare the forecasting performance of the models developed in the Oil and Gas Production Forecasting project.

The following models were evaluated:

- Naive Forecast (lag-based baseline)
- Random Forest (Tuned)
- XGBoost (Tuned)
- Prophet
- ARIMA (1,1,1)

The models were evaluated using three performance metrics:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted oil production.
- **Root Mean Squared Error (RMSE):** Penalizes larger prediction errors more heavily.
- **R-squared (R²):** Measures how well the model explains the variation in actual oil production.

The comparison helps identify the strengths and limitations of each forecasting approach.

## 2. Model Performance Comparison

The following table summarizes the evaluation results obtained from the forecasting models.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive Forecast (Lag-Based) | 25.4771 | 86.5076 | 0.9192 |
| Tuned Random Forest | 65.6836 | 97.9999 | 0.8963 |
| Tuned XGBoost | 61.5937 | 94.0938 | 0.9044 |
| Prophet | 557.3965 | 609.7118 | -25.6675 |
| ARIMA (1,1,1) | 372.6308 | 439.2860 | -2.3993 |

### Evaluation Notes

The Naive Forecast, Random Forest and XGBoost models were evaluated using the same test dataset containing 1,826 observations. Therefore, their results can be compared directly.

Prophet and ARIMA were evaluated using different subsets and time periods from Well F12. Their results are included for completeness but should not be treated as a directly comparable ranking against the other three models.

**Note:** The Naive Forecast used the previous recorded oil production (`OIL_LAG_1`) to predict the next recorded oil production. It is therefore a lag-based baseline, not a conventional persistence forecast using current production.

## 3. Results and Interpretation

### 3.1 Naive Forecast

The Naive Forecast achieved the lowest MAE (25.4771) and RMSE (86.5076), with an R² of 0.9192 among the three models evaluated on the same test dataset.

This indicates that the lag-based baseline performed strongly on the test observations. However, its forecasting setup should be considered when interpreting the result.

### 3.2 Random Forest

The tuned Random Forest model achieved:

- MAE: 65.6836
- RMSE: 97.9999
- R²: 0.8963

The model captured much of the variation in oil production. However, its errors were higher than those of the Naive Forecast and tuned XGBoost.

### 3.3 XGBoost

The tuned XGBoost model achieved:

- MAE: 61.5937
- RMSE: 94.0938
- R²: 0.9044

XGBoost outperformed Random Forest across all three evaluation metrics. It achieved lower prediction errors and a higher R² score.

Among the two machine-learning models, XGBoost demonstrated the best forecasting performance.

### 3.4 Prophet

Prophet achieved an MAE of 557.3965, RMSE of 609.7118 and R² of -25.6675 on its evaluation subset.

The negative R² indicates that Prophet performed worse than a baseline that predicts the mean of the actual target values on that evaluation subset.

### 3.5 ARIMA

The best evaluated ARIMA configuration was ARIMA(1,1,1), with:

- MAE: 372.6308
- RMSE: 439.2860
- R²: -2.3993

Its negative R² indicates poor predictive performance on its test period. Differencing helped make the series stationary, but stationarity alone did not guarantee accurate forecasts.

## 4. Overall Conclusion

The overall model comparison provided useful insights into different forecasting approaches for oil production prediction.

Among the two machine-learning models, tuned XGBoost achieved better performance than tuned Random Forest across MAE, RMSE and R².

The Naive Forecast achieved the lowest errors among the three models evaluated on the common test dataset. However, it used the previous recorded oil production as its prediction input, so its result should be interpreted as a lag-based baseline rather than a conventional persistence forecast.

Prophet and ARIMA showed weaker results on their respective evaluation subsets. Their results also cannot be directly ranked against the machine-learning models because they used different evaluation periods and test observations.

### Final Model Selection

Tuned XGBoost is selected as the best-performing machine-learning model in this project because it achieved:

- MAE: 61.5937
- RMSE: 94.0938![img.png](img.png)
- R²: 0.9044

This project demonstrates that more complex models do not automatically outperform simple forecasting baselines. Model performance depends on the characteristics of the data, feature engineering and forecasting approach.

Future improvements could include testing additional features, exploring deep-learning approaches and developing production decline and anomaly detection analysis.