# XGBoost Model – Oil and Gas Production Forecasting

## 1. Project Objective

The objective of this stage was to develop an XGBoost regression model to forecast the next day's oil production using historical production data and engineered features from the Volve dataset.

The target variable was `TARGET_OIL_VOL`, representing the next day's oil production.

The model used features such as:

- Historical oil, gas, and water production (lag features)
- Three-day rolling averages
- Calendar features such as year, month, and day of year
- Operating hours and operating time percentage
- Well identification features

## 2. Introduction to XGBoost

XGBoost (Extreme Gradient Boosting) is an ensemble machine learning algorithm based on decision trees.

It builds trees sequentially, where each new tree attempts to correct the errors made by the previous trees. By combining multiple trees, XGBoost can learn complex patterns and relationships in the data.

XGBoost was selected because it can:
- Capture nonlinear relationships between production variables.
- Handle interactions between multiple engineered features.
- Work effectively with structured tabular datasets.
- Provide feature importance to help understand which inputs influence predictions.

In this project, XGBoost was used as a supervised regression model to predict next-day oil production.

## 3. Data Preparation

The processed Volve production dataset was used for developing the XGBoost model. The data had already undergone cleaning, feature engineering, and preprocessing during the earlier stages of the project.

### 3.1 Dataset Overview

The prepared dataset was divided into training and testing sets.

| Dataset | Shape |
|---|---:|
| Training Dataset | (7293, 25) |
| Testing Dataset | (1826, 25) |

Each dataset contained 23 input features, the target variable, and the date column.

### 3.2 Feature and Target Separation

The target variable, `TARGET_OIL_VOL`, represents the next day's oil production and was separated from the input features.

The input features included:

- Historical oil, gas, and water production values (lag features).
- Three-day rolling averages.
- Calendar features such as year, month, and day of year.
- Operational features such as on-stream hours and operating time percentage.
- Encoded well identification features.

The `DATEPRD` column was excluded from the model inputs and retained for date tracking and analysis.

### 3.3 Data Validation

The training and testing datasets were checked for missing values before model training. No missing values were found in the model input features.

The same prepared datasets were used for both Random Forest and XGBoost, ensuring consistency when comparing their performance.

### 3.4 Train-Test Split

A chronological split was used to divide the data:

- **Training period:** 15 February 2008 – 15 September 2015
- **Testing period:** 16 September 2015 – 16 September 2016

This approach ensured that the model was trained on historical data and evaluated on a later, unseen period, reflecting a realistic forecasting scenario.

## 4. Baseline XGBoost Model

A baseline XGBoost regression model was developed using the following hyperparameters:

| Parameter | Value |
|---|---:|
| n_estimators | 100 |
| learning_rate | 0.1 |
| max_depth | 6 |
| objective | reg:squarederror |
| random_state | 42 |

The baseline model was trained using the prepared training dataset and evaluated on the unseen test dataset.

### 4.1 Baseline Model Performance

| Evaluation Metric | Result |
|---|---:|
| MAE | 64.13 |
| MSE | 10,025.13 |
| RMSE | 100.13 |
| R² Score | 0.8917 |

**Interpretation:**

- **MAE (64.13):** The average absolute difference between actual and predicted oil production was approximately 64.13 units.
- **RMSE (100.13):** The higher value compared with MAE indicates that some larger prediction errors influenced the overall performance.
- **R² Score (0.8917):** The model explained approximately 89.17% of the variation in the actual oil production values.

The baseline model demonstrated good predictive performance and provided a starting point for further improvement through hyperparameter tuning.

## 5. Baseline Model Diagnostic Analysis

To further evaluate the baseline XGBoost model, diagnostic plots and residual analysis were performed.

### 5.1 Actual vs Predicted Values

The actual and predicted oil production values were compared using a scatter plot.

The plot showed that the model captured several production patterns, although some differences between actual and predicted values were observed, particularly at certain production levels.

### 5.2 Residuals vs Predicted Values

Residuals were calculated as:

**Residual = Actual Production − Predicted Production**

The residual plot showed that most observations were concentrated around the zero reference line. However, some larger positive and negative residuals indicated that the model occasionally made substantial prediction errors.

### 5.3 Residual Distribution

The residual histogram showed that most prediction errors were concentrated around the centre, with a slight negative tendency and some extreme values on both sides.

A negative residual indicates overprediction, while a positive residual indicates underprediction.

### 5.4 Residual Statistics

| Statistic | Value |
|---|---:|
| Mean Residual | -47.36 |
| Median Residual | -32.31 |
| Minimum Residual | -1094.05 |
| Maximum Residual | 789.45 |

The negative mean and median residuals indicate a tendency towards overprediction. The wide range between the minimum and maximum residuals also shows that some predictions had considerably larger errors.

Overall, the diagnostic analysis provided additional insight into the model's prediction errors and highlighted areas for potential improvement.

## 6. XGBoost Hyperparameter Tuning

After evaluating the baseline model, hyperparameter tuning was performed to identify a better model configuration and improve prediction accuracy.

Six different combinations of hyperparameters were tested. The parameters included:

- `n_estimators`: Number of decision trees.
- `learning_rate`: Controls the contribution of each tree.
- `max_depth`: Maximum depth of each tree.
- `subsample`: Proportion of training observations used to build each tree.
- `colsample_bytree`: Proportion of input features selected for each tree.

### 6.1 Training and Validation Split

The original training dataset was further divided chronologically into training and validation sets.

| Dataset | Observations | Date Range |
|---|---:|---|
| Training | 4,623 | 15 Feb 2008 – 27 Mar 2014 |
| Validation | 2,670 | 28 Mar 2014 – 15 Sep 2015 |

This allowed the different hyperparameter combinations to be evaluated on unseen validation data without using the final test dataset.

### 6.2 Candidate Evaluation

Six candidate configurations were evaluated using MAE, RMSE, and R².

The results were:

| Candidate | MAE | RMSE | R² |
|---|---:|---:|---:|
| 1 | 202.96 | 270.93 | 0.6326 |
| 2 | 208.33 | 285.66 | 0.5916 |
| 3 | 166.16 | 212.52 | 0.7740 |
| 4 | 167.86 | 219.57 | 0.7587 |
| 5 | 183.59 | 272.24 | 0.6291 |
| 6 | 192.87 | 249.96 | 0.6873 |

Candidate 3 achieved the lowest MAE and RMSE, along with the highest R² score among the six configurations.

Therefore, Candidate 3 was selected as the best-performing configuration based on validation results.

### 6.3 Selected Hyperparameters

The selected configuration used the following values:

| Parameter | Selected Value |
|---|---:|
| n_estimators | 100 |
| learning_rate | 0.05 |
| max_depth | 5 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |

The selected configuration was then retrained using the complete original training dataset before final evaluation on the test dataset.

## 7. Tuned XGBoost Model Evaluation

After selecting the best hyperparameter configuration, the XGBoost model was retrained using the complete training dataset.

The tuned model was then evaluated on the same unseen test dataset used for the baseline model.

### 7.1 Tuned Model Performance

| Evaluation Metric | Result |
|---|---:|
| MAE | 61.59 |
| MSE | 8,853.65 |
| RMSE | 94.09 |
| R² Score | 0.9044 |

### 7.2 Performance Comparison: Baseline vs Tuned XGBoost

The baseline and tuned models were compared using their test dataset results.

| Evaluation Metric | Baseline | Tuned |
|---|---:|---:|
| MAE | 64.13 | 61.59 |
| MSE | 10,025.13 | 8,853.65 |
| RMSE | 100.13 | 94.09 |
| R² Score | 0.8917 | 0.9044 |

**Observations:**

- MAE decreased by approximately 3.96%.
- RMSE decreased by approximately 6.02%.
- MSE decreased by approximately 11.69%.
- R² improved from 0.8917 to 0.9044.

The tuned model demonstrated better performance across all four evaluation metrics compared with the baseline model.

These results indicate that hyperparameter tuning improved the model's ability to predict next-day oil production.

## 8. Tuned Random Forest vs Tuned XGBoost Comparison

After completing hyperparameter tuning for both Random Forest and XGBoost, their final test performance was compared to identify the better-performing model.

Both models were evaluated using the same unseen test dataset.

### 8.1 Performance Comparison

| Evaluation Metric | Tuned Random Forest | Tuned XGBoost |
|---|---:|---:|
| MAE | 65.68 | 61.59 |
| RMSE | 98.00 | 94.09 |
| R² Score | 0.8963 | 0.9044 |

### 8.2 Observations

- **MAE:** XGBoost achieved a lower MAE, indicating smaller average absolute prediction errors.
- **RMSE:** XGBoost achieved a lower RMSE, indicating better performance in terms of larger prediction errors.
- **R² Score:** XGBoost achieved a slightly higher R² score, explaining a greater proportion of the variation in oil production.

### 8.3 Model Selection

Based on the evaluation results, tuned XGBoost outperformed tuned Random Forest across all three metrics.

Therefore, **Tuned XGBoost was selected as the best-performing machine learning model** in this comparison.

Although the improvement was relatively modest, XGBoost provided better overall predictive performance on the test dataset.

## 9. Tuned XGBoost Model Diagnostic Analysis

Diagnostic analysis was performed on the tuned XGBoost model to understand its prediction behaviour and error distribution.

### 9.1 Actual vs Predicted Values

The actual and predicted oil production values were compared using a scatter plot.

The plot showed that the model captured several production patterns. However, some differences between actual and predicted values remained, particularly for certain production levels.

### 9.2 Residuals vs Predicted Values

The residual plot showed that most observations were concentrated around the zero reference line.

Some observations showed larger positive and negative residuals, indicating occasional underprediction and overprediction.

The plot also showed distinct vertical patterns, which are characteristic of predictions made by tree-based models.

### 9.3 Residual Distribution

The residual histogram showed that most prediction errors were concentrated around the centre, although the distribution still contained some extreme values on both sides.

Compared with the baseline model, the tuned model showed a slightly wider range of extreme residuals on the positive side.

### 9.4 Residual Statistics

| Statistic | Value |
|---|---:|
| Mean Residual | -50.05 |
| Median Residual | -38.04 |
| Minimum Residual | -1084.08 |
| Maximum Residual | 998.55 |

The negative mean and median residuals indicate a tendency towards overprediction.

Although the tuned model achieved better overall evaluation metrics, the residual analysis showed that some large prediction errors remained.

### 9.5 Overall Diagnostic Findings

The diagnostic analysis confirmed that hyperparameter tuning improved overall predictive performance. However, the model still showed some prediction errors, particularly in observations with larger deviations.

This highlights that improved evaluation metrics do not necessarily eliminate all prediction errors.

## 10. Conclusion

In this stage of the project, an XGBoost regression model was developed to forecast next-day oil production using historical production data and engineered features from the Volve dataset.

The baseline model demonstrated good predictive performance. Through hyperparameter tuning, the model's MAE improved from 64.13 to 61.59, while its R² score increased from 0.8917 to 0.9044.

The tuned XGBoost model was also compared with the tuned Random Forest model. XGBoost achieved better results across MAE, RMSE, and R², making it the best-performing model among the two machine learning approaches evaluated.

Although the tuned model provided improved predictions, diagnostic analysis showed that some large prediction errors remained.

Overall, XGBoost provided a strong machine learning approach for oil production forecasting and completed the machine learning modelling stage of this project.
