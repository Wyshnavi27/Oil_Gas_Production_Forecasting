# Random Forest Regression – Oil Production Forecasting

## 1. Project Overview

The objective of this project was to develop a Machine Learning model to forecast oil production using historical oil and gas production data from the Volve dataset.

Random Forest Regression was selected because it can capture non-linear relationships between production variables and oil production.

The model uses historical production patterns, operational information, and engineered features to predict oil production.

## 2. Features Used

The following feature categories were used:

- **Historical production features:** Previous oil, gas, and water production values (lag features).
- **Rolling statistics:** Three-observation rolling averages of oil, gas, and water production.
- **Calendar features:** Year, month, day of year, and days since the beginning of the dataset.
- **Operational features:** On-stream hours and operating time percentage.
- **Well information:** One-hot encoded well bore identifiers.

The target variable was `TARGET_OIL_VOL`.

The date column (`DATEPRD`) was excluded from the model input features.

## 3. Data Preparation

The processed training and testing datasets were loaded from CSV files.

| Dataset | Observations | Features |
|---|---:|---:|
| Training dataset | 7,293 | 23 |
| Testing dataset | 1,826 | 23 |

A chronological training-validation split was created within the original training dataset to evaluate different hyperparameter configurations.

- Training portion for tuning: 4,623 observations
- Validation portion: 2,670 observations
- Final test dataset: 1,826 observations

The final test dataset was kept separate during hyperparameter tuning.

## 4. Baseline Random Forest Model

A baseline Random Forest Regressor was developed using the following configuration:

| Hyperparameter | Value |
|---|---|
| Number of trees (`n_estimators`) | 100 |
| Maximum depth (`max_depth`) | None |
| Minimum samples split | 2 |
| Minimum samples leaf | 1 |
| Maximum features | sqrt |
| Bootstrap | True |
| Random state | 42 |

### Baseline Test Performance

| Evaluation Metric | Result |
|---|---:|
| MAE | 74.03 |
| RMSE | 105.99 |
| R² | 0.8787 |

## 5. Hyperparameter Tuning

Manual hyperparameter tuning was performed by evaluating nine different Random Forest configurations.

The following hyperparameters were investigated:

- `n_estimators`: Number of decision trees in the forest.
- `max_depth`: Maximum depth of each decision tree.
- `min_samples_split`: Minimum number of samples required to split an internal node.
- `min_samples_leaf`: Minimum number of samples required at a leaf node.

A chronological validation dataset was used to compare the candidate models.

### Best Validation Configuration

Candidate 5 achieved the best validation performance.

| Hyperparameter | Selected Value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 20 |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 2 |
| `max_features` | sqrt |
| `bootstrap` | True |
| `random_state` | 42 |

### Best Validation Results

| Metric | Result |
|---|---:|
| MAE | 187.54 |
| RMSE | 255.22 |

## 6. Final Tuned Random Forest Model

After selecting the best hyperparameter configuration, the final Random Forest model was retrained using the complete original training dataset.

The untouched test dataset was then used for final evaluation.

### Final Test Performance

| Evaluation Metric | Result |
|---|---:|
| MAE | 65.68 |
| MSE | 9,603.97 |
| RMSE | 98.00 |
| R² | 0.8963 |

## 7. Baseline vs Tuned Model Comparison

The baseline and tuned models were evaluated using the same test dataset.

| Metric | Baseline Model | Tuned Model |
|---|---:|---:|
| MAE | 74.03 | 65.68 |
| RMSE | 105.99 | 98.00 |
| R² | 0.8787 | 0.8963 |

### Performance Improvement

- MAE decreased by approximately **11.27%**.
- RMSE decreased by approximately **7.54%**.
- R² improved from **0.8787 to 0.8963**.

These results indicate that the tuned model performed better than the baseline model on the test dataset.

## 8. Model Diagnostics

Additional diagnostic analysis was performed to understand the behaviour of the final model.

### Actual vs Predicted Production

An actual-versus-predicted plot was created to visually compare the model's predictions with actual oil production values.

The predictions generally followed the production pattern, although some production peaks were not captured accurately.

### Residual Analysis

Residuals were calculated as:

`Residual = Actual Production - Predicted Production`

A residual scatter plot was created to examine prediction errors.

The analysis showed that some observations had relatively large positive and negative residuals, indicating that prediction errors were not uniform across all production levels.

## 9. Zero-Production Analysis

The final test dataset contained:

- Zero-production observations: 367
- Non-zero-production observations: 1,459

The model's performance was evaluated separately for these two groups.

| Production Group | Baseline MAE | Tuned MAE |
|---|---:|---:|
| Zero production | 135.04 | 96.98 |
| Non-zero production | 58.68 | 57.81 |

The tuned model reduced the MAE for zero-production observations by approximately 28.19%.

This analysis highlighted that zero-production observations were more challenging for the model to predict accurately than non-zero-production observations.

## 10. Conclusion

A Random Forest Regression model was developed to forecast oil production using historical production data, engineered lag features, rolling averages, calendar information, well identifiers, and operational variables.

After establishing a baseline model, nine hyperparameter configurations were evaluated using a chronological training-validation split.

Candidate 5 achieved the best validation performance. The selected configuration was retrained using the complete training dataset and evaluated on the untouched test dataset.

The final model achieved:

- MAE: 65.68
- RMSE: 98.00
- R²: 0.8963

The tuned model outperformed the baseline model across all three principal evaluation metrics.

Additional residual analysis and zero-production subgroup evaluation were conducted to understand model behaviour and identify areas where prediction performance could be improved.

Overall, this project demonstrates the application of Random Forest Regression to an oil production forecasting problem using engineered production and operational features.
