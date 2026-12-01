# LSTM Model – Oil Production Forecasting

## 1. Introduction

Long Short-Term Memory (LSTM) is a type of Recurrent Neural Network (RNN) designed to learn patterns from sequential data.

In this project, LSTM was implemented as an experimental deep learning model to forecast oil production using historical production-related features.

The objective was to investigate whether a sequence-based deep learning model could improve forecasting performance compared with traditional machine learning models.

## 2. Dataset Preparation

A multivariate LSTM approach was selected.

- **Prediction target:** `TARGET_OIL_VOL`
- **Input features:** 23 features, including oil, gas and water lag features, rolling averages, calendar variables, operational variables and well identifiers.
- **Sequence length:** 7 recorded observations.
- **Scaling:** MinMaxScaler was used for input features and the target. The scalers were fitted using training data only.
- **Well separation:** Sequences were created separately for each well to prevent mixing production histories from different wells.

The training and testing sequences were created as follows:

| Dataset | Input shape | Target shape |
|---|---|---|
| Training | (7263, 7, 23) | (7263, 1) |
| Testing | (1820, 7, 23) | (1820, 1) |

The test sequences used the last six available training observations as historical context where possible. Well F5 AH had no training observations, so its first six test observations could not form complete sequences.

## 3. LSTM Model Architecture

The following architecture was implemented:

| Layer | Configuration |
|---|---|
| Input | 7 observations × 23 features |
| LSTM | 64 units |
| Dense | 32 units, ReLU activation |
| Output | 1 neuron |

**Total trainable parameters:** 24,641

The LSTM layer learns sequential patterns, while the Dense layers transform the learned information into an oil production prediction.

## 4. Model Compilation and Training

The model was compiled using:

- **Optimizer:** Adam
- **Loss function:** Mean Squared Error (MSE)
- **Evaluation metric:** Mean Absolute Error (MAE)

Training configuration:

- Epochs: 30
- Batch size: 32
- Validation split: 20%
- Shuffle: False

### Final Training Results

| Metric | Result |
|---|---:|
| Training loss | 0.0061 |
| Training MAE | 0.0398 |
| Validation loss | 0.00073255 |
| Validation MAE | 0.0204 |

The training and validation losses decreased overall during training.

## 5. Test Performance

Predictions were converted back to the original oil production scale before evaluation.

| Metric | LSTM Result |
|---|---:|
| MAE | 183.35 |
| MSE | 43,688.60 |
| RMSE | 209.02 |
| R² | 0.5285 |

The model explained approximately 52.85% of the variation in the test targets.

## 6. Comparison with Other Models

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive baseline | 25.48 | 86.51 | 0.9192 |
| Tuned Random Forest | 65.68 | 98.00 | 0.8963 |
| Tuned XGBoost | 61.59 | 94.09 | 0.9044 |
| LSTM | 183.35 | 209.02 | 0.5285 |

The Naive, Random Forest and XGBoost models were evaluated on 1,826 test observations, whereas LSTM used 1,820 test sequences. Therefore, the comparison is not perfectly identical.

The Naive baseline is also a lag-based baseline using the previous recorded production observation, rather than a conventional persistence prediction using current production.

Among the tested machine learning models, XGBoost achieved the best performance. LSTM did not outperform the tuned Random Forest or XGBoost models.

## 7. Limitations

1. The dataset may be relatively small for training a deep learning model.
2. The selected sequence length of seven observations may not capture longer-term production patterns.
3. The validation split was applied to sequences grouped by well, so it may not represent all wells equally.
4. LSTM required sequence preparation and additional computational steps.
5. The test performance was weaker than the tuned tree-based models.

## 8. Conclusion

LSTM was implemented successfully as an experimental deep learning approach for oil production forecasting.

Although the model learned patterns during training, its test performance was not competitive with the tuned Random Forest and XGBoost models.

XGBoost remains the best-performing machine learning model in this project.

This experiment demonstrates that more complex deep learning models do not necessarily outperform traditional machine learning models, particularly when working with relatively small structured datasets.

The project will now proceed to Production Decline Analysis and Anomaly Detection to connect forecasting results with practical oil and gas production monitoring.