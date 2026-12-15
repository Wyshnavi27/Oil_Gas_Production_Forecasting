import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the processed training dataset
train_df = pd.read_csv("data/processed/ml_datasets/train_dataset_processed.csv")

# Load the processed testing dataset
test_df = pd.read_csv("data/processed/ml_datasets/test_dataset_processed.csv")

# Display dataset dimensions
print("Training Dataset Shape:", train_df.shape)
print("Testing Dataset Shape:", test_df.shape)

# Separate input features and target variable

# Training data
X_train = train_df.drop(columns=["TARGET_OIL_VOL", "DATEPRD"])
y_train = train_df["TARGET_OIL_VOL"]

# Testing data
X_test = test_df.drop(columns=["TARGET_OIL_VOL", "DATEPRD"])
y_test = test_df["TARGET_OIL_VOL"]

# Display the shapes
print("\nTraining Features Shape:", X_train.shape)
print("Training Target Shape:", y_train.shape)

print("\nTesting Features Shape:", X_test.shape)
print("Testing Target Shape:", y_test.shape)
# Check for missing values in training and testing features

print("\nMissing Values in Training Features:")
print(X_train.isnull().sum().sum())

print("\nMissing Values in Testing Features:")
print(X_test.isnull().sum().sum())

# Create the baseline XGBoost regression model
xgb_model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

# Train the model using the training dataset
xgb_model.fit(X_train, y_train)

print("\nXGBoost model training completed!")

# Generate predictions using the trained XGBoost model
y_pred = xgb_model.predict(X_test)

# Display the first 10 predictions
print("\nFirst 10 XGBoost Predictions:")
print(y_pred[:10])

# Display the number of predictions
print("\nTotal Predictions:", len(y_pred))

# Calculate evaluation metrics

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

# Display model performance
print("\nXGBoost Model Performance")
print("-------------------------")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Plot 1: Actual vs Predicted Oil Production

plt.figure(figsize=(12, 6))

plt.plot(
    y_test.values[:200],
    label="Actual Oil Production",
    marker="o"
)

plt.plot(
    y_pred[:200],
    label="Predicted Oil Production",
    marker="x"
)

plt.title("XGBoost: Actual vs Predicted Oil Production")
plt.xlabel("Test Observations")
plt.ylabel("Oil Production (bpd)")
plt.legend()
plt.grid(True)

plt.show()

# Plot 2: Residuals vs Predicted Values

# Calculate residuals
residuals = y_test.values - y_pred

plt.figure(figsize=(10, 6))

plt.scatter(
    y_pred,
    residuals,
    alpha=0.5
)

# Add a horizontal reference line at zero
plt.axhline(
    y=0,
    color="red",
    linestyle="--",
    label="Zero Error Line"
)

plt.title("XGBoost: Residuals vs Predicted Values")
plt.xlabel("Predicted Oil Production (bpd)")
plt.ylabel("Residuals (bpd)")
plt.legend()
plt.grid(True)

plt.show()

# Plot 3: Distribution of Residuals

plt.figure(figsize=(10, 6))

plt.hist(
    residuals,
    bins=40,
    edgecolor="black",
    alpha=0.7
)

# Add a vertical reference line at zero
plt.axvline(
    x=0,
    color="red",
    linestyle="--",
    label="Zero Error Line"
)

plt.title("XGBoost: Distribution of Residuals")
plt.xlabel("Residuals (bpd)")
plt.ylabel("Frequency")
plt.legend()
plt.grid(True)

plt.show()

# Analyse residual statistics

print("\nResidual Analysis")
print("-----------------")

print("Mean Residual:", np.mean(residuals))
print("Median Residual:", np.median(residuals))
print("Minimum Residual:", np.min(residuals))
print("Maximum Residual:", np.max(residuals))

# Plot 4: XGBoost Feature Importance

# Extract feature importance scores
feature_importance = pd.Series(
    xgb_model.feature_importances_,
    index=X_train.columns
)

# Sort features by importance
feature_importance = feature_importance.sort_values(
    ascending=False
)

# Select the top 15 features
top_features = feature_importance.head(15)

# Create horizontal bar chart
plt.figure(figsize=(10, 7))

top_features.sort_values().plot(
    kind="barh"
)

plt.title("XGBoost: Top 15 Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.grid(axis="x")

plt.show()

# Supporting Analysis: Inspect Extreme Prediction Errors

# Create a results DataFrame
results_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred,
    "Residual": residuals
})

# Add the corresponding dates
results_df["DATEPRD"] = test_df["DATEPRD"].values

# Calculate absolute residuals
results_df["Absolute_Error"] = np.abs(results_df["Residual"])

# Display the 10 observations with the largest errors
largest_errors = results_df.sort_values(
    by="Absolute_Error",
    ascending=False
).head(10)

print("\nTop 10 Largest Prediction Errors")
print("--------------------------------")
print(largest_errors)

# Supporting Analysis: Zero vs Non-Zero Production

# Identify zero and non-zero production observations
zero_mask = y_test == 0
non_zero_mask = y_test > 0

# Count observations
zero_count = zero_mask.sum()
non_zero_count = non_zero_mask.sum()

# Calculate MAE for each category
zero_mae = mean_absolute_error(
    y_test[zero_mask],
    y_pred[zero_mask]
)

non_zero_mae = mean_absolute_error(
    y_test[non_zero_mask],
    y_pred[non_zero_mask]
)

# Display results
print("\nXGBoost: Zero vs Non-Zero Production")
print("-----------------------------------")

print("Zero-production observations:", zero_count)
print("Non-zero production observations:", non_zero_count)

print("Zero-production MAE:", zero_mae)
print("Non-zero-production MAE:", non_zero_mae)

# =========================================
# XGBOOST HYPERPARAMETER TUNING
# =========================================


# Convert DATEPRD into datetime format
train_df["DATEPRD"] = pd.to_datetime(train_df["DATEPRD"])

# Split the original training dataset by date
train_part = train_df[train_df["DATEPRD"] <= "2014-03-27"]
validation_part = train_df[train_df["DATEPRD"] >= "2014-03-28"]

# Separate input features and target variable
X_train_tune = train_part.drop(
    columns=["TARGET_OIL_VOL", "DATEPRD"]
)
y_train_tune = train_part["TARGET_OIL_VOL"]

X_val = validation_part.drop(
    columns=["TARGET_OIL_VOL", "DATEPRD"]
)
y_val = validation_part["TARGET_OIL_VOL"]

# Display dataset shapes
print("\nXGBoost Training and Validation Split")
print("-------------------------------------")

print("Training features shape:", X_train_tune.shape)
print("Training target shape:", y_train_tune.shape)

print("Validation features shape:", X_val.shape)
print("Validation target shape:", y_val.shape)

# Display date ranges
print("\nTraining date range:")
print(train_part["DATEPRD"].min(), "to", train_part["DATEPRD"].max())

print("\nValidation date range:")
print(validation_part["DATEPRD"].min(), "to", validation_part["DATEPRD"].max())


# -----------------------------------------
#  DEFINE HYPERPARAMETER CANDIDATES
# -----------------------------------------

xgb_candidates = [
    {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },
    {
        "n_estimators": 200,
        "learning_rate": 0.1,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },
    {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },
    {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },
    {
        "n_estimators": 200,
        "learning_rate": 0.1,
        "max_depth": 6,
        "subsample": 1.0,
        "colsample_bytree": 1.0
    },
    {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 1.0,
        "colsample_bytree": 1.0
    }
]

print("\nTotal XGBoost Candidates:", len(xgb_candidates))

# -----------------------------------------
#  CREATE REUSABLE EVALUATION FUNCTION
# -----------------------------------------

def evaluate_xgboost(candidate):

    # Create XGBoost model using candidate parameters
    model = XGBRegressor(
        **candidate,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    # Train the model
    model.fit(X_train_tune, y_train_tune)

    # Predict using validation dataset
    y_val_pred = model.predict(X_val)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_val, y_val_pred)

    mse = mean_squared_error(y_val, y_val_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_val, y_val_pred)

    # Return evaluation results
    return mae, rmse, r2


# -----------------------------------------
#  EVALUATE ALL CANDIDATES
# -----------------------------------------

# Create an empty list to store results
xgb_results = []

# Evaluate each candidate
for i, candidate in enumerate(xgb_candidates, start=1):

    print(f"\nEvaluating XGBoost Candidate {i}...")

    mae, rmse, r2 = evaluate_xgboost(candidate)

    # Store candidate parameters and evaluation metrics
    xgb_results.append({
        "Candidate": i,
        "n_estimators": candidate["n_estimators"],
        "learning_rate": candidate["learning_rate"],
        "max_depth": candidate["max_depth"],
        "subsample": candidate["subsample"],
        "colsample_bytree": candidate["colsample_bytree"],
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

# Convert results into a DataFrame
xgb_results_df = pd.DataFrame(xgb_results)

# Sort candidates by MAE
xgb_results_df = xgb_results_df.sort_values(
    by="MAE",
    ascending=True
)

# Save XGBoost hyperparameter tuning results
xgb_results_df.to_csv(
    "results/forecasting/tables/xgboost_tuning_results.csv",
    index=False
)

print("\nXGBoost tuning results saved successfully.")

print("\nXGBoost Hyperparameter Tuning Results")
print("-------------------------------------")
print(xgb_results_df.to_string(index=False))


# -----------------------------------------
#  TRAIN THE BEST XGBOOST MODEL
# -----------------------------------------

# Select the best candidate
best_candidate = xgb_candidates[2]

print("\nSelected XGBoost Hyperparameters:")
print(best_candidate)

# Create the final XGBoost model
best_xgb_model = XGBRegressor(
    **best_candidate,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

# Train using the complete training dataset
best_xgb_model.fit(X_train, y_train)

print("\nBest XGBoost model training completed!")

# Predict using the test dataset
y_pred_tuned = best_xgb_model.predict(X_test)

# Export tuned XGBoost predictions
from pathlib import Path

test_metadata_df = pd.read_csv("data/processed/ml_datasets/test_dataset.csv")

xgb_results = pd.DataFrame({
    "DATEPRD": test_metadata_df["DATEPRD"],
    "WELL_BORE_CODE": test_metadata_df["WELL_BORE_CODE"],
    "Actual_Oil": y_test.reset_index(drop=True),
    "Predicted_Oil": y_pred_tuned
})

output_path = Path("results/forecasting/tables/xgboost_predictions.csv")
xgb_results.to_csv(output_path, index=False)

print("\nTuned XGBoost predictions exported successfully.")

print("\nFirst 10 Tuned XGBoost Predictions:")
print(y_pred_tuned[:10])


# -----------------------------------------
#  EVALUATE TUNED XGBOOST MODEL
# -----------------------------------------

# Calculate evaluation metrics
tuned_mae = mean_absolute_error(y_test, y_pred_tuned)

tuned_mse = mean_squared_error(y_test, y_pred_tuned)

tuned_rmse = np.sqrt(tuned_mse)

tuned_r2 = r2_score(y_test, y_pred_tuned)

# Display model performance
print("\nTuned XGBoost Model Performance")
print("--------------------------------")
print("MAE:", tuned_mae)
print("MSE:", tuned_mse)
print("RMSE:", tuned_rmse)
print("R2:", tuned_r2)


# -----------------------------------------
#  COMPARE TUNED RANDOM FOREST
#         AND TUNED XGBOOST
# -----------------------------------------

comparison_results = {
    "Model": ["Random Forest", "XGBoost"],
    "MAE": [65.6836, tuned_mae],
    "RMSE": [98.0, tuned_rmse],
    "R2": [0.8963, tuned_r2]
}

comparison_df = pd.DataFrame(comparison_results)

print("\nTuned Model Performance Comparison")
print("----------------------------------")
print(comparison_df.to_string(index=False))


# -----------------------------------------
# TUNED XGBOOST - ACTUAL VS PREDICTED
# -----------------------------------------

plt.figure(figsize=(10, 6))

plt.scatter(
    y_test[:200],
    y_pred_tuned[:200],
    alpha=0.6
)

# Perfect prediction reference line
min_value = min(y_test[:200].min(), y_pred_tuned[:200].min())
max_value = max(y_test[:200].max(), y_pred_tuned[:200].max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual Oil Production")
plt.ylabel("Predicted Oil Production")
plt.title("Tuned XGBoost: Actual vs Predicted Production")

plt.tight_layout()
plt.savefig(
    "results/forecasting/figures/xgboost_actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# -----------------------------------------
#  TUNED XGBOOST - RESIDUALS VS PREDICTED
# -----------------------------------------

# Calculate residuals
residuals_tuned = y_test.values - y_pred_tuned

plt.figure(figsize=(10, 6))

plt.scatter(
    y_pred_tuned,
    residuals_tuned,
    alpha=0.6
)

# Reference line at zero
plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Oil Production")
plt.ylabel("Residuals")
plt.title("Tuned XGBoost: Residuals vs Predicted Values")

plt.tight_layout()
plt.savefig(
    "results/forecasting/figures/xgboost_residual_analysis.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# -----------------------------------------
#  TUNED XGBOOST - RESIDUAL DISTRIBUTION
# -----------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    residuals_tuned,
    bins=40,
    alpha=0.7
)

# Reference line at zero
plt.axvline(
    x=0,
    linestyle="--"
)

plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.title("Tuned XGBoost: Residual Distribution")

plt.tight_layout()
plt.savefig(
    "results/forecasting/figures/xgboost_residual_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# -----------------------------------------
#  TUNED XGBOOST RESIDUAL STATISTICS
# -----------------------------------------

print("\nTuned XGBoost Residual Statistics")
print("---------------------------------")

print("Mean Residual:", np.mean(residuals_tuned))
print("Median Residual:", np.median(residuals_tuned))
print("Minimum Residual:", np.min(residuals_tuned))
print("Maximum Residual:", np.max(residuals_tuned))







