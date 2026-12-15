# Import pandas for data manipulation
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

# Load the processed training dataset
train_df = pd.read_csv(
    "data/processed/ml_datasets/train_dataset_processed.csv"
)

# Load the processed testing dataset
test_df = pd.read_csv(
    "data/processed/ml_datasets/test_dataset_processed.csv"
)

# Display the dataset shapes
print("Training dataset shape:", train_df.shape)
print("Testing dataset shape:", test_df.shape)

# Extract actual oil production values from the testing dataset
y_test = test_df["TARGET_OIL_VOL"]

# Generate Naive Forecast predictions using the previous oil production
y_pred_naive = test_df["num__OIL_LAG_1"]

# Display the first five actual and predicted values
print("Actual oil production:")
print(y_test.head())

print("\nNaive Forecast predictions:")
print(y_pred_naive.head())

# Calculate the prediction errors
forecast_errors = y_test - y_pred_naive

# Calculate the absolute prediction errors
absolute_errors = forecast_errors.abs()

# Display the first five forecast errors
print("Forecast errors:")
print(forecast_errors.head())

print("\nAbsolute forecast errors:")
print(absolute_errors.head())

# Calculate Mean Absolute Error for the Naive Forecast model
mae_naive = mean_absolute_error(y_test, y_pred_naive)

# Display the MAE
print("Naive Forecast MAE:", mae_naive)

# Calculate Root Mean Squared Error for the Naive Forecast model
rmse_naive = mean_squared_error(
    y_test,
    y_pred_naive
) ** 0.5

# Display the RMSE
print("Naive Forecast RMSE:", rmse_naive)

# Calculate R-squared for the Naive Forecast model
r2_naive = r2_score(y_test, y_pred_naive)

# Display the R-squared score
print("Naive Forecast R2:", r2_naive)


# Export Naive Forecast results for Power BI

from pathlib import Path

# Load original test data for date and well information
test_metadata_df = pd.read_csv(
    "data/processed/ml_datasets/test_dataset.csv"
)

# Prepare prediction results
naive_results = pd.DataFrame({
    "DATEPRD": test_metadata_df["DATEPRD"],
    "WELL_BORE_CODE": test_metadata_df["WELL_BORE_CODE"],
    "Actual_Oil": y_test,
    "Predicted_Oil": y_pred_naive
})

# Save prediction results
output_path = Path(
    "results/forecasting/tables/naive_forecast_predictions.csv"
)

naive_results.to_csv(output_path, index=False)

print("\nNaive Forecast results saved successfully.")
print(naive_results.head())


# Plot actual and predicted oil production values
plt.figure(figsize=(15, 6))

plt.plot(
    y_test.values[:200],
    label="Actual Oil Production"
)

plt.plot(
    y_pred_naive.values[:200],
    label="Naive Forecast Prediction"
)

# Add plot title and axis labels
plt.title("Actual vs Predicted Oil Production - Naive Forecast")
plt.xlabel("Test Data Observations")
plt.ylabel("Oil Production Volume")

# Display legend and grid
plt.legend()
plt.grid(True)

# Save the forecasting figure
figure_path = Path(
    "results/forecasting/figures/naive_actual_vs_predicted.png"
)

plt.tight_layout()
plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

# Display the plot
plt.show()