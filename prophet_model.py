
# Import pandas for data manipulation
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt
# Import evaluation metrics for measuring forecasting performance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the cleaned oil and gas production dataset
prophet_df = pd.read_csv(
    "data/processed/volve_cleaned_production.csv",
    parse_dates=["DATEPRD"]
)

# Display the dataset dimensions
print("Dataset shape:", prophet_df.shape)

# Display the available columns
print("\nDataset columns:")
print(prophet_df.columns.tolist())

# Display the first five records
print("\nFirst five records:")
print(prophet_df.head())


# Display the number of records for each well
print("\nRecords per well:")
print(prophet_df["WELL_BORE_CODE"].value_counts())

# Display the well types and flow categories
print("\nWell type distribution:")
print(prophet_df["WELL_TYPE"].value_counts())

print("\nFlow kind distribution:")
print(prophet_df["FLOW_KIND"].value_counts())

# Display the unique well names
print("\nUnique wells:")
print(prophet_df["WELL_BORE_CODE"].unique())


# Display the date range for each production well
print("\nDate range for each well:")

well_date_range = prophet_df.groupby("WELL_BORE_CODE")["DATEPRD"].agg(
    ["min", "max", "count"]
)

print(well_date_range)

# Prepare Prophet input data for one production well
well_df = prophet_df[
    prophet_df["WELL_BORE_CODE"] == "NO 15/9-F-12 H"
][["DATEPRD", "BORE_OIL_VOL"]].copy()

# Rename columns according to Prophet requirements
well_df = well_df.rename(
    columns={
        "DATEPRD": "ds",
        "BORE_OIL_VOL": "y"
    }
)

# Display the prepared Prophet dataset
print("\nPrepared Prophet dataset:")
print(well_df.head())

# Display the dataset dimensions
print("\nPrepared dataset shape:", well_df.shape)

# Calculate the difference between consecutive production dates
well_df["DATE_GAP"] = well_df["ds"].diff().dt.days

# Display the distribution of date gaps
print("\nDate gap distribution:")
print(well_df["DATE_GAP"].value_counts().sort_index())

# Display records where the gap exceeds one calendar day
date_gaps = well_df[well_df["DATE_GAP"] > 1]

print("\nNumber of date gaps greater than one day:", len(date_gaps))

# Display the first few date gaps
print("\nFirst few date gaps:")
print(date_gaps[["ds", "DATE_GAP"]].head(10))

# Remove the temporary date-gap investigation column
well_df = well_df.drop(columns=["DATE_GAP"])

# Define the chronological cutoff date for training and testing
split_date = pd.Timestamp("2015-09-15")

# Separate historical production data into training and testing periods
prophet_train_df = well_df[well_df["ds"] <= split_date].copy()
prophet_test_df = well_df[well_df["ds"] > split_date].copy()

# Display the training and testing dataset sizes
print("\nProphet training records:", len(prophet_train_df))
print("Prophet testing records:", len(prophet_test_df))

# Display the date range of the training dataset
print("\nTraining date range:")
print(prophet_train_df["ds"].min(), "to", prophet_train_df["ds"].max())

# Display the date range of the testing dataset
print("\nTesting date range:")
print(prophet_test_df["ds"].min(), "to", prophet_test_df["ds"].max())

# Initialize the Prophet forecasting model
prophet_model = Prophet()

# Train the Prophet model using training data only
prophet_model.fit(prophet_train_df)

# Generate forecasts for the dates in the testing dataset
forecast = prophet_model.predict(prophet_test_df[["ds"]])

# Display the forecasted oil production values
print("\nProphet test predictions:")
print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]])

# Combine actual oil production values with Prophet predictions
prophet_evaluation_df = prophet_test_df.merge(
    forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]],
    on="ds",
    how="inner"
)
# Export Prophet predictions
from pathlib import Path

prophet_results = pd.DataFrame({
    "DATEPRD": prophet_evaluation_df["ds"],
    "WELL_BORE_CODE": "NO 15/9-F-12 H",
    "Actual_Oil": prophet_evaluation_df["y"],
    "Predicted_Oil": prophet_evaluation_df["yhat"],
    "Lower_Bound": prophet_evaluation_df["yhat_lower"],
    "Upper_Bound": prophet_evaluation_df["yhat_upper"]
})

output_path = Path("results/forecasting/tables/prophet_predictions.csv")
prophet_results.to_csv(output_path, index=False)

print("\nProphet predictions exported successfully.")
print(prophet_results.head())

# Display actual and predicted oil production values for comparison
print("\nActual vs Prophet predicted oil production:")
print(prophet_evaluation_df.head(10))

# Display the dimensions of the evaluation dataset
print("\nEvaluation dataset shape:", prophet_evaluation_df.shape)

# Extract actual and predicted oil production values
y_actual = prophet_evaluation_df["y"]
y_predicted = prophet_evaluation_df["yhat"]

# Calculate Mean Absolute Error
prophet_mae = mean_absolute_error(y_actual, y_predicted)

# Calculate Root Mean Squared Error
prophet_rmse = mean_squared_error(y_actual, y_predicted) ** 0.5

# Calculate R-squared
prophet_r2 = r2_score(y_actual, y_predicted)

# Display Prophet evaluation metrics
print("\nProphet Model Evaluation Metrics:")
print("MAE:", prophet_mae)
print("RMSE:", prophet_rmse)
print("R-squared:", prophet_r2)

# Plot and save the forecast results
fig1 = prophet_model.plot(forecast)

fig1.savefig(
    "results/forecasting/figures/prophet_forecast.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()