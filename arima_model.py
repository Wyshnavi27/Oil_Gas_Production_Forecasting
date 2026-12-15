# Import libraries required for ARIMA data preparation
import pandas as pd
from patsy import missing
import matplotlib.pyplot as plt
# Import the Augmented Dickey-Fuller test for stationarity analysis
from statsmodels.tsa.stattools import adfuller
# Import ACF and PACF plotting functions for ARIMA parameter identification
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
# Import the ARIMA model for time-series forecasting
from statsmodels.tsa.arima.model import ARIMA
# Import the Ljung-Box test for residual autocorrelation diagnostics
from statsmodels.stats.diagnostic import acorr_ljungbox
# Import evaluation metrics for measuring forecasting performance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the cleaned oil and gas production dataset
arima_df = pd.read_csv("data/processed/volve_cleaned_production.csv")

# Convert the production date column into datetime format
arima_df["DATEPRD"] = pd.to_datetime(arima_df["DATEPRD"])

# Select the production data for well F12
arima_well_df = arima_df[
    arima_df["WELL_BORE_CODE"] == "NO 15/9-F-12 H"
][["DATEPRD", "BORE_OIL_VOL"]].copy()

# Sort the selected well's production records chronologically
arima_well_df = arima_well_df.sort_values("DATEPRD")

# Display the selected well's time-series data
print("ARIMA dataset:")
print(arima_well_df.head(10))

# Display the dataset shape
print("\nDataset shape:", arima_well_df.shape)

# Display the start and end dates
print("\nStart date:", arima_well_df["DATEPRD"].min())
print("End date:", arima_well_df["DATEPRD"].max())

# Calculate the number of days between consecutive production records
arima_well_df["DATE_GAP"] = arima_well_df["DATEPRD"].diff().dt.days

# Display the distribution of date intervals
print("\nDistribution of date intervals:")
print(arima_well_df["DATE_GAP"].value_counts().sort_index())

# Identify intervals where the gap is greater than one day
date_gaps = arima_well_df[arima_well_df["DATE_GAP"] > 1]

# Display records containing date gaps
print("\nDate gaps greater than one day:")
print(date_gaps[["DATEPRD", "DATE_GAP"]])

# Count the number of irregular intervals
print("\nNumber of irregular intervals:", len(date_gaps))

# Create a continuous daily date range covering the entire production period
daily_date_range = pd.date_range(
    start=arima_well_df["DATEPRD"].min(),
    end=arima_well_df["DATEPRD"].max(),
    freq="D",
)

# Identify dates missing from the original production dataset
missing_dates = daily_date_range.difference(arima_well_df["DATEPRD"])

# Display the number of missing calendar dates
print("Number of missing calendar dates:", len(missing_dates))

# Display the first few missing dates
print("\nMissing dates:")
print(missing_dates[:20]
)

# Set the production date as the index for time-series analysis
arima_daily_df = arima_well_df.set_index("DATEPRD")

# Create a continuous daily index while preserving missing production values
arima_daily_df=arima_daily_df.reindex(daily_date_range)

# Display the first few rows of the daily time series
print("Daily production data:")
print(arima_daily_df.head(10))

# Display the dataset shape
print("\nDaily dataset shape:", arima_daily_df.shape)

# Count missing production values introduced by reindexing
print("\nMissing oil production values:", arima_daily_df["BORE_OIL_VOL"].isna().sum())

# Visualize daily oil production over time to investigate stationarity
plt.figure(figsize=(14, 6))

plt.plot(
    arima_daily_df.index,
    arima_daily_df["BORE_OIL_VOL"],
    label="Oil Production",
    color="blue"
)

plt.title("Daily Oil Production Over Time - Well F12")
plt.xlabel("Date")
plt.ylabel("Oil Production (Barrels)")
plt.legend()
plt.grid(True)

plt.show()

# Prepare oil production values for the ADF stationarity test
adf_test_series = arima_daily_df["BORE_OIL_VOL"].dropna()

# Display the number of observations available for the ADF test
print("ADF test observations:", len(adf_test_series))

# Display the number of missing values remaining in the test series
print("Missing values in ADF test series:", adf_test_series.isna().sum())

# Perform the Augmented Dickey-Fuller test on oil production
adf_result = adfuller(adf_test_series)

# Display the ADF test statistic
print("ADF Statistic:", adf_result[0])

# Display the p-value
print("p-value:", adf_result[1])

# Apply first-order differencing to investigate stationarity
arima_first_diff = adf_test_series.diff().dropna()

# Display the first few values of the differenced oil production series
print(arima_first_diff.head(10))

# Visualize first-order differenced oil production
plt.figure(figsize=(14, 6))

plt.plot(
    arima_first_diff.index,
    arima_first_diff,
    label="First-Order Differenced Oil Production",
    color="green"
)

plt.title("First-Order Differenced Oil Production - Well F12")
plt.xlabel("Date")
plt.ylabel("Change in Oil Production")
plt.legend()
plt.grid(True)

plt.show()

# Perform the ADF test on first-order differenced oil production
adf_diff_result = adfuller(arima_first_diff)

# Display the ADF test results
print("ADF Statistic after differencing:", adf_diff_result[0])
print("p-value after differencing:", adf_diff_result[1])

# Create ACF and PACF plots to identify potential ARIMA parameters
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Plot the Autocorrelation Function (ACF)
plot_acf(arima_first_diff, lags=40, ax=axes[0])

# Plot the Partial Autocorrelation Function (PACF)
plot_pacf(arima_first_diff, lags=40, ax=axes[1], method="ywm")

# Add titles to both plots
axes[0].set_title("ACF Plot - First-Order Differenced Oil Production")
axes[1].set_title("PACF Plot - First-Order Differenced Oil Production")

plt.tight_layout()
plt.show()

# Prepare the original oil production series for ARIMA modeling
arima_oil_series = arima_daily_df["BORE_OIL_VOL"]

# Inspect the original oil production series before ARIMA modeling
print(arima_oil_series.head())
print("\nNumber of observations:", len(arima_oil_series))
print("Missing values:", arima_oil_series.isna().sum())

# Create the first ARIMA model with p=1, d=1, and q=1
arima_model_111 = ARIMA(arima_oil_series, order=(1, 1, 1))

# Fit the ARIMA model to estimate its parameters
arima_fitted_111 = arima_model_111.fit()
# Display the statistical summary of the fitted ARIMA model
print(arima_fitted_111.summary())


# Extract the residuals from the fitted ARIMA(1,1,1) model
arima_residuals_111 = arima_fitted_111.resid

# Display the first five residuals to inspect their values
print("First five ARIMA residuals:")
print(arima_residuals_111.head())

# Check the total number of residuals and missing values
print("Number of residuals:", len(arima_residuals_111))
print("Missing residuals:", arima_residuals_111.isna().sum())


# Plot ARIMA model residuals over time to inspect error patterns
plt.figure(figsize=(14, 6))

plt.plot(arima_residuals_111, label="ARIMA Residuals")
plt.axhline(y=0, color="red", linestyle="--", label="Zero Error Line")

plt.title("ARIMA(1,1,1) Residuals Over Time")
plt.xlabel("Date")
plt.ylabel("Residuals (Oil Production Units)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# Plot the distribution of ARIMA model residuals
plt.figure(figsize=(10, 6))

plt.hist(arima_residuals_111.dropna(), bins=50, edgecolor="black")

plt.title("Distribution of ARIMA(1,1,1) Residuals")
plt.xlabel("Residuals")
plt.ylabel("Frequency")

plt.axvline(x=0, color="red", linestyle="--", label="Zero Residual")
plt.legend()
plt.grid(axis="y")

plt.tight_layout()
plt.show()

# Remove missing residuals before performing the Ljung-Box test
arima_residuals_clean = arima_residuals_111.dropna()

# Perform the Ljung-Box test at multiple lags
ljung_box_results = acorr_ljungbox(
    arima_residuals_clean,
    lags=[10, 20, 30],
    model_df=2,
    return_df=True
)

# Display the Ljung-Box test results
print("Ljung-Box Test Results:")
print(ljung_box_results)

# Create a figure and axes for the residual autocorrelation plot
fig, ax = plt.subplots(figsize=(12, 6))

# Plot the residual autocorrelation using the explicitly assigned axes
plot_acf(arima_residuals_clean, lags=40, alpha=0.05, ax=ax)

# Add title and adjust layout
ax.set_title("Residual ACF - ARIMA(1,1,1)")
plt.tight_layout()

# Display the plot
plt.show()

# Create the second ARIMA model with p=2, d=1, and q=1
arima_model_211 = ARIMA(arima_oil_series, order=(2, 1, 1))

# Fit the ARIMA(2,1,1) model to estimate its parameters
arima_fitted_211 = arima_model_211.fit()

# Display the statistical summary of the fitted ARIMA(2,1,1) model
print(arima_fitted_211.summary())

# Create the third ARIMA model with p=1, d=1, and q=2
arima_model_112 = ARIMA(arima_oil_series, order=(1, 1, 2))

# Fit the ARIMA(1,1,2) model to estimate its parameters
arima_fitted_112 = arima_model_112.fit()

# Display the statistical summary of the fitted ARIMA(1,1,2) model
print(arima_fitted_112.summary())

# Create a comparison table for the three fitted ARIMA models
arima_model_comparison = pd.DataFrame({
    "Model": ["ARIMA(1,1,1)", "ARIMA(2,1,1)", "ARIMA(1,1,2)"],
    "AIC": [arima_fitted_111.aic, arima_fitted_211.aic, arima_fitted_112.aic],
    "BIC": [arima_fitted_111.bic, arima_fitted_211.bic, arima_fitted_112.bic],
    "Log Likelihood": [arima_fitted_111.llf, arima_fitted_211.llf, arima_fitted_112.llf]
})

# Sort the models from lowest to highest AIC
arima_model_comparison = arima_model_comparison.sort_values(by="AIC")

# Display the comparison table
print(arima_model_comparison)

# Calculate the index position representing 80% of the time-series observations
arima_split_index = int(len(arima_oil_series) * 0.80)

# Split the time series chronologically into training and testing sets
arima_train = arima_oil_series.iloc[:arima_split_index]
arima_test = arima_oil_series.iloc[arima_split_index:]

# Display the training and testing date ranges
print("Training period:", arima_train.index.min(), "to", arima_train.index.max())
print("Testing period:", arima_test.index.min(), "to", arima_test.index.max())

# Display the number of observations in each dataset
print("Training observations:", len(arima_train))
print("Testing observations:", len(arima_test))

# Create the ARIMA(1,1,1) model using only the training data
arima_train_model = ARIMA(arima_train, order=(1, 1, 1))

# Fit the model to estimate parameters using the training data
arima_train_fitted = arima_train_model.fit()

# Display the fitted model summary
print(arima_train_fitted.summary())

# Generate forecasts for the entire testing period using the trained ARIMA model
arima_forecast_result = arima_train_fitted.get_forecast(steps=len(arima_test))

# Extract the predicted oil production values
arima_forecast = arima_forecast_result.predicted_mean

# Display the first few forecast values
print(arima_forecast.head())

# Display the total number of forecasted observations
print("Number of forecasts:", len(arima_forecast))

# Combine actual and predicted oil production values for comparison
arima_results_df = pd.DataFrame({
    "Actual_Oil_Production": arima_test,
    "Predicted_Oil_Production": arima_forecast
})

# Export ARIMA(1,1,1) predictions
arima_export_df = pd.DataFrame({
    "DATEPRD": arima_results_df.index,
    "WELL_BORE_CODE": "NO 15/9-F-12 H",
    "Actual_Oil": arima_results_df["Actual_Oil_Production"].values,
    "Predicted_Oil": arima_results_df["Predicted_Oil_Production"].values
})

arima_export_df.to_csv(
    "results/forecasting/tables/arima_predictions.csv",
    index=False
)

print("\nARIMA predictions exported successfully.")
print(arima_export_df.head())

# Display the first five actual and predicted values
print(arima_results_df.head())

# Display the shape of the comparison dataset
print("Comparison dataset shape:", arima_results_df.shape)

# Check for missing values in the comparison dataset
print("\nMissing values:")
print(arima_results_df.isnull().sum())

# Count missing actual and predicted production values
print("Missing actual values:",
      arima_results_df["Actual_Oil_Production"].isna().sum())

print("Missing predicted values:",
      arima_results_df["Predicted_Oil_Production"].isna().sum())

# Count actual zero-production observations
print("Actual zero-production days:",
      (arima_results_df["Actual_Oil_Production"] == 0).sum())

# Calculate Mean Absolute Error
arima_mae = mean_absolute_error(
    arima_results_df["Actual_Oil_Production"],
    arima_results_df["Predicted_Oil_Production"]
)

# Calculate Root Mean Squared Error
arima_rmse = mean_squared_error(
    arima_results_df["Actual_Oil_Production"],
    arima_results_df["Predicted_Oil_Production"]
) ** 0.5

# Calculate R-squared score
arima_r2 = r2_score(
    arima_results_df["Actual_Oil_Production"],
    arima_results_df["Predicted_Oil_Production"]
)

# Display the forecasting evaluation metrics
print("ARIMA MAE:", arima_mae)
print("ARIMA RMSE:", arima_rmse)
print("ARIMA R-squared:", arima_r2)

# Plot actual and predicted oil production over the testing period
plt.figure(figsize=(15, 6))

# Plot actual oil production values
plt.plot(
    arima_results_df.index,
    arima_results_df["Actual_Oil_Production"],
    label="Actual Oil Production",
    color="blue",
    alpha=0.7
)

# Plot ARIMA forecast values
plt.plot(
    arima_results_df.index,
    arima_results_df["Predicted_Oil_Production"],
    label="ARIMA Forecast",
    color="red",
    linewidth=2
)

# Add chart title and axis labels
plt.title("ARIMA(1,1,1): Actual vs Predicted Oil Production")
plt.xlabel("Date")
plt.ylabel("Oil Production")

# Display legend and grid
plt.legend()
plt.grid(True)

# Adjust layout and save the chart
plt.tight_layout()

plt.savefig(
    "results/forecasting/figures/arima_actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

# Display the chart
plt.show()

# Create the ARIMA(2,1,1) model using only the training data
arima_train_model_211 = ARIMA(arima_train, order=(2, 1, 1))

# Fit the model using the training data
arima_train_fitted_211 = arima_train_model_211.fit()

# Display the fitted model summary
print(arima_train_fitted_211.summary())

# Generate forecasts for the testing period using the fitted ARIMA(2,1,1) model
arima_forecast_result_211 = arima_train_fitted_211.get_forecast(
    steps=len(arima_test)
)

# Extract the predicted oil production values
arima_forecast_211 = arima_forecast_result_211.predicted_mean

# Display the first five forecast values
print("\nFirst five ARIMA(2,1,1) forecast values:")
print(arima_forecast_211.head())

# Display the total number of forecasted observations
print("\nTotal number of forecasts:")
print(len(arima_forecast_211))

print("\nARIMA(2,1,1) forecasting completed successfully.")

# Combine actual and predicted oil production values for ARIMA(2,1,1)
arima_results_df_211 = pd.DataFrame({
    "Actual_Oil_Production": arima_test,
    "Predicted_Oil_Production": arima_forecast_211
})

# Display the first five actual and predicted values
print("\nFirst five actual vs predicted values:")
print(arima_results_df_211.head())

# Display the comparison dataset shape
print("\nComparison dataset shape:")
print(arima_results_df_211.shape)

# Check for missing values
print("\nMissing values:")
print(arima_results_df_211.isnull().sum())

# Calculate Mean Absolute Error
arima_mae_211 = mean_absolute_error(
    arima_results_df_211["Actual_Oil_Production"],
    arima_results_df_211["Predicted_Oil_Production"]
)

# Calculate Root Mean Squared Error
arima_rmse_211 = mean_squared_error(
    arima_results_df_211["Actual_Oil_Production"],
    arima_results_df_211["Predicted_Oil_Production"]
) ** 0.5

# Calculate R-squared score
arima_r2_211 = r2_score(
    arima_results_df_211["Actual_Oil_Production"],
    arima_results_df_211["Predicted_Oil_Production"]
)

# Display ARIMA(2,1,1) evaluation results
print("\nARIMA(2,1,1) Evaluation Results:")
print("--------------------------------")
print("MAE:", arima_mae_211)
print("RMSE:", arima_rmse_211)
print("R-squared:", arima_r2_211)

# Create the ARIMA(1,1,2) model using only the training data
arima_train_model_112 = ARIMA(arima_train, order=(1, 1, 2))

# Fit the model using the training data
arima_train_fitted_112 = arima_train_model_112.fit()

# Display the fitted model summary
print("\nARIMA(1,1,2) Training Model Summary:")
print(arima_train_fitted_112.summary())

# Generate forecasts for the testing period
arima_forecast_result_112 = arima_train_fitted_112.get_forecast(
    steps=len(arima_test)
)

# Extract predicted oil production values
arima_forecast_112 = arima_forecast_result_112.predicted_mean

# Display the first five forecast values
print("\nFirst five ARIMA(1,1,2) forecast values:")
print(arima_forecast_112.head())

# Display the total number of forecasts
print("\nTotal number of forecasts:")
print(len(arima_forecast_112))

# Combine actual and predicted oil production values for ARIMA(1,1,2)
arima_results_df_112 = pd.DataFrame({
    "Actual_Oil_Production": arima_test,
    "Predicted_Oil_Production": arima_forecast_112
})

# Display the first five actual and predicted values
print("\nFirst five actual vs predicted values:")
print(arima_results_df_112.head())

# Display the comparison dataset shape
print("\nComparison dataset shape:")
print(arima_results_df_112.shape)

# Check for missing values
print("\nMissing values:")
print(arima_results_df_112.isnull().sum())

# Calculate Mean Absolute Error
arima_mae_112 = mean_absolute_error(
    arima_results_df_112["Actual_Oil_Production"],
    arima_results_df_112["Predicted_Oil_Production"]
)

# Calculate Root Mean Squared Error
arima_rmse_112 = mean_squared_error(
    arima_results_df_112["Actual_Oil_Production"],
    arima_results_df_112["Predicted_Oil_Production"]
) ** 0.5

# Calculate R-squared score
arima_r2_112 = r2_score(
    arima_results_df_112["Actual_Oil_Production"],
    arima_results_df_112["Predicted_Oil_Production"]
)

# Display ARIMA(1,1,2) evaluation results
print("\nARIMA(1,1,2) Evaluation Results:")
print("--------------------------------")
print("MAE:", arima_mae_112)
print("RMSE:", arima_rmse_112)
print("R-squared:", arima_r2_112)

# Create a final comparison table of all three ARIMA models
arima_final_comparison = pd.DataFrame({
    "Model": ["ARIMA(1,1,1)", "ARIMA(2,1,1)", "ARIMA(1,1,2)"],
    "MAE": [arima_mae, arima_mae_211, arima_mae_112],
    "RMSE": [arima_rmse, arima_rmse_211, arima_rmse_112],
    "R2": [arima_r2, arima_r2_211, arima_r2_112]
})

# Sort models by MAE, from lowest to highest
arima_final_comparison = arima_final_comparison.sort_values(by="MAE")

# Display the final comparison results
print("\nFinal ARIMA Model Comparison:")
print("--------------------------------")
print(arima_final_comparison.to_string(index=False))

# Export final ARIMA model comparison results
arima_final_comparison.to_csv(
    "results/forecasting/tables/arima_model_comparison.csv",
    index=False
)

print("\nARIMA model comparison exported successfully.")
