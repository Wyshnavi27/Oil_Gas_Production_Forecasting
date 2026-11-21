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