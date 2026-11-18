
# Import pandas for data manipulation
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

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

# Initialize the Prophet forecasting model
prophet_model = Prophet()

# Train the Prophet model using historical oil production data
prophet_model.fit(well_df)

# Create future dates for the next 30 calendar days
future_dates = prophet_model.make_future_dataframe(
    periods=30,
    freq="D"
)

# Display the last 10 dates in the forecasting dataset
print("\nFuture forecasting dates:")
print(future_dates.tail(10))

# Generate oil production forecasts using the trained Prophet model
forecast = prophet_model.predict(future_dates)

# Display the forecasted production values
print("\nForecast results:")
print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(30))

# Plot historical oil production and future forecasts
fig1 = prophet_model.plot(forecast)
plt.show()