from xml.etree.ElementInclude import include

import pandas as pd
from pathlib import Path
import numpy as np
import os
from PIL import features

file_path = Path("data/raw/Volve production data.xlsx")
df = pd.read_excel(file_path)

print(df.head())
print("Data set shape:", df.shape)

# Create a separate working  copy for data cleaning

cleaning_df=df.copy()
print("Working dataset shape:",cleaning_df.shape)

#Filter only operational wells with production records

production_df=cleaning_df[
    ( cleaning_df["WELL_TYPE"]=="OP") &
    (cleaning_df["FLOW_KIND"]=="production")
].copy()

print("Operational  dataset shape:",production_df.shape)

#Calculate the numbers of missing values in each column

missing_values = production_df.isnull().sum()
print("Missing values in operational production data set:")
print(missing_values[missing_values > 0])

# Calculate the percentage of missing values in each column
missing_percentage = (production_df.isnull().sum() / len(production_df)) * 100

# Display missing-value percentages in descending order
print("Missing value percentages:")
print(missing_percentage[missing_percentage > 0].sort_values(ascending=False))


# Identify downhole measurement columns
downhole_columns = [
    "AVG_DOWNHOLE_PRESSURE",
    "AVG_DOWNHOLE_TEMPERATURE",
    "AVG_DP_TUBING"
]

# Count how many downhole measurements are missing in each record
downhole_missing_pattern = (
    production_df[downhole_columns]
    .isnull()
    .sum(axis=1)
    .value_counts()
    .reindex([0, 1, 2, 3], fill_value=0)
    .sort_index()
)

# Display the missing-value pattern
print("Downhole missing-value pattern:")
print(downhole_missing_pattern)


#Select the records where all downhole measurements are missing
downhole_missing_records = production_df[
    production_df[downhole_columns].isnull().all(axis=1)
]


#Examine the operating hours of these records
print("Operating hours of the records with missing downhole measurements:")
print(downhole_missing_records["ON_STREAM_HRS"].describe())

#Count the records with zero and positive operating hours
print("Operating hours category counts:")
print(
    downhole_missing_records["ON_STREAM_HRS"].gt(0).value_counts()
)

# Examine oil production in records with missing downhole measurements
print("Oil production statistics:")
print(downhole_missing_records["BORE_OIL_VOL"].describe())

# Count records with zero and positive oil production
print("Oil production category counts:")
print(
    downhole_missing_records["BORE_OIL_VOL"]
    .gt(0)
    .value_counts()
)


# Identify records with missing annulus pressure
annulus_missing_records = production_df[
    production_df["AVG_ANNULUS_PRESS"].isnull()
]

# Count missing annulus pressure records for each well
print("Missing annulus pressure records by well:")
print(
    annulus_missing_records["WELL_BORE_CODE"]
    .value_counts()
)

# Examine the date range of missing annulus pressure records
print("Missing annulus pressure date range:")

print(
    annulus_missing_records.groupby("WELL_BORE_CODE")["DATEPRD"]
    .agg(["min", "max", "count"])
)

# Identify records with missing choke-size measurements
choke_missing_records = production_df[
    production_df["AVG_CHOKE_SIZE_P"].isnull()
]

# Count missing choke-size records for each well
print("Missing choke-size records by well:")
print(
    choke_missing_records["WELL_BORE_CODE"]
    .value_counts()
)


# Examine the date range of missing choke-size records
print("Missing choke-size date range:")

print(
    choke_missing_records.groupby("WELL_BORE_CODE")["DATEPRD"]
    .agg(["min", "max", "count"])
)

# Identify records with missing wellhead temperature
wht_missing_records = production_df[
    production_df["AVG_WHT_P"].isnull()
]

# Count missing wellhead temperature records for each well
print("Missing wellhead temperature records by well:")
print(
    wht_missing_records["WELL_BORE_CODE"]
    .value_counts()
)

# Examine the date range of missing wellhead temperature records
print("Missing wellhead temperature date range:")

print(
    wht_missing_records.groupby("WELL_BORE_CODE")["DATEPRD"]
    .agg(["min", "max", "count"])
)

# Identify records with missing wellhead pressure
whp_missing_records = production_df[
    production_df["AVG_WHP_P"].isnull()
]

# Count missing wellhead pressure records for each well
print("Missing wellhead pressure records by well:")
print(
    whp_missing_records["WELL_BORE_CODE"]
    .value_counts()
)

# Examine the date range of missing wellhead pressure records
print("Missing wellhead pressure date range:")

print(
    whp_missing_records.groupby("WELL_BORE_CODE")["DATEPRD"]
    .agg(["min", "max", "count"])
)

# Identify records with missing differential pressure across the choke
dp_choke_missing_records = production_df[
    production_df["DP_CHOKE_SIZE"].isnull()
]

# Count missing DP choke measurements for each well
print("Missing DP choke measurements by well:")
print(
    dp_choke_missing_records["WELL_BORE_CODE"]
    .value_counts()
)

# Create a summary of missing values in the operational production dataset
missing_summary = pd.DataFrame({
    "Missing_Count": production_df.isnull().sum(),
    "Missing_Percentage": (
        production_df.isnull().sum() / len(production_df)
    ) * 100
})

# Keep only columns containing missing values
missing_summary = missing_summary[
    missing_summary["Missing_Count"] > 0
]

# Sort columns by missing percentage in descending order
missing_summary = missing_summary.sort_values(
    by="Missing_Percentage",
    ascending=False
)

# Display the missing-value summary
print("Final Missing Value Summary:")
print(missing_summary)

# Count completely duplicated records in the operational production dataset
duplicate_count = production_df.duplicated().sum()

# Display the number of duplicate records
print("Number of duplicate records:", duplicate_count)

# Identify duplicate combinations of well and production date
duplicate_well_dates = production_df.duplicated(
    subset=["WELL_BORE_CODE", "DATEPRD"]
)

# Count duplicate well-date combinations
print(
    "Duplicate well-date records:",
    duplicate_well_dates.sum()
)

# Count negative oil production records
negative_oil_count = (
    production_df["BORE_OIL_VOL"] < 0
).sum()

# Display the number of negative oil production records
print("Negative oil production records:", negative_oil_count)

# Count negative gas production records
negative_gas_count = (
    production_df["BORE_GAS_VOL"] < 0
).sum()

# Display the number of negative gas production records
print("Negative gas production records:", negative_gas_count)

# Count negative water production records
negative_water_count = (
    production_df["BORE_WAT_VOL"] < 0
).sum()

# Display the number of negative water production records
print("Negative water production records:", negative_water_count)

# Select records with negative water production
negative_water_records = production_df[
    production_df["BORE_WAT_VOL"] < 0
]

# Display relevant information about negative water production records
print("Records with negative water production:")
print(
    negative_water_records[
        [
            "DATEPRD",
            "WELL_BORE_CODE",
            "ON_STREAM_HRS",
            "BORE_OIL_VOL",
            "BORE_GAS_VOL",
            "BORE_WAT_VOL"
        ]
    ]
)

# Display operating conditions for negative water production records
print(
    negative_water_records[
        [
            "DATEPRD",
            "WELL_BORE_CODE",
            "ON_STREAM_HRS",
            "BORE_OIL_VOL",
            "BORE_WAT_VOL"
        ]
    ].to_string(index=False)
)

# Count records with zero oil production
zero_oil_count = (
    production_df["BORE_OIL_VOL"] == 0
).sum()

# Display the number of zero oil production records
print("Zero oil production records:", zero_oil_count)

# Select records with zero oil production
zero_oil_records = production_df[
    production_df["BORE_OIL_VOL"] == 0
]

# Count zero oil production records with positive operating hours
print("Zero oil records with positive operating hours:")
print(
    zero_oil_records["ON_STREAM_HRS"]
    .gt(0)
    .value_counts()
)

# Count zero oil production records with zero operating hours
print("Zero oil records with zero operating hours:")
print(
    (zero_oil_records["ON_STREAM_HRS"] == 0).sum()
)

# Select zero oil production records with positive operating hours
zero_oil_operating_records = zero_oil_records[
    zero_oil_records["ON_STREAM_HRS"] > 0
]

# Display relevant operating and production measurements
print("Zero oil production with positive operating hours:")

print(
    zero_oil_operating_records[
        [
            "DATEPRD",
            "WELL_BORE_CODE",
            "ON_STREAM_HRS",
            "BORE_OIL_VOL",
            "BORE_GAS_VOL",
            "BORE_WAT_VOL"
        ]
    ].to_string(index=False)
)

# Select records with zero gas production
zero_gas_records = production_df[
    production_df["BORE_GAS_VOL"] == 0
]

# Count zero gas production records
print("Total zero gas production records:", len(zero_gas_records))

# Check whether these records have positive operating hours
print("\nOperating hours distribution:")

print(
    zero_gas_records["ON_STREAM_HRS"].gt(0).value_counts()
)

# Select zero gas production records with positive operating hours
zero_gas_operating_records = zero_gas_records[
    zero_gas_records["ON_STREAM_HRS"] > 0
]

# Display relevant operating and production measurements
print("Zero gas production with positive operating hours:")

print(
    zero_gas_operating_records[
        [
            "DATEPRD",
            "WELL_BORE_CODE",
            "ON_STREAM_HRS",
            "BORE_OIL_VOL",
            "BORE_GAS_VOL",
            "BORE_WAT_VOL"
        ]
    ].to_string(index=False)
)

# Select records with zero water production
zero_water_records = production_df[
    production_df["BORE_WAT_VOL"] == 0
]

# Count zero water production records
print("Total zero water production records:", len(zero_water_records))

# Check whether these records have positive operating hours
print("\nOperating hours distribution:")

print(
    zero_water_records["ON_STREAM_HRS"].gt(0).value_counts()
)

# Select zero water production records with positive operating hours
zero_water_operating_records = zero_water_records[
    zero_water_records["ON_STREAM_HRS"] > 0
]

# Display relevant operating and production measurements
print("Zero water production with positive operating hours:")

print(
    zero_water_operating_records[
        [
            "DATEPRD",
            "WELL_BORE_CODE",
            "ON_STREAM_HRS",
            "BORE_OIL_VOL",
            "BORE_GAS_VOL",
            "BORE_WAT_VOL"
        ]
    ].head(20).to_string(index=False)
)

# Display the total number of records
print(
    "\nTotal records with zero water and positive operating hours:",
    len(zero_water_operating_records)
)

# Count zero-water records with positive operating hours for each well
zero_water_well_counts = (
    zero_water_operating_records["WELL_BORE_CODE"]
    .value_counts()
)

# Display the number of records for each well
print("Zero water production records by well:")

print(zero_water_well_counts)


# Count all records with positive operating hours for each well
operating_records_by_well = (
    production_df[production_df["ON_STREAM_HRS"] > 0]
    ["WELL_BORE_CODE"]
    .value_counts()
)

# Combine total operating records and zero-water records by well
water_zero_comparison = pd.DataFrame({
    "Total_Operating_Records": operating_records_by_well,
    "Zero_Water_Records": zero_water_well_counts
})

# Replace missing zero-water counts with zero
water_zero_comparison["Zero_Water_Records"] = (
    water_zero_comparison["Zero_Water_Records"].fillna(0)
)

# Calculate the percentage of zero-water records for each well
water_zero_comparison["Zero_Water_Percentage"] = (
    water_zero_comparison["Zero_Water_Records"] /
    water_zero_comparison["Total_Operating_Records"]
) * 100

# Display the comparison
print("Well-wise zero water production analysis:")

print(water_zero_comparison.sort_values(
    by="Zero_Water_Percentage",
    ascending=False
))

# Count records where oil, gas, and water production are all zero
all_zero_production = production_df[
    (production_df["BORE_OIL_VOL"] == 0) &
    (production_df["BORE_GAS_VOL"] == 0) &
    (production_df["BORE_WAT_VOL"] == 0)
]

# Display the total number of records
print(
    "Records with zero oil, gas, and water production:",
    len(all_zero_production)
)

# Identify records with negative operating hours
negative_operating_hours = production_df[
    production_df["ON_STREAM_HRS"] < 0
]

# Identify records with more than 24 operating hours
excess_operating_hours = production_df[
    production_df["ON_STREAM_HRS"] > 24
]

# Display the number of questionable records
print("Records with negative operating hours:",
      len(negative_operating_hours))

print("Records with more than 24 operating hours:",
      len(excess_operating_hours))

# Display records with more than 24 operating hours
print("Records with more than 24 operating hours:")

print(
    excess_operating_hours[
        [
            "DATEPRD",
            "WELL_BORE_CODE",
            "ON_STREAM_HRS",
            "BORE_OIL_VOL",
            "BORE_GAS_VOL",
            "BORE_WAT_VOL"
        ]
    ].to_string(index=False)
)

#Select numerical columns from production dataset
numeric_df = production_df.select_dtypes(include="number")
infinite_values = numeric_df.isin([float("inf"),float("-inf")])
infinite_counts = infinite_values.sum()

# Display columns containing infinite values
print("Infinite values in numerical columns:")
print(infinite_counts[infinite_counts > 0])

# Display the total number of infinite values
print("Total infinite values:", infinite_counts.sum())

# Display the data types of all columns
print("Data types of all columns:")
print(production_df.dtypes)


# Display the earliest and latest production dates
print("Minimum production date:", production_df["DATEPRD"].min())
print("Maximum production date:", production_df["DATEPRD"].max())

# Check whether production dates are in chronological order
print("Dates are in chronological order:", production_df["DATEPRD"].is_monotonic_increasing)


# Identify records where the current date is earlier than the previous date
date_order_issues = production_df["DATEPRD"] < production_df["DATEPRD"].shift(1)

# Display records that are not in chronological order
print("Records with date-order issues:")
print(production_df.loc[date_order_issues, ["DATEPRD", "WELL_BORE_CODE"]])

# Count the number of date-order issues
print("Total date-order issues:", date_order_issues.sum())

# Display surrounding records for each date-order issue
for index in production_df.index[date_order_issues]:

    print(f"\nRecords surrounding row {index}:")

    # Display two previous and two following records
    print(production_df.loc[index-2:index+2,
          ["DATEPRD", "WELL_BORE_CODE", "BORE_OIL_VOL"]])

# Check whether dates are in chronological order within each well
well_date_order = production_df.groupby("WELL_BORE_CODE")["DATEPRD"].agg(
    lambda dates: dates.is_monotonic_increasing
)

# Display chronological order status for each well
print("Chronological order within each well:")
print(well_date_order)

# Identify wells with date-order issues
print("\nWells with date-order issues:")
print(well_date_order[well_date_order == False])

# Check for duplicate combinations of well name and production date
duplicate_well_dates = production_df.duplicated(
    subset=["WELL_BORE_CODE", "DATEPRD"]
)

# Display duplicate well-date records
print("Duplicate well-date records:")
print(production_df.loc[
    duplicate_well_dates,
    ["DATEPRD", "WELL_BORE_CODE", "BORE_OIL_VOL"]
].to_string())

# Count duplicate well-date records
print("Total duplicate well-date records:", duplicate_well_dates.sum())

# Sort production records by well and date for continuity analysis
date_check_df = production_df.sort_values(
    ["WELL_BORE_CODE", "DATEPRD"]
).copy()

# Identify the previous production date within each well
date_check_df["PREVIOUS_DATE"] = date_check_df.groupby(
    "WELL_BORE_CODE"
)["DATEPRD"].shift(1)

# Calculate the number of days between consecutive records
date_check_df["GAP_DAYS"] = (
    date_check_df["DATEPRD"] - date_check_df["PREVIOUS_DATE"]
).dt.days

# Identify gaps greater than one day
date_gaps = date_check_df[date_check_df["GAP_DAYS"] > 1]

# Display records containing date gaps
print("Production date gaps:")
print(date_gaps[
    ["WELL_BORE_CODE", "PREVIOUS_DATE", "DATEPRD", "GAP_DAYS"]
].to_string(index=False))

# Display the total number of date gaps
print("Total date gaps:", len(date_gaps))

# Summarize date gaps for each well
gap_summary = date_gaps.groupby("WELL_BORE_CODE").agg(
    Total_Gaps=("GAP_DAYS", "count"),
    Maximum_Gap_Days=("GAP_DAYS", "max"),
    Potential_Missing_Dates=("GAP_DAYS", lambda x: (x - 1).sum())
)

# Display the date gap summary
print("Date gap summary by well:")
print(gap_summary)

# Calculate the total number of potentially missing calendar dates
print("\nTotal potentially missing calendar dates:",
      gap_summary["Potential_Missing_Dates"].sum())


# Investigate operating conditions around production date gaps
print("Operating conditions around date gaps:")

print(date_gaps[
    ["WELL_BORE_CODE", "DATEPRD", "GAP_DAYS",
     "ON_STREAM_HRS", "BORE_OIL_VOL", "BORE_GAS_VOL",
     "BORE_WAT_VOL"]
].to_string(index=False))

# Classify operating conditions on the first recorded date after each gap
gap_conditions = date_gaps.copy()

gap_conditions["Operating_Status"] = gap_conditions[
    "ON_STREAM_HRS"
].apply(
    lambda hours: "Zero operating hours" if hours == 0
    else "Positive operating hours"
)

# Count operating conditions after date gaps
print("Operating conditions after date gaps:")
print(gap_conditions["Operating_Status"].value_counts())

# Calculate percentages
print("\nPercentage distribution:")
print(gap_conditions["Operating_Status"].value_counts(normalize=True) * 100)


# Check unique categories and their record counts
print("Well bore categories:")
print(production_df["WELL_BORE_CODE"].value_counts(dropna=False))

print("\nWell type categories:")
print(production_df["WELL_TYPE"].value_counts(dropna=False))

print("\nFlow kind categories:")
print(production_df["FLOW_KIND"].value_counts(dropna=False))

# Identify negative values across numerical columns
numeric_columns = production_df.select_dtypes(include="number").columns

negative_counts = (production_df[numeric_columns] < 0).sum()

# Display columns containing negative values
print("Negative value counts by numerical column:")
print(negative_counts[negative_counts > 0])

# Create the cleaned dataset by excluding the entirely missing column
cleaned_df = production_df.drop(
    columns=["BORE_WI_VOL"]
).copy()

# Display the updated dataset dimensions
print("Cleaned dataset shape:", cleaned_df.shape)

# Display the remaining columns
print("\nRemaining columns:")
print(cleaned_df.columns.tolist())

# Replace negative water-production values with missing values
cleaned_df.loc[
    cleaned_df["BORE_WAT_VOL"] < 0,
    "BORE_WAT_VOL"
] = np.nan

# Display the number of missing water-production values
print(
    "Missing water-production values:",
    cleaned_df["BORE_WAT_VOL"].isna().sum()
)

# Save the cleaned production dataset as a CSV file
cleaned_df.to_csv(
    "data/processed/volve_cleaned_production.csv",
    index=False
)

print("Cleaned dataset saved successfully.")


#----------------------------------------------------------------------------------------------------------------------
#Feature Engineering
#----------------------------------------------------------------------------------------------------------------------


#Create a separate dataset for feature engineering
feature_df= cleaned_df.copy()

#Extract year from production date
feature_df["YEAR"]= feature_df["DATEPRD"].dt.year

#Extract month from production date
feature_df["MONTH"]= feature_df["DATEPRD"].dt.month

#Extract day of the year
feature_df["DAY_OF_YEAR"]= feature_df["DATEPRD"].dt.dayofyear

# Calculate elapsed days separately for each well
feature_df["DAYS_SINCE_START"] = (
    feature_df["DATEPRD"]
    - feature_df.groupby("WELL_BORE_CODE")["DATEPRD"].transform("min")
).dt.days

# Display the newly created features
print("Time-based features:")
print(
    feature_df[
        ["DATEPRD", "YEAR", "MONTH",
         "DAY_OF_YEAR", "DAYS_SINCE_START"]
    ].head()
)



# Sort records by well and production date
feature_df = feature_df.sort_values(
    ["WELL_BORE_CODE", "DATEPRD"]
).copy()

# Create the previous recorded oil production feature
feature_df["OIL_LAG_1"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_OIL_VOL"]
    .shift(1)
)

# Display the lag feature
print("Oil production lag feature:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_OIL_VOL", "OIL_LAG_1"]
    ].head(10)
)



# Create previous recorded gas production feature
feature_df["GAS_LAG_1"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_GAS_VOL"]
    .shift(1)
)

# Create previous recorded water production feature
feature_df["WATER_LAG_1"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_WAT_VOL"]
    .shift(1)
)

# Display all three production lag features
print("Production lag features:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_OIL_VOL", "OIL_LAG_1",
         "BORE_GAS_VOL", "GAS_LAG_1",
         "BORE_WAT_VOL", "WATER_LAG_1"]
    ].head(10).to_string(index=False)
)

# Create oil production lag features for the previous two and three observations
feature_df["OIL_LAG_2"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_OIL_VOL"]
    .shift(2)
)

feature_df["OIL_LAG_3"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_OIL_VOL"]
    .shift(3)
)

# Display oil production with three lag periods
print("Oil production lag features:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_OIL_VOL", "OIL_LAG_1",
         "OIL_LAG_2", "OIL_LAG_3"]
    ].head(10).to_string(index=False)
)

# Create gas production lag features for the previous two and three observations
feature_df["GAS_LAG_2"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_GAS_VOL"]
    .shift(2)
)

feature_df["GAS_LAG_3"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_GAS_VOL"]
    .shift(3)
)

# Create water production lag features for the previous two and three observations
feature_df["WATER_LAG_2"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_WAT_VOL"]
    .shift(2)
)

feature_df["WATER_LAG_3"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_WAT_VOL"]
    .shift(3)
)

# Display all production variables and their lag features
print("All production lag features:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_OIL_VOL", "OIL_LAG_1", "OIL_LAG_2", "OIL_LAG_3",
         "BORE_GAS_VOL", "GAS_LAG_1", "GAS_LAG_2", "GAS_LAG_3",
         "BORE_WAT_VOL", "WATER_LAG_1", "WATER_LAG_2", "WATER_LAG_3"]
    ].head(10).to_string(index=False)
)

#Calculate 3-observation rolling average of previous oil production
feature_df["OIL_ROLLING_MEAN_3"]=(
    feature_df.groupby("WELL_BORE_CODE")["BORE_OIL_VOL"].transform(lambda x: x.shift(1).rolling(window=3).mean())
)

# Display oil production with its 3-observation rolling average
print("Oil production rolling average:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_OIL_VOL", "OIL_ROLLING_MEAN_3"]
    ].head(15).to_string(index=False)
)

# Calculate the 3-observation rolling average of previous gas production
feature_df["GAS_ROLLING_MEAN_3"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_GAS_VOL"]
    .transform(lambda x: x.shift(1).rolling(window=3).mean())
)

# Display gas production with its 3-observation rolling average
print("Gas production rolling average:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_GAS_VOL", "GAS_ROLLING_MEAN_3"]
    ].head(15).to_string(index=False)
)

# Calculate the 3-observation rolling average of previous water production
feature_df["WATER_ROLLING_MEAN_3"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_WAT_VOL"]
    .transform(lambda x: x.shift(1).rolling(window=3).mean())
)

# Display water production with its 3-observation rolling average
print("Water production rolling average:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_WAT_VOL", "WATER_ROLLING_MEAN_3"]
    ].head(15).to_string(index=False)
)

#Calculate the change in oil production compared with the previous observation
feature_df["OIL_PRODUCTION_CHANGE"]=(feature_df["BORE_OIL_VOL"]-feature_df["OIL_LAG_1"])

# Display oil production changes
print("Oil production change:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_OIL_VOL", "OIL_LAG_1",
         "OIL_PRODUCTION_CHANGE"]
    ].head(15).to_string(index=False)
)

# Calculate the change in gas production compared with the previous observation
feature_df["GAS_PRODUCTION_CHANGE"] = (
    feature_df["BORE_GAS_VOL"] - feature_df["GAS_LAG_1"]
)

# Calculate the change in water production compared with the previous observation
feature_df["WATER_PRODUCTION_CHANGE"] = (
    feature_df["BORE_WAT_VOL"] - feature_df["WATER_LAG_1"]
)

# Display gas and water production changes
print("Gas and water production changes:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_GAS_VOL", "GAS_LAG_1", "GAS_PRODUCTION_CHANGE",
         "BORE_WAT_VOL", "WATER_LAG_1", "WATER_PRODUCTION_CHANGE"]
    ].head(15).to_string(index=False)
)

# Calculate oil production percentage change compared with the previous observation
feature_df["OIL_PRODUCTION_PCT_CHANGE"] = (
    feature_df["BORE_OIL_VOL"]
    .div(feature_df["OIL_LAG_1"])
    .sub(1)
    .mul(100)
)

# Replace infinite values caused by division by zero with missing values
feature_df["OIL_PRODUCTION_PCT_CHANGE"] = (
    feature_df["OIL_PRODUCTION_PCT_CHANGE"]
    .replace([np.inf, -np.inf], np.nan)
)

# Display oil production percentage changes
print("Oil production percentage change:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_OIL_VOL", "OIL_LAG_1",
         "OIL_PRODUCTION_PCT_CHANGE"]
    ].head(20).to_string(index=False)
)

# Calculate gas production percentage change
feature_df["GAS_PRODUCTION_PCT_CHANGE"] = (
    feature_df["BORE_GAS_VOL"]
    .div(feature_df["GAS_LAG_1"])
    .sub(1)
    .mul(100)
)

# Calculate water production percentage change
feature_df["WATER_PRODUCTION_PCT_CHANGE"] = (
    feature_df["BORE_WAT_VOL"]
    .div(feature_df["WATER_LAG_1"])
    .sub(1)
    .mul(100)
)

# Replace infinite values with missing values
feature_df[
    ["GAS_PRODUCTION_PCT_CHANGE", "WATER_PRODUCTION_PCT_CHANGE"]
] = feature_df[
    ["GAS_PRODUCTION_PCT_CHANGE", "WATER_PRODUCTION_PCT_CHANGE"]
].replace([np.inf, -np.inf], np.nan)

# Display gas and water percentage changes
print("Gas and water production percentage changes:")

print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD",
         "BORE_GAS_VOL", "GAS_LAG_1", "GAS_PRODUCTION_PCT_CHANGE",
         "BORE_WAT_VOL", "WATER_LAG_1", "WATER_PRODUCTION_PCT_CHANGE"]
    ].head(20).to_string(index=False)
)

# Calculate the percentage of a standard 24-hour period that the well was operating
feature_df["OPERATING_TIME_PCT"] = (
    feature_df["ON_STREAM_HRS"] / 24
) * 100

# Display operating hours and the calculated operating time percentage
print(
    feature_df[
        ["WELL_BORE_CODE", "DATEPRD", "ON_STREAM_HRS", "OPERATING_TIME_PCT"]
    ].head(15).to_string(index=False)
)

# Calculate oil production per operating hour
feature_df["OIL_RATE_PER_HOUR"] = (
    feature_df["BORE_OIL_VOL"] / feature_df["ON_STREAM_HRS"]
)

# Calculate gas production per operating hour
feature_df["GAS_RATE_PER_HOUR"] = (
    feature_df["BORE_GAS_VOL"] / feature_df["ON_STREAM_HRS"]
)

# Calculate water production per operating hour
feature_df["WATER_RATE_PER_HOUR"] = (
    feature_df["BORE_WAT_VOL"] / feature_df["ON_STREAM_HRS"]
)

# Replace infinite values caused by zero operating hours with missing values
feature_df[
    ["OIL_RATE_PER_HOUR", "GAS_RATE_PER_HOUR", "WATER_RATE_PER_HOUR"]
] = feature_df[
    ["OIL_RATE_PER_HOUR", "GAS_RATE_PER_HOUR", "WATER_RATE_PER_HOUR"]
].replace([np.inf, -np.inf], np.nan)

# Display production rates per operating hour
print(
    feature_df[
        [
            "WELL_BORE_CODE",
            "DATEPRD",
            "ON_STREAM_HRS",
            "BORE_OIL_VOL",
            "OIL_RATE_PER_HOUR",
            "BORE_GAS_VOL",
            "GAS_RATE_PER_HOUR",
            "BORE_WAT_VOL",
            "WATER_RATE_PER_HOUR"
        ]
    ].head(20).to_string(index=False)
)

# Display all columns available in the feature-engineered dataset
print("Total number of columns:", len(feature_df.columns))

print("\nAvailable feature-engineered columns:")

for column in feature_df.columns:
    print(column)


# Create the next recorded oil production as the prediction target
feature_df["TARGET_OIL_VOL"] = (
    feature_df.groupby("WELL_BORE_CODE")["BORE_OIL_VOL"]
    .shift(-1)
)

# Display current and future oil production
print(
    feature_df[
        [
            "WELL_BORE_CODE",
            "DATEPRD",
            "BORE_OIL_VOL",
            "TARGET_OIL_VOL"
        ]
    ].head(15).to_string(index=False)
)

# Count missing values in the future oil production target
print(
    "Missing target values:",
    feature_df["TARGET_OIL_VOL"].isna().sum()
)

# Count available target values
print(
    "Available target values:",
    feature_df["TARGET_OIL_VOL"].notna().sum()
)

# Select the input features for oil production forecasting
input_features = [
    "WELL_BORE_CODE",
    "YEAR",
    "MONTH",
    "DAY_OF_YEAR",
    "DAYS_SINCE_START",
    "OIL_LAG_1",
    "OIL_LAG_2",
    "OIL_LAG_3",
    "OIL_ROLLING_MEAN_3",
    "GAS_LAG_1",
    "GAS_LAG_2",
    "GAS_LAG_3",
    "GAS_ROLLING_MEAN_3",
    "WATER_LAG_1",
    "WATER_LAG_2",
    "WATER_LAG_3",
    "WATER_ROLLING_MEAN_3",
    "ON_STREAM_HRS",
    "OPERATING_TIME_PCT"
]

# Define the target variable for oil production forecasting
target_feature = "TARGET_OIL_VOL"

# Display the selected input features and prediction target
print("Number of input features:", len(input_features))

print("\nSelected input features:")
for column in input_features:
    print(column)

print("\nPrediction target:", target_feature)

# Create the input feature dataset
X = feature_df[input_features].copy()

# Create the target dataset
y = feature_df[target_feature].copy()

# Display the shapes of the input and target datasets
print("Input feature dataset shape:", X.shape)
print("Target dataset shape:", y.shape)

# Count missing values in each input feature
missing_feature_values = X.isna().sum()

# Display only features that contain missing values
print("Missing values in input features:")
print(missing_feature_values[missing_feature_values > 0])

# Count missing values in the target variable
print("\nMissing values in target:", y.isna().sum())

# Combine input features and target into one dataset
ml_df = X.copy()

# Add the future oil production target
ml_df[target_feature] = y

# Display the combined dataset shape
print("Combined dataset shape:", ml_df.shape)

# Define the essential features required for oil production forecasting
essential_features = [
    "OIL_LAG_1",
    "OIL_LAG_2",
    "OIL_LAG_3",
    "OIL_ROLLING_MEAN_3"
]

# Remove rows with missing target or essential oil history
ml_df = ml_df.dropna(
    subset=essential_features + [target_feature]
).copy()

# Display the dataset shape after removing incomplete essential records
print("Dataset shape:", ml_df.shape)

# Display the number of remaining records
print("Remaining records:", len(ml_df))

# Display the number of missing values in essential features and target
print(
    "Missing values in essential features and target:",
    ml_df[essential_features + [target_feature]].isna().sum().sum()
)

# Count missing values in the remaining machine learning dataset
remaining_missing_values = ml_df.isna().sum()

# Display only columns that still contain missing values
print("Remaining missing values:")
print(remaining_missing_values[remaining_missing_values > 0])

# Display the total number of remaining missing values
print("\nTotal missing values:", ml_df.isna().sum().sum())

# Add the production date for chronological train-test splitting
ml_df["DATEPRD"] = feature_df.loc[ml_df.index, "DATEPRD"]

# Display the updated dataset shape
print("Updated dataset shape:", ml_df.shape)

# Display the first five records
print(ml_df.head().to_string(index=False))


# Define columns that could cause data leakage
potential_leakage_columns = [
    "BORE_OIL_VOL",
    "BORE_GAS_VOL",
    "BORE_WAT_VOL",
    "OIL_PRODUCTION_CHANGE",
    "GAS_PRODUCTION_CHANGE",
    "WATER_PRODUCTION_CHANGE",
    "OIL_PRODUCTION_PCT_CHANGE",
    "GAS_PRODUCTION_PCT_CHANGE",
    "WATER_PRODUCTION_PCT_CHANGE",
    "OIL_RATE_PER_HOUR",
    "GAS_RATE_PER_HOUR",
    "WATER_RATE_PER_HOUR"
]

# Check whether any potential leakage columns are present in the input features
leakage_found = set(input_features).intersection(
    potential_leakage_columns
)

# Display the leakage check result
print("Potential leakage columns in input features:", leakage_found)

# Create the final input feature dataset
X_final = ml_df[input_features].copy()

# Create the final target dataset
y_final = ml_df[target_feature].copy()

# Keep production dates separately for chronological splitting
dates = ml_df["DATEPRD"].copy()

# Display the final dataset dimensions
print("Final input dataset shape:", X_final.shape)
print("Final target dataset shape:", y_final.shape)
print("Production dates shape:", dates.shape)

# Sort the dataset chronologically using production dates
sorted_indices = dates.sort_values().index

# Arrange input features in chronological order
X_final = X_final.loc[sorted_indices].copy()

# Arrange target values in chronological order
y_final = y_final.loc[sorted_indices].copy()

# Arrange production dates in chronological order
dates = dates.loc[sorted_indices].copy()

# Display the first and last production dates
print("First production date:", dates.min())
print("Last production date:", dates.max())


# Calculate the index for an 80:20 chronological split
split_index = int(len(X_final) * 0.80)

# Identify the production date at the chronological split boundary
split_date = dates.sort_values().iloc[split_index]

# Create masks to keep the same production date in one dataset
train_mask = dates < split_date
test_mask = dates >= split_date

# Create the training input and target datasets
X_train = X_final.loc[train_mask].copy()
y_train = y_final.loc[train_mask].copy()

# Create the testing input and target datasets
X_test = X_final.loc[test_mask].copy()
y_test = y_final.loc[test_mask].copy()

# Display the training and testing dataset shapes
print("Training input shape:", X_train.shape)
print("Testing input shape:", X_test.shape)

print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)

# Display the chronological date boundaries
print("\nTraining end date:", dates.loc[train_mask].max())
print("Testing start date:", dates.loc[test_mask].min())


# Display the training period
print("Training start date:", dates.loc[X_train.index].min())
print("Training end date:", dates.loc[X_train.index].max())

# Display the testing period
print("\nTesting start date:", dates.loc[X_test.index].min())
print("Testing end date:", dates.loc[X_test.index].max())

# Create the directory for final machine learning datasets
os.makedirs("data/processed/ml_datasets", exist_ok=True)

# Combine training features, target, and production dates
train_ml_df = X_train.copy()
train_ml_df[target_feature] = y_train
train_ml_df["DATEPRD"] = dates.loc[X_train.index]

# Combine testing features, target, and production dates
test_ml_df = X_test.copy()
test_ml_df[target_feature] = y_test
test_ml_df["DATEPRD"] = dates.loc[X_test.index]

# Save the training dataset
train_ml_df.to_csv(
    "data/processed/ml_datasets/train_dataset.csv",
    index=False
)

# Save the testing dataset
test_ml_df.to_csv(
    "data/processed/ml_datasets/test_dataset.csv",
    index=False
)

# Confirm successful dataset saving
print("Training and testing datasets saved successfully.")