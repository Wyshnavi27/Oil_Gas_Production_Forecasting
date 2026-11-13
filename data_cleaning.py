import pandas as pd
from pathlib import Path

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