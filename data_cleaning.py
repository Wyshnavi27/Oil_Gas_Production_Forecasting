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
