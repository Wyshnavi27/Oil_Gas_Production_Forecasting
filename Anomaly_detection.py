
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.ensemble import IsolationForest


# Load the cleaned production dataset
df = pd.read_csv(
    "data/processed/volve_cleaned_production.csv"
)

# Convert DATEPRD into datetime format
df["DATEPRD"] = pd.to_datetime(df["DATEPRD"])

# Sort production records by well and date
df = df.sort_values(
    by=["WELL_BORE_CODE", "DATEPRD"]
).reset_index(drop=True)


# Display basic dataset information
print("\nDATASET OVERVIEW")
print("----------------")
print("Dataset shape:", df.shape)

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nProduction records by well:")
print(df["WELL_BORE_CODE"].value_counts())

print("\nOil production summary:")
print(df["BORE_OIL_VOL"].describe())

print("\nMissing values:")
print(df[["WELL_BORE_CODE", "DATEPRD", "BORE_OIL_VOL"]].isnull().sum())


# IQR-Based Anomaly Detection

# Initialize IQR anomaly flag
df["IQR_ANOMALY"] = False
# Create an empty list to store anomaly results
anomaly_results = []

# Analyse each well separately
for well in df["WELL_BORE_CODE"].unique():

    well_data = df[
        df["WELL_BORE_CODE"] == well
    ].copy()

    # Calculate Q1 and Q3
    Q1 = well_data["BORE_OIL_VOL"].quantile(0.25)
    Q3 = well_data["BORE_OIL_VOL"].quantile(0.75)

    # Calculate IQR
    IQR = Q3 - Q1

    # Calculate lower and upper boundaries
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Identify potential anomalies
    well_data["IQR_ANOMALY"] = (
        (well_data["BORE_OIL_VOL"] < lower_bound) |
        (well_data["BORE_OIL_VOL"] > upper_bound)
    )

    # Store IQR flags in the original dataset
    df.loc[well_data.index, "IQR_ANOMALY"] = (
        well_data["IQR_ANOMALY"]
    )

    # Store results
    anomaly_results.append({
        "WELL": well,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "LOWER_BOUND": lower_bound,
        "UPPER_BOUND": upper_bound,
        "TOTAL_RECORDS": len(well_data),
        "ANOMALIES": well_data["IQR_ANOMALY"].sum()
    })


# Create summary DataFrame
iqr_summary = pd.DataFrame(anomaly_results)

print("\nIQR ANOMALY DETECTION RESULTS")
print("--------------------------------")
print(iqr_summary.to_string(index=False))


# Z-Score-Based Anomaly Detection

# Initialize Z-score columns
df["Z_SCORE"] = np.nan
df["ZSCORE_ANOMALY"] = False

# Create an empty list to store Z-score results
zscore_results = []

# Analyse each well separately
for well in df["WELL_BORE_CODE"].unique():

    well_data = df[
        df["WELL_BORE_CODE"] == well
    ].copy()

    # Calculate mean and standard deviation
    mean_oil = well_data["BORE_OIL_VOL"].mean()
    std_oil = well_data["BORE_OIL_VOL"].std()

    # Calculate Z-score
    well_data["Z_SCORE"] = (
        well_data["BORE_OIL_VOL"] - mean_oil
    ) / std_oil

    # Identify potential anomalies using threshold 3
    well_data["ZSCORE_ANOMALY"] = (
        well_data["Z_SCORE"].abs() > 3
    )

    # Store Z-score results in the original dataset
    df.loc[well_data.index, "Z_SCORE"] = well_data["Z_SCORE"]

    df.loc[well_data.index, "ZSCORE_ANOMALY"] = (
        well_data["ZSCORE_ANOMALY"]
    )

    # Store results
    zscore_results.append({
        "WELL": well,
        "MEAN_OIL": mean_oil,
        "STD_OIL": std_oil,
        "TOTAL_RECORDS": len(well_data),
        "ANOMALIES": well_data["ZSCORE_ANOMALY"].sum(),
        "MIN_Z_SCORE": well_data["Z_SCORE"].min(),
        "MAX_Z_SCORE": well_data["Z_SCORE"].max()
    })


# Create summary DataFrame
zscore_summary = pd.DataFrame(zscore_results)

print("\nZ-SCORE ANOMALY DETECTION RESULTS")
print("-----------------------------------")
print(zscore_summary.to_string(index=False))


# Compare IQR and Z-Score Detection Results

# Identify observations detected by both methods
df["BOTH_METHODS"] = (
    df["IQR_ANOMALY"] & df["ZSCORE_ANOMALY"]
)

# Calculate comparison results for each well
comparison_results = []

for well in df["WELL_BORE_CODE"].unique():

    well_data = df[
        df["WELL_BORE_CODE"] == well
    ]

    iqr_count = well_data["IQR_ANOMALY"].sum()
    zscore_count = well_data["ZSCORE_ANOMALY"].sum()
    both_count = well_data["BOTH_METHODS"].sum()

    comparison_results.append({
        "WELL": well,
        "IQR_ANOMALIES": iqr_count,
        "ZSCORE_ANOMALIES": zscore_count,
        "BOTH_METHODS": both_count,
        "IQR_ONLY": iqr_count - both_count,
        "ZSCORE_ONLY": zscore_count - both_count
    })


# Create comparison DataFrame
comparison_df = pd.DataFrame(comparison_results)

print("\nIQR VS Z-SCORE COMPARISON")
print("--------------------------")
print(comparison_df.to_string(index=False))


# Overall comparison
print("\nOVERALL ANOMALY COMPARISON")
print("---------------------------")

print("IQR anomalies:", df["IQR_ANOMALY"].sum())

print("Z-score anomalies:", df["ZSCORE_ANOMALY"].sum())

print("Detected by both methods:", df["BOTH_METHODS"].sum())

print(
    "Total unique flagged observations:",
    (df["IQR_ANOMALY"] | df["ZSCORE_ANOMALY"]).sum()
)


# Save Anomaly Detection Results

# Create output directory
output_dir = "results/anomaly_detection/tables"
os.makedirs(output_dir, exist_ok=True)

# Save IQR summary
iqr_summary.to_csv(
    f"{output_dir}/iqr_anomaly_summary.csv",
    index=False
)

# Save Z-score summary
zscore_summary.to_csv(
    f"{output_dir}/zscore_anomaly_summary.csv",
    index=False
)

# Save comparison summary
comparison_df.to_csv(
    f"{output_dir}/anomaly_detection_comparison.csv",
    index=False
)

# Extract all observations flagged by either method
anomaly_records = df[
    df["IQR_ANOMALY"] | df["ZSCORE_ANOMALY"]
].copy()

# Select relevant columns
anomaly_records = anomaly_records[
    [
        "DATEPRD",
        "WELL_BORE_CODE",
        "BORE_OIL_VOL",
        "Z_SCORE",
        "IQR_ANOMALY",
        "ZSCORE_ANOMALY",
        "BOTH_METHODS"
    ]
]

# Save individual anomaly records
anomaly_records.to_csv(
    f"{output_dir}/statistical_anomaly_records.csv",
    index=False
)

print("\nANOMALY DETECTION TABLES SAVED SUCCESSFULLY")
print("Output directory:", output_dir)

df["ISOLATION_FOREST_ANOMALY"] = pd.Series(
    pd.NA,
    index=df.index,
    dtype="boolean"
)
isolation_results = []

# Select production features for Isolation Forest
features = [
    "BORE_OIL_VOL",
    "BORE_GAS_VOL",
    "BORE_WAT_VOL"
]

# Check production features for missing values
print("\nMISSING VALUES IN ISOLATION FOREST FEATURES")
print("--------------------------------------------")
print(df[features].isnull().sum())

# Check production features for infinite values
print("\nINFINITE VALUES IN ISOLATION FOREST FEATURES")
print("---------------------------------------------")
print(np.isinf(df[features]).sum())

# Display records with missing production measurements

missing_water_records = df[
    df["BORE_WAT_VOL"].isnull()
]

print("\nRECORDS WITH MISSING WATER PRODUCTION")
print("--------------------------------------")

print(
    missing_water_records[
        ["DATEPRD", "WELL_BORE_CODE", "BORE_OIL_VOL", "BORE_GAS_VOL", "BORE_WAT_VOL"]
    ].to_string(index=False)
)

# Analyse each well separately
for well in df["WELL_BORE_CODE"].unique():

    well_data = df[
        df["WELL_BORE_CODE"] == well
    ].copy()

    # Select production features
    X = well_data[features]

    # Identify records with complete production measurements
    valid_mask = X.notna().all(axis=1)

    # Use only complete records for model fitting
    X_valid = X.loc[valid_mask]

    # Initialize Isolation Forest model
    model = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42
    )

    # Fit the model and predict anomalies
    predictions = model.fit_predict(X_valid)

    # Store anomaly flags for valid observations
    well_data.loc[
        valid_mask,
        "ISOLATION_FOREST_ANOMALY"
    ] = (predictions == -1)

    # Store results in the original dataset
    df.loc[
        well_data.index,
        "ISOLATION_FOREST_ANOMALY"
    ] = well_data["ISOLATION_FOREST_ANOMALY"]

# Create Isolation Forest summary

for well in df["WELL_BORE_CODE"].unique():

    well_data = df[
        df["WELL_BORE_CODE"] == well
    ]

    total_records = len(well_data)

    evaluated_records = (
        well_data["ISOLATION_FOREST_ANOMALY"].notna().sum()
    )

    anomaly_count = (
        well_data["ISOLATION_FOREST_ANOMALY"].sum()
    )

    isolation_results.append({
        "WELL": well,
        "TOTAL_RECORDS": total_records,
        "EVALUATED_RECORDS": evaluated_records,
        "ANOMALIES": int(anomaly_count),
        "NORMAL_RECORDS": int(
            evaluated_records - anomaly_count
        ),
        "NOT_EVALUATED": int(
            total_records - evaluated_records
        )
    })

# Create summary DataFrame
isolation_summary = pd.DataFrame(isolation_results)

print("\nISOLATION FOREST ANOMALY DETECTION RESULTS")
print("--------------------------------------------")
print(isolation_summary.to_string(index=False))

# Save Isolation Forest results

output_dir = "results/anomaly_detection/tables"
os.makedirs(output_dir, exist_ok=True)

# Save the per-well summary
isolation_summary.to_csv(
    f"{output_dir}/isolation_forest_summary.csv",
    index=False
)

# Extract records detected as anomalies
isolation_anomaly_records = df[
    df["ISOLATION_FOREST_ANOMALY"] == True
].copy()

# Select relevant columns
isolation_anomaly_records = isolation_anomaly_records[
    [
        "DATEPRD",
        "WELL_BORE_CODE",
        "BORE_OIL_VOL",
        "BORE_GAS_VOL",
        "BORE_WAT_VOL",
        "ISOLATION_FOREST_ANOMALY"
    ]
]

# Save anomaly records
isolation_anomaly_records.to_csv(
    f"{output_dir}/isolation_forest_anomaly_records.csv",
    index=False
)

print("\nIsolation Forest results saved successfully.")

# Compare IQR, Z-score, and Isolation Forest results

comparison_results = []

for well in df["WELL_BORE_CODE"].unique():

    well_data = df[
        df["WELL_BORE_CODE"] == well
    ]

    # Get anomaly flags from each method
    iqr_flags = well_data["IQR_ANOMALY"].astype(bool)

    zscore_flags = well_data["ZSCORE_ANOMALY"].astype(bool)

    isolation_flags = (
        well_data["ISOLATION_FOREST_ANOMALY"]
        .fillna(False)
        .astype(bool)
    )

    # Count how many methods flagged each record
    method_count = (
        iqr_flags.astype(int)
        + zscore_flags.astype(int)
        + isolation_flags.astype(int)
    )

    comparison_results.append({
        "WELL": well,
        "IQR_ANOMALIES": int(iqr_flags.sum()),
        "ZSCORE_ANOMALIES": int(zscore_flags.sum()),
        "ISOLATION_FOREST_ANOMALIES": int(isolation_flags.sum()),
        "MULTIPLE_METHODS": int((method_count >= 2).sum()),
        "ALL_THREE_METHODS": int((method_count == 3).sum()),
        "TOTAL_UNIQUE_ANOMALIES": int((method_count >= 1).sum()),
        "NOT_EVALUATED_IF": int(
            well_data["ISOLATION_FOREST_ANOMALY"].isna().sum()
        )
    })

# Create comparison DataFrame
method_comparison = pd.DataFrame(comparison_results)

print("\nCOMPARISON OF ALL THREE ANOMALY DETECTION METHODS")
print("--------------------------------------------------")
print(method_comparison.to_string(index=False))

# Overall comparison
print("\nOVERALL ANOMALY DETECTION COMPARISON")
print("------------------------------------")

print("IQR anomalies:",
      int(df["IQR_ANOMALY"].sum()))

print("Z-score anomalies:",
      int(df["ZSCORE_ANOMALY"].sum()))

print("Isolation Forest anomalies:",
      int(df["ISOLATION_FOREST_ANOMALY"].sum()))

print("Detected by multiple methods:",
      int(
          (
              df["IQR_ANOMALY"].astype(int)
              + df["ZSCORE_ANOMALY"].astype(int)
              + df["ISOLATION_FOREST_ANOMALY"].fillna(False).astype(int)
          >= 2).sum()
      ))

print("Detected by all three methods:",
      int(
          (
              df["IQR_ANOMALY"].astype(int)
              + df["ZSCORE_ANOMALY"].astype(int)
              + df["ISOLATION_FOREST_ANOMALY"].fillna(False).astype(int)
          == 3).sum()
      ))

print("Total unique flagged records:",
      int(
          (
              df["IQR_ANOMALY"].astype(int)
              + df["ZSCORE_ANOMALY"].astype(int)
              + df["ISOLATION_FOREST_ANOMALY"].fillna(False).astype(int)
          >= 1).sum()
      ))

# Save three-method comparison results

output_dir = "results/anomaly_detection/tables"

method_comparison.to_csv(
    f"{output_dir}/three_method_comparison.csv",
    index=False
)

# Create a detailed record-level comparison
df["METHODS_FLAGGED"] = (
    df["IQR_ANOMALY"].astype(int)
    + df["ZSCORE_ANOMALY"].astype(int)
    + df["ISOLATION_FOREST_ANOMALY"].fillna(False).astype(int)
)

df["ANOMALY_CATEGORY"] = np.select(
    [
        df["METHODS_FLAGGED"] == 3,
        df["METHODS_FLAGGED"] == 2,
        df["METHODS_FLAGGED"] == 1
    ],
    [
        "All Three Methods",
        "Two Methods",
        "One Method"
    ],
    default="Not Flagged"
)

three_method_records = df[
    df["METHODS_FLAGGED"] > 0
].copy()

three_method_records = three_method_records[
    [
        "DATEPRD",
        "WELL_BORE_CODE",
        "BORE_OIL_VOL",
        "BORE_GAS_VOL",
        "BORE_WAT_VOL",
        "IQR_ANOMALY",
        "ZSCORE_ANOMALY",
        "ISOLATION_FOREST_ANOMALY",
        "METHODS_FLAGGED",
        "ANOMALY_CATEGORY"
    ]
]

three_method_records.to_csv(
    f"{output_dir}/three_method_anomaly_records.csv",
    index=False
)

print("\nThree-method comparison files saved successfully.")


# Anomaly Detection Visualization

# Create output folder
figure_dir = "results/anomaly_detection/figures"
os.makedirs(figure_dir, exist_ok=True)

# Create one figure for each well
for well in df["WELL_BORE_CODE"].unique():

    well_data = df[
        df["WELL_BORE_CODE"] == well
    ].sort_values("DATEPRD").copy()

    plt.figure(figsize=(15, 7))

    # Plot complete oil production history
    plt.plot(
        well_data["DATEPRD"],
        well_data["BORE_OIL_VOL"],
        color="lightgray",
        linewidth=1,
        label="Oil Production History",
        zorder=1
    )

    # Define anomaly detection methods
    methods = [
        {
            "column": "IQR_ANOMALY",
            "label": "IQR",
            "color": "orange",
            "marker": "o",
            "offset": -1
        },
        {
            "column": "ZSCORE_ANOMALY",
            "label": "Z-score",
            "color": "red",
            "marker": "x",
            "offset": 0
        },
        {
            "column": "ISOLATION_FOREST_ANOMALY",
            "label": "Isolation Forest",
            "color": "purple",
            "marker": "^",
            "offset": 1
        }
    ]

    # Plot normal observations
    any_anomaly = (
        well_data["IQR_ANOMALY"].fillna(False)
        | well_data["ZSCORE_ANOMALY"].fillna(False)
        | well_data["ISOLATION_FOREST_ANOMALY"].fillna(False)
    )

    normal_data = well_data[~any_anomaly]

    plt.scatter(
        normal_data["DATEPRD"],
        normal_data["BORE_OIL_VOL"],
        color="blue",
        s=12,
        label="Normal Observations",
        zorder=2
    )

    # Plot each detection method
    for method in methods:
        anomaly_data = well_data[
            well_data[method["column"]].fillna(False)
        ].copy()

        # Count how many methods detected each observation
        anomaly_data["METHOD_COUNT"] = (
                anomaly_data["IQR_ANOMALY"].fillna(False).astype(int)
                + anomaly_data["ZSCORE_ANOMALY"].fillna(False).astype(int)
                + anomaly_data["ISOLATION_FOREST_ANOMALY"].fillna(False).astype(int)
        )

        # Start with the actual production dates
        offset_dates = anomaly_data["DATEPRD"].copy()

        # Shift only observations detected by multiple methods
        overlap_mask = anomaly_data["METHOD_COUNT"] >= 2

        offset_dates.loc[overlap_mask] = (
                offset_dates.loc[overlap_mask]
                + pd.to_timedelta(
            method["offset"] * 0.3,
            unit="D"
        )
        )

        plt.scatter(
            offset_dates,
            anomaly_data["BORE_OIL_VOL"],
            color=method["color"],
            marker=method["marker"],
            s=65,
            linewidths=1.5,
            label=method["label"],
            zorder=3
        )

    # Chart formatting
    plt.title(
        f"Oil Production Anomaly Detection - {well}",
        fontsize=14
    )

    plt.xlabel("Production Date")
    plt.ylabel("Oil Production Volume")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=45)

    plt.tight_layout()

    # Save figure
    safe_well_name = (
        well.replace("/", "_")
        .replace(" ", "_")
    )

    plt.savefig(
        f"{figure_dir}/{safe_well_name}_anomaly_detection.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

print("\nAll well-wise anomaly detection figures saved successfully.")


# Sudden Production Change Analysis

# Sort production records by well and date
df = df.sort_values(
    ["WELL_BORE_CODE", "DATEPRD"]
).copy()

# Calculate previous oil production for each well
df["PREVIOUS_OIL_VOL"] = (
    df.groupby("WELL_BORE_CODE")["BORE_OIL_VOL"]
    .shift(1)
)
# Calculate days between consecutive production records
df["DAYS_BETWEEN_RECORDS"] = (
    df.groupby("WELL_BORE_CODE")["DATEPRD"]
    .diff()
    .dt.days
)

# Calculate the absolute change in oil production
df["OIL_PRODUCTION_CHANGE"] = (
    df["BORE_OIL_VOL"] - df["PREVIOUS_OIL_VOL"]
)

# Calculate percentage change in oil production
df["OIL_PRODUCTION_CHANGE_PCT"] = (
    df["OIL_PRODUCTION_CHANGE"]
    .div(df["PREVIOUS_OIL_VOL"].replace(0, np.nan))
    * 100
)


# Classify sudden production changes

conditions = [
    df["PREVIOUS_OIL_VOL"].isna(),

    (df["PREVIOUS_OIL_VOL"] > 0)
    & (df["BORE_OIL_VOL"] == 0),

    (df["PREVIOUS_OIL_VOL"] == 0)
    & (df["BORE_OIL_VOL"] > 0),

    (df["DAYS_BETWEEN_RECORDS"] > 1),

    (df["OIL_PRODUCTION_CHANGE_PCT"] >= 30),

    (df["OIL_PRODUCTION_CHANGE_PCT"] <= -30)
]

categories = [
    "Not Evaluated",
    "Production Stopped",
    "Production Restarted",
    "Change Across Time Gap",
    "Sudden Increase",
    "Sudden Decrease"
]

df["PRODUCTION_CHANGE_CATEGORY"] = np.select(
    conditions,
    categories,
    default="No Significant Change"
)



print("\nSUDDEN PRODUCTION CHANGE ANALYSIS")
print("---------------------------------")

print(
    df[
        [
            "WELL_BORE_CODE",
            "DATEPRD",
            "PREVIOUS_OIL_VOL",
            "BORE_OIL_VOL",
            "OIL_PRODUCTION_CHANGE",
            "OIL_PRODUCTION_CHANGE_PCT"

        ]
    ].head(10).to_string(index=False)
)


# Display records with non-zero previous oil production
print("\nPERCENTAGE CHANGE EXAMPLES")
print("--------------------------")

print(
    df.loc[
        df["PREVIOUS_OIL_VOL"] > 0,
        [
            "WELL_BORE_CODE",
            "DATEPRD",
            "PREVIOUS_OIL_VOL",
            "BORE_OIL_VOL",
            "OIL_PRODUCTION_CHANGE",
            "OIL_PRODUCTION_CHANGE_PCT",
            "PRODUCTION_CHANGE_CATEGORY",
            "DAYS_BETWEEN_RECORDS"
        ]
    ].head(15).to_string(index=False)
)


# Generate production change summary for each well

production_change_summary = (
    df.groupby(
        ["WELL_BORE_CODE", "PRODUCTION_CHANGE_CATEGORY"]
    )
    .size()
    .unstack(fill_value=0)
)

print("\nPRODUCTION CHANGE SUMMARY BY WELL")
print("---------------------------------")

print(production_change_summary.to_string())

# Calculate overall category counts
overall_summary = (
    df["PRODUCTION_CHANGE_CATEGORY"]
    .value_counts()
)

print("\nOVERALL PRODUCTION CHANGE SUMMARY")
print("---------------------------------")

print(overall_summary.to_string())


# Inspect production records with gaps longer than one day

print("\nPRODUCTION RECORDS WITH TIME GAPS")
print("--------------------------------")

gap_records = df[
    df["DAYS_BETWEEN_RECORDS"] > 1
]

print(
    gap_records[
        [
            "WELL_BORE_CODE",
            "DATEPRD",
            "DAYS_BETWEEN_RECORDS",
            "PREVIOUS_OIL_VOL",
            "BORE_OIL_VOL",
            "OIL_PRODUCTION_CHANGE_PCT",
            "PRODUCTION_CHANGE_CATEGORY"
        ]
    ].head(20).to_string(index=False)
)

print(
    "\nTotal records with gaps longer than one day:",
    len(gap_records)
)

# Summarize time gaps by duration

print("\nTIME GAP SUMMARY")
print("----------------")

print(
    df.loc[
        df["PRODUCTION_CHANGE_CATEGORY"] == "Change Across Time Gap",
        "DAYS_BETWEEN_RECORDS"
    ].value_counts().sort_index().to_string()
)
# Save production change summary by well

output_dir = "results/anomaly_detection/tables"

production_change_summary.to_csv(
    f"{output_dir}/production_change_summary_by_well.csv"
)

print("\nProduction change summary by well saved successfully.")

# Save detailed production change records

df[
    [
        "DATEPRD",
        "WELL_BORE_CODE",
        "BORE_OIL_VOL",
        "PREVIOUS_OIL_VOL",
        "OIL_PRODUCTION_CHANGE",
        "OIL_PRODUCTION_CHANGE_PCT",
        "DAYS_BETWEEN_RECORDS",
        "PRODUCTION_CHANGE_CATEGORY"
    ]
].to_csv(
    f"{output_dir}/production_change_records.csv",
    index=False
)

# Save time gap summary

time_gap_records = df[
    df["PRODUCTION_CHANGE_CATEGORY"] == "Change Across Time Gap"
]

time_gap_records["DAYS_BETWEEN_RECORDS"].value_counts().sort_index().rename_axis(
    "GAP_DAYS"
).reset_index(name="RECORD_COUNT").to_csv(
    f"{output_dir}/time_gap_summary.csv",
    index=False
)

print("\nBoth additional CSV files saved successfully.")

# Visualize production change category distribution

plt.figure(figsize=(10, 6))

category_counts = (
    df["PRODUCTION_CHANGE_CATEGORY"]
    .value_counts()
)

category_counts.plot(
    kind="bar",
    edgecolor="black"
)

plt.title("Production Change Category Distribution")
plt.xlabel("Production Change Category")
plt.ylabel("Number of Records")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "results/anomaly_detection/figures/production_change_category_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Visualize production change categories by well

production_change_summary.plot(
    kind="bar",
    figsize=(13, 7),
    edgecolor="black"
)

plt.title("Production Change Categories by Well")
plt.xlabel("Well")
plt.ylabel("Number of Records")
plt.xticks(rotation=45, ha="right")
plt.legend(
    title="Production Change Category",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "results/anomaly_detection/figures/production_change_categories_by_well.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Visualize production change category rates by well

production_change_rates = (
    production_change_summary
    .div(production_change_summary.sum(axis=1), axis=0)
    * 100
)

production_change_rates.plot(
    kind="bar",
    figsize=(14, 7),
    edgecolor="black"
)

plt.title("Production Change Category Rates by Well")
plt.xlabel("Well")
plt.ylabel("Percentage of Records (%)")
plt.xticks(rotation=45, ha="right")

plt.legend(
    title="Production Change Category",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()

plt.savefig(
    "results/anomaly_detection/figures/production_change_rates_by_well.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Prepare sudden increase and decrease counts by well

sudden_changes = (
    df[
        df["PRODUCTION_CHANGE_CATEGORY"].isin(
            ["Sudden Increase", "Sudden Decrease"]
        )
    ]
    .groupby(["WELL_BORE_CODE", "PRODUCTION_CHANGE_CATEGORY"])
    .size()
    .unstack(fill_value=0)
)

# Ensure both categories exist, even if one has no records
sudden_changes = sudden_changes.reindex(
    columns=["Sudden Decrease", "Sudden Increase"],
    fill_value=0
)

# Visualize sudden increases and decreases using a dumbbell chart

fig, ax = plt.subplots(figsize=(11, 6))

wells = sudden_changes.index
y_positions = np.arange(len(wells))

increases = sudden_changes["Sudden Increase"]
decreases = sudden_changes["Sudden Decrease"]

# Draw connecting lines
for i in range(len(wells)):
    ax.plot(
        [decreases.iloc[i], increases.iloc[i]],
        [y_positions[i], y_positions[i]],
        color="gray",
        linewidth=2,
        zorder=1
    )

# Plot sudden decrease points
ax.scatter(
    decreases,
    y_positions,
    label="Sudden Decrease",
    s=90,
    zorder=2
)

# Plot sudden increase points
ax.scatter(
    increases,
    y_positions,
    label="Sudden Increase",
    s=90,
    marker="D",
    zorder=2
)

ax.set_yticks(y_positions)
ax.set_yticklabels(wells)

ax.set_title("Sudden Oil Production Increases vs Decreases by Well")
ax.set_xlabel("Number of Records")
ax.set_ylabel("Well")

ax.legend(title="Production Change Type")
ax.grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "results/anomaly_detection/figures/sudden_increases_vs_decreases_by_well.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Prepare production stopping and restarting counts by well

stop_restart = (
    df[
        df["PRODUCTION_CHANGE_CATEGORY"].isin(
            ["Production Stopped", "Production Restarted"]
        )
    ]
    .groupby(["WELL_BORE_CODE", "PRODUCTION_CHANGE_CATEGORY"])
    .size()
    .unstack(fill_value=0)
)

stop_restart = stop_restart.reindex(
    columns=["Production Stopped", "Production Restarted"],
    fill_value=0
)

# Visualize production stopping and restarting using a dumbbell chart

fig, ax = plt.subplots(figsize=(11, 6))

wells = stop_restart.index
y_positions = np.arange(len(wells))

stopped = stop_restart["Production Stopped"]
restarted = stop_restart["Production Restarted"]

# Draw connecting lines
for i in range(len(wells)):
    ax.plot(
        [stopped.iloc[i], restarted.iloc[i]],
        [y_positions[i], y_positions[i]],
        color="gray",
        linewidth=2,
        zorder=1
    )

# Plot production stopped points
ax.scatter(
    stopped,
    y_positions,
    label="Production Stopped",
    s=90,
    zorder=2
)

# Plot production restarted points
ax.scatter(
    restarted,
    y_positions,
    label="Production Restarted",
    s=90,
    marker="D",
    zorder=2
)

ax.set_yticks(y_positions)
ax.set_yticklabels(wells)

ax.set_title("Production Stopping vs Restarting by Well")
ax.set_xlabel("Number of Records")
ax.set_ylabel("Well")

ax.legend(title="Production Event")
ax.grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "results/anomaly_detection/figures/production_stopped_vs_restarted_by_well.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()
