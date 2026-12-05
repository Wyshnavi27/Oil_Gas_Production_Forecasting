import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import curve_fit
from pathlib import Path

# Create output directories for production decline analysis
OUTPUT_DIR = Path("results/production_decline")
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


# Load the cleaned production dataset
df = pd.read_csv(
    "data/processed/volve_cleaned_production.csv"
)

# Convert DATEPRD into datetime format
df["DATEPRD"] = pd.to_datetime(df["DATEPRD"])

# Sort data by well and production date
df = df.sort_values(
    by=["WELL_BORE_CODE", "DATEPRD"]
).reset_index(drop=True)

# Display dataset information
print("Production Dataset Shape:", df.shape)

print("\nNumber of Wells:", df["WELL_BORE_CODE"].nunique())

print("\nAvailable Wells:")
print(df["WELL_BORE_CODE"].unique())



# Get the list of unique wells
wells = df["WELL_BORE_CODE"].unique()

# Create a separate production plot for each well
for well in wells:

    # Filter data for the current well
    well_df = df[df["WELL_BORE_CODE"] == well].copy()

    # Sort data by production date
    well_df = well_df.sort_values("DATEPRD")

    # Create the plot
    plt.figure(figsize=(12, 5))

    plt.plot(
        well_df["DATEPRD"],
        well_df["BORE_OIL_VOL"],
        label="Daily Oil Production"
    )

    # Add chart title and labels
    plt.title(f"Oil Production Trend - {well}")
    plt.xlabel("Production Date")
    plt.ylabel("Oil Production Volume")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Display the plot
    plt.show()


# Create an empty list to store well-level statistics
well_statistics = []

# Analyse each well separately
for well in wells:

    # Filter records for the current well
    well_df = df[df["WELL_BORE_CODE"] == well]

    # Calculate production statistics
    total_observations = len(well_df)

    positive_observations = (
        well_df["BORE_OIL_VOL"] > 0
    ).sum()

    zero_observations = (
        well_df["BORE_OIL_VOL"] == 0
    ).sum()

    maximum_production = well_df["BORE_OIL_VOL"].max()

    average_positive_production = (
        well_df.loc[
            well_df["BORE_OIL_VOL"] > 0,
            "BORE_OIL_VOL"
        ].mean()
    )

    # Store the results
    well_statistics.append({
        "WELL": well,
        "START_DATE": well_df["DATEPRD"].min(),
        "END_DATE": well_df["DATEPRD"].max(),
        "TOTAL_OBSERVATIONS": total_observations,
        "POSITIVE_OBSERVATIONS": positive_observations,
        "ZERO_OBSERVATIONS": zero_observations,
        "MAX_PRODUCTION": maximum_production,
        "AVERAGE_POSITIVE_PRODUCTION": average_positive_production
    })

# Convert the results into a DataFrame
well_summary = pd.DataFrame(well_statistics)

# Display the summary
print("\nWELL-LEVEL PRODUCTION STATISTICS")
print("--------------------------------")
print(well_summary.to_string(index=False))


# Extract the production year from the date column
df["YEAR"] = df["DATEPRD"].dt.year

# Group production data by well and year
annual_summary = (
    df.groupby(["WELL_BORE_CODE", "YEAR"])
    .agg(
        AVERAGE_OIL_PRODUCTION=("BORE_OIL_VOL", "mean"),
        MAX_OIL_PRODUCTION=("BORE_OIL_VOL", "max"),
        TOTAL_OBSERVATIONS=("BORE_OIL_VOL", "count"),
        ZERO_PRODUCTION_DAYS=(
            "BORE_OIL_VOL",
            lambda x: (x == 0).sum()
        )
    )
    .reset_index()
)

# Display annual production summary
print("\nANNUAL OIL PRODUCTION SUMMARY")
print("--------------------------------")

print(
    annual_summary.to_string(index=False)
)

# --------------------------------------------------
# ANNUAL PRODUCTION DECLINE RATE ANALYSIS
# --------------------------------------------------

# Sort annual data by well and year
annual_summary = annual_summary.sort_values(
    by=["WELL_BORE_CODE", "YEAR"]
).reset_index(drop=True)

# Calculate year-on-year production change
annual_summary["PRODUCTION_CHANGE_PERCENT"] = (
    annual_summary.groupby("WELL_BORE_CODE")[
        "AVERAGE_OIL_PRODUCTION"
    ].pct_change() * 100
)

# Calculate decline rate
annual_summary["DECLINE_RATE_PERCENT"] = (
    -annual_summary["PRODUCTION_CHANGE_PERCENT"]
)

# Display annual decline analysis
print("\nANNUAL PRODUCTION DECLINE RATE ANALYSIS")
print("---------------------------------------")

print(
    annual_summary[
        [
            "WELL_BORE_CODE",
            "YEAR",
            "AVERAGE_OIL_PRODUCTION",
            "TOTAL_OBSERVATIONS",
            "PRODUCTION_CHANGE_PERCENT",
            "DECLINE_RATE_PERCENT"
        ]
    ].round(2).to_string(index=False)
)


# --------------------------------------------------
# ANNUAL OIL PRODUCTION TREND - ALL WELLS
# --------------------------------------------------

# Get unique well names
wells = annual_summary["WELL_BORE_CODE"].unique()

# Create a 2 x 3 subplot layout
fig, axes = plt.subplots(
    nrows=2,
    ncols=3,
    figsize=(16, 9)
)

# Flatten axes for easier iteration
axes = axes.flatten()

# Plot annual production for each well
for i, well in enumerate(wells):

    # Select annual data for the current well
    well_annual = annual_summary[
        annual_summary["WELL_BORE_CODE"] == well
    ]

    # Plot annual average production
    axes[i].plot(
        well_annual["YEAR"],
        well_annual["AVERAGE_OIL_PRODUCTION"],
        marker="o",
        linewidth=2
    )

    # Add chart title and labels
    axes[i].set_title(well)
    axes[i].set_xlabel("Year")
    axes[i].set_ylabel("Average Oil Production")

    # Display grid
    axes[i].grid(True)

# Add overall title
fig.suptitle(
    "Annual Average Oil Production Trends - All Wells",
    fontsize=15
)

plt.tight_layout()

fig.savefig(
    FIGURES_DIR / "annual_production_trends_all_wells.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# DETAILED PRODUCTION HISTORY - F-14 H
# --------------------------------------------------

# Select F-14 H production records
f14_data = df[
    df["WELL_BORE_CODE"] == "NO 15/9-F-14 H"
].copy()

# Sort by production date
f14_data = f14_data.sort_values("DATEPRD")

# Display production information
print("\nF-14 H DETAILED PRODUCTION HISTORY")
print("----------------------------------")

print("Total observations:", len(f14_data))
print("Start date:", f14_data["DATEPRD"].min())
print("End date:", f14_data["DATEPRD"].max())

print("Positive production records:",
      (f14_data["BORE_OIL_VOL"] > 0).sum())

print("Zero production records:",
      (f14_data["BORE_OIL_VOL"] == 0).sum())

# Plot actual production history
plt.figure(figsize=(14, 6))

plt.plot(
    f14_data["DATEPRD"],
    f14_data["BORE_OIL_VOL"],
    linewidth=0.8,
    label="Actual Oil Production"
)

plt.title("Detailed Oil Production History - F-14 H")
plt.xlabel("Production Date")
plt.ylabel("Oil Production Volume")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "f14_h_detailed_production_history.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# Monthly production analysis
oil_series = (
    f14_data.set_index("DATEPRD")["BORE_OIL_VOL"]
    .sort_index()
)

monthly_summary = pd.DataFrame({
    "MONTHLY_AVERAGE_PRODUCTION": oil_series.resample("MS").mean(),
    "MONTHLY_AVERAGE_POSITIVE_PRODUCTION": (
        oil_series.where(oil_series > 0).resample("MS").mean()
    ),
    "TOTAL_OBSERVATIONS": oil_series.resample("MS").count(),
    "ZERO_PRODUCTION_RECORDS": (
        oil_series.eq(0).resample("MS").sum()
    )
}).reset_index()

print("\nF-14 H MONTHLY PRODUCTION ANALYSIS")
print("---------------------------------")
print(monthly_summary.round(2).to_string(index=False))

# Plot monthly production averages
plt.figure(figsize=(14, 6))

plt.plot(
    monthly_summary["DATEPRD"],
    monthly_summary["MONTHLY_AVERAGE_PRODUCTION"],
    label="Including Zero Production"
)

plt.plot(
    monthly_summary["DATEPRD"],
    monthly_summary["MONTHLY_AVERAGE_POSITIVE_PRODUCTION"],
    label="Positive Production Only"
)

plt.title("Monthly Oil Production Analysis - F-14 H")
plt.xlabel("Production Month")
plt.ylabel("Average Oil Production")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "f14_h_monthly_production_analysis.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# --------------------------------------------------
# MONTHLY DATA COMPLETENESS CHECK - F-14 H
# --------------------------------------------------

# Identify months with no recorded observations
missing_months = monthly_summary[
    monthly_summary["TOTAL_OBSERVATIONS"] == 0
]

# Display monthly observation coverage
print("\nMONTHLY DATA COMPLETENESS CHECK")
print("--------------------------------")

print("Total months:",
      len(monthly_summary))

print("Months with observations:",
      (monthly_summary["TOTAL_OBSERVATIONS"] > 0).sum())

print("Months with no observations:",
      len(missing_months))

print("\nMonths with no recorded observations:")

print(
    missing_months[
        ["DATEPRD", "TOTAL_OBSERVATIONS"]
    ].to_string(index=False)
)

# Identify months with zero-production records
zero_months = monthly_summary[
    monthly_summary["ZERO_PRODUCTION_RECORDS"] > 0
]

print("\nMonths containing zero-production records:")
print(len(zero_months))



# --------------------------------------------------
# MONTHLY DATA COMPLETENESS CHECK
# --------------------------------------------------

# Calculate expected calendar days in each month
monthly_summary["EXPECTED_DAYS"] = (
    monthly_summary["DATEPRD"].dt.days_in_month
)

# Calculate missing daily observations
monthly_summary["MISSING_OBSERVATIONS"] = (
    monthly_summary["EXPECTED_DAYS"]
    - monthly_summary["TOTAL_OBSERVATIONS"]
)

# Display months with missing observations
incomplete_months = monthly_summary[
    monthly_summary["MISSING_OBSERVATIONS"] > 0
]

print("\nMONTHLY DATA COMPLETENESS CHECK")
print("--------------------------------")

print("Total months:", len(monthly_summary))

print(
    "Months with missing daily observations:",
    len(incomplete_months)
)

print(
    "\nIncomplete months:"
)

print(
    incomplete_months[
        [
            "DATEPRD",
            "EXPECTED_DAYS",
            "TOTAL_OBSERVATIONS",
            "MISSING_OBSERVATIONS"
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# IDENTIFY MISSING PRODUCTION DATES - F-14 H
# --------------------------------------------------

# Get the actual recorded production dates
recorded_dates = pd.DatetimeIndex(
    f14_data["DATEPRD"].drop_duplicates()
)

# Generate all calendar dates within the available data period
expected_dates = pd.date_range(
    start=f14_data["DATEPRD"].min(),
    end=f14_data["DATEPRD"].max(),
    freq="D"
)

# Identify dates without production records
missing_dates = expected_dates.difference(recorded_dates)

# Convert missing dates into a DataFrame
missing_dates_df = pd.DataFrame({
    "MISSING_DATE": missing_dates
})

# Extract year and month
missing_dates_df["YEAR"] = (
    missing_dates_df["MISSING_DATE"].dt.year
)

missing_dates_df["MONTH"] = (
    missing_dates_df["MISSING_DATE"].dt.month
)

# Display missing date information
print("\nMISSING PRODUCTION DATE ANALYSIS - F-14 H")
print("-----------------------------------------")

print("Total missing dates:", len(missing_dates_df))

print("\nMissing dates:")
print(missing_dates_df.to_string(index=False))

# Summarise missing dates by year and month
missing_dates_summary = (
    missing_dates_df.groupby(["YEAR", "MONTH"])
    .size()
    .reset_index(name="MISSING_DAYS")
)

print("\nMISSING DATES BY MONTH")
print("---------------------")

print(missing_dates_summary.to_string(index=False))



# --------------------------------------------------
# CANDIDATE DECLINE MODELLING PERIOD ANALYSIS
# F-14 H: JANUARY 2013 - JUNE 2016
# --------------------------------------------------

# Select candidate period
candidate_data = f14_data[
    (f14_data["DATEPRD"] >= "2013-01-01") &
    (f14_data["DATEPRD"] <= "2016-06-30")
].copy()

# Calculate production statistics
total_records = len(candidate_data)

positive_records = (
    candidate_data["BORE_OIL_VOL"] > 0
).sum()

zero_records = (
    candidate_data["BORE_OIL_VOL"] == 0
).sum()

# Generate expected calendar dates
expected_candidate_dates = pd.date_range(
    start="2013-01-01",
    end="2016-06-30",
    freq="D"
)

# Identify missing dates
recorded_candidate_dates = pd.DatetimeIndex(
    candidate_data["DATEPRD"].drop_duplicates()
)

missing_candidate_dates = (
    expected_candidate_dates.difference(
        recorded_candidate_dates
    )
)

# Display results
print("\nCANDIDATE MODELLING PERIOD ANALYSIS")
print("-----------------------------------")

print("Period: January 2013 - June 2016")
print("Expected calendar days:",
      len(expected_candidate_dates))

print("Total recorded observations:",
      total_records)

print("Positive production records:",
      positive_records)

print("Zero production records:",
      zero_records)

print("Missing dates:",
      len(missing_candidate_dates))

print("Average positive production:",
      round(
          candidate_data.loc[
              candidate_data["BORE_OIL_VOL"] > 0,
              "BORE_OIL_VOL"
          ].mean(),
          2
      ))



# -----------------------------------------
# MONTHLY PRODUCTION ANALYSIS - CANDIDATE PERIOD
# -----------------------------------------

candidate_series = (
    candidate_data.set_index("DATEPRD")["BORE_OIL_VOL"]
    .sort_index()
)

monthly_candidate = pd.DataFrame({
    "AVERAGE_POSITIVE_PRODUCTION": (
        candidate_series.where(candidate_series > 0)
        .resample("MS").mean()
    ),
    "POSITIVE_RECORDS": (
        candidate_series.gt(0).resample("MS").sum()
    ),
    "ZERO_RECORDS": (
        candidate_series.eq(0).resample("MS").sum()
    ),
    "TOTAL_RECORDS": candidate_series.resample("MS").count()
}).reset_index()

monthly_candidate["MISSING_DATES"] = (
    monthly_candidate["DATEPRD"].dt.days_in_month
    - monthly_candidate["TOTAL_RECORDS"]
)

print("\nMONTHLY CANDIDATE PERIOD ANALYSIS")
print("---------------------------------")
print(monthly_candidate.to_string(index=False))

# Plot monthly positive production
plt.figure(figsize=(14, 6))

plt.plot(
    monthly_candidate["DATEPRD"],
    monthly_candidate["AVERAGE_POSITIVE_PRODUCTION"],
    marker="o",
    markersize=3,
    linewidth=1.5
)

plt.title("F-14 H - Monthly Average Positive Production (2013-2016)")
plt.xlabel("Date")
plt.ylabel("Average Positive Oil Production")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "f14_h_candidate_period_production.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()



# -----------------------------------------
# PRELIMINARY EXPONENTIAL DECLINE MODEL
# -----------------------------------------

# Remove months without positive production averages
model_data = monthly_candidate.dropna(
    subset=["AVERAGE_POSITIVE_PRODUCTION"]
).copy()

# Calculate elapsed time in days
model_data["DAYS"] = (
    model_data["DATEPRD"] - model_data["DATEPRD"].min()
).dt.days

# Log-transform production
model_data["LOG_PRODUCTION"] = np.log(
    model_data["AVERAGE_POSITIVE_PRODUCTION"]
)

# Fit a straight line to log production
slope, intercept = np.polyfit(
    model_data["DAYS"],
    model_data["LOG_PRODUCTION"],
    1
)

# Calculate predicted production
model_data["PREDICTED_PRODUCTION"] = np.exp(
    intercept + slope * model_data["DAYS"]
)

# Calculate R-squared on the log scale
actual_log = model_data["LOG_PRODUCTION"]
predicted_log = intercept + slope * model_data["DAYS"]

ss_res = np.sum((actual_log - predicted_log) ** 2)
ss_tot = np.sum((actual_log - actual_log.mean()) ** 2)

r_squared = 1 - (ss_res / ss_tot)

# Calculate decline rates
nominal_daily_decline = -slope

effective_annual_decline = (
    1 - np.exp(-nominal_daily_decline * 365.25)
) * 100

print("\nPRELIMINARY EXPONENTIAL DECLINE RESULTS")
print("---------------------------------------")
print("Initial estimated production:", round(np.exp(intercept), 2))
print("Nominal daily decline rate:", round(nominal_daily_decline, 6))
print("Effective annual decline rate (%):", round(effective_annual_decline, 2))
print("Log-scale R-squared:", round(r_squared, 4))

# Plot observed and fitted production
plt.figure(figsize=(14, 6))

plt.scatter(
    model_data["DATEPRD"],
    model_data["AVERAGE_POSITIVE_PRODUCTION"],
    label="Observed monthly average",
    s=25
)

plt.plot(
    model_data["DATEPRD"],
    model_data["PREDICTED_PRODUCTION"],
    color="red",
    linewidth=2,
    label="Exponential decline fit"
)

plt.title("F-14 H - Preliminary Exponential Decline Model")
plt.xlabel("Date")
plt.ylabel("Average Positive Oil Production")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "f14_h_exponential_decline_fit.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# -----------------------------------------
# EXPONENTIAL DECLINE MODEL EVALUATION
# -----------------------------------------

actual = model_data["AVERAGE_POSITIVE_PRODUCTION"]
predicted = model_data["PREDICTED_PRODUCTION"]

# Calculate residuals
model_data["RESIDUALS"] = actual - predicted

# Evaluation metrics
mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(mean_squared_error(actual, predicted))

r2_original = r2_score(actual, predicted)

print("\nEXPONENTIAL DECLINE MODEL EVALUATION")
print("------------------------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R-squared (original scale):", round(r2_original, 4))
print("R-squared (log scale):", round(r_squared, 4))


# -----------------------------------------
# RESIDUAL ANALYSIS
# -----------------------------------------

print("\nRESIDUAL SUMMARY")
print("----------------")
print(model_data["RESIDUALS"].describe().round(2))

# Residual plot
plt.figure(figsize=(14, 5))

plt.scatter(
    model_data["DATEPRD"],
    model_data["RESIDUALS"],
    s=30
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--",
    label="Zero residual"
)

plt.title("F-14 H - Exponential Decline Model Residuals")
plt.xlabel("Date")
plt.ylabel("Residual (Actual - Predicted)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "f14_h_exponential_residuals.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# --------------------------------
# HYPERBOLIC DECLINE CURVE MODEL
# --------------------------------

def hyperbolic_decline(t, qi, Di, b):
    return qi / ((1 + b * Di * t) ** (1 / b))

# Fit the hyperbolic decline model

time = model_data["DAYS"].values

actual = model_data["AVERAGE_POSITIVE_PRODUCTION"].values

parameters, covariance = curve_fit(
    hyperbolic_decline,
    time,
    actual,
    p0=[1037, 0.0018, 0.5],
    bounds=([0, 0, 0.01], [np.inf, 1, 2]),
    maxfev=20000
)

# Extract fitted parameters

qi_hyper, Di_hyper, b_hyper = parameters

# Generate predicted production

hyperbolic_predicted = hyperbolic_decline(
    time,
    qi_hyper,
    Di_hyper,
    b_hyper
)
# Calculate hyperbolic model performance

hyper_mae = mean_absolute_error(actual, hyperbolic_predicted)

hyper_rmse = np.sqrt(
    mean_squared_error(actual, hyperbolic_predicted)
)

hyper_r2 = r2_score(actual, hyperbolic_predicted)

hyper_log_r2 = r2_score(
    np.log(actual),
    np.log(hyperbolic_predicted)
)

print("\nHYPERBOLIC DECLINE MODEL RESULTS")
print("--------------------------------")

print(f"Initial estimated production: {qi_hyper:.2f}")
print(f"Initial nominal decline rate: {Di_hyper:.6f}")
print(f"Hyperbolic exponent (b): {b_hyper:.4f}")

print(f"MAE: {hyper_mae:.2f}")
print(f"RMSE: {hyper_rmse:.2f}")
print(f"R-squared (original scale): {hyper_r2:.4f}")
print(f"R-squared (log scale): {hyper_log_r2:.4f}")

# COMPARE EXPONENTIAL AND HYPERBOLIC MODELS
# ------------------------------------------

plt.figure(figsize=(12, 6))

plt.scatter(
    model_data["DATEPRD"],
    model_data["AVERAGE_POSITIVE_PRODUCTION"],
    label="Actual Production",
    color="black",
    s=35
)

plt.plot(
    model_data["DATEPRD"],
    model_data["PREDICTED_PRODUCTION"],
    label="Exponential Decline",
    linewidth=2
)

plt.plot(
    model_data["DATEPRD"],
    hyperbolic_predicted,
    label="Hyperbolic Decline",
    linewidth=2,
    linestyle="--"
)

plt.title("F-14 H: Exponential vs Hyperbolic Decline")
plt.xlabel("Date")
plt.ylabel("Average Positive Oil Production")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "f14_h_exponential_vs_hyperbolic.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# RESIDUAL COMPARISON
actual = model_data["AVERAGE_POSITIVE_PRODUCTION"].values

# Calculate residuals
model_data["EXPONENTIAL_RESIDUAL"] = (
    actual - model_data["PREDICTED_PRODUCTION"].values
)

model_data["HYPERBOLIC_RESIDUAL"] = (
    actual - hyperbolic_predicted
)

# Display residual summary
print("\nRESIDUAL COMPARISON")
print("-------------------")

print("\nExponential Model:")
print(model_data["EXPONENTIAL_RESIDUAL"].describe())

print("\nHyperbolic Model:")
print(model_data["HYPERBOLIC_RESIDUAL"].describe())

# RESIDUAL PLOT COMPARISON
plt.figure(figsize=(12, 6))

plt.axhline(
    y=0,
    color="black",
    linestyle="--",
    linewidth=1
)

plt.plot(
    model_data["DATEPRD"],
    model_data["EXPONENTIAL_RESIDUAL"],
    label="Exponential Residuals",
    marker="o",
    markersize=4
)

plt.plot(
    model_data["DATEPRD"],
    model_data["HYPERBOLIC_RESIDUAL"],
    label="Hyperbolic Residuals",
    marker="s",
    markersize=4,
    linestyle="--"
)

plt.title("F-14 H: Exponential vs Hyperbolic Residuals")
plt.xlabel("Date")
plt.ylabel("Residual (Actual - Predicted)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "f14_h_residual_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# CROSS-WELL PRODUCTION DECLINE COMPARISON

annual_well_production = (
    df.groupby(
        ["WELL_BORE_CODE", df["DATEPRD"].dt.year]
    )["BORE_OIL_VOL"]
    .mean()
    .reset_index()
)

annual_well_production.columns = [
    "WELL_BORE_CODE",
    "YEAR",
    "ANNUAL_AVERAGE_OIL_PRODUCTION"
]

print("\nCROSS-WELL ANNUAL PRODUCTION COMPARISON")
print("---------------------------------------")
print(annual_well_production.to_string(index=False))


# ============================================================
# SAVE PRODUCTION DECLINE ANALYSIS TABLES
# ============================================================

# 1. Well production summary
well_summary.to_csv(
    TABLES_DIR / "well_production_summary.csv",
    index=False
)

# 2. Annual production summary for all wells
annual_summary.to_csv(
    TABLES_DIR / "annual_production_summary.csv",
    index=False
)

# 3. F-14 H monthly production summary
monthly_summary.to_csv(
    TABLES_DIR / "f14_h_monthly_production_summary.csv",
    index=False
)

# 4. F-14 H missing production dates summary
missing_dates_summary.to_csv(
    TABLES_DIR / "f14_h_missing_dates_summary.csv",
    index=False
)

# 5. F-14 H candidate period monthly production data
monthly_candidate.to_csv(
    TABLES_DIR / "f14_h_candidate_period_monthly_data.csv",
    index=False
)

# 6. Exponential and hyperbolic decline model comparison
model_comparison = pd.DataFrame({
    "Model": ["Exponential", "Hyperbolic"],
    "MAE": [mae, hyper_mae],
    "RMSE": [rmse, hyper_rmse],
    "R2_Original_Scale": [r2_original, hyper_r2],
    "R2_Log_Scale": [r_squared, hyper_log_r2]
})

model_comparison.to_csv(
    TABLES_DIR / "f14_h_decline_model_comparison.csv",
    index=False
)
print("\nMODEL_DATA COLUMN NAMES")
print(model_data.columns.tolist())

# 7. F-14 H actual and predicted production values
# 7. F-14 H actual and predicted production values

prediction_results = model_data[
    [
        "DATEPRD",
        "AVERAGE_POSITIVE_PRODUCTION",
        "DAYS",
        "PREDICTED_PRODUCTION",
        "EXPONENTIAL_RESIDUAL",
        "HYPERBOLIC_RESIDUAL"
    ]
].copy()

prediction_results.to_csv(
    TABLES_DIR / "f14_h_decline_model_predictions.csv",
    index=False
)

print("\nAll production decline analysis tables saved successfully.")


