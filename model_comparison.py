
import matplotlib.pyplot as plt
import pandas as pd

# Model names
models = ["Naive Forecast", "Random Forest", "XGBoost"]

# MAE values from final test evaluation
mae_values = [25.4771, 65.6836, 61.5937]

# Create bar chart
plt.figure(figsize=(9, 5))

plt.bar(models, mae_values)

# Add chart title and labels
plt.title("MAE Comparison of Forecasting Models")
plt.xlabel("Forecasting Models")
plt.ylabel("Mean Absolute Error (MAE)")

# Display MAE values above each bar
for i, value in enumerate(mae_values):
    plt.text(i, value + 1, f"{value:.2f}", ha="center")

plt.tight_layout()
plt.show()


# RMSE values from final test evaluation
rmse_values = [86.5076, 97.9999, 94.0938]

# Create RMSE comparison chart
plt.figure(figsize=(9, 5))

plt.bar(models, rmse_values)

plt.title("RMSE Comparison of Forecasting Models")
plt.xlabel("Forecasting Models")
plt.ylabel("Root Mean Squared Error (RMSE)")

# Display RMSE values above each bar
for i, value in enumerate(rmse_values):
    plt.text(i, value + 1, f"{value:.2f}", ha="center")

plt.tight_layout()
plt.show()


# R-squared values from final test evaluation
r2_values = [0.9192, 0.8963, 0.9044]

# Create R-squared comparison chart
plt.figure(figsize=(9, 5))

plt.bar(models, r2_values)

plt.title("R-squared Comparison of Forecasting Models")
plt.xlabel("Forecasting Models")
plt.ylabel("R-squared Score")

# Display R-squared values above each bar
for i, value in enumerate(r2_values):
    plt.text(i, value + 0.002, f"{value:.4f}", ha="center")

plt.ylim(0, 1.05)
plt.tight_layout()
plt.show()

test_df = pd.read_csv(
    "data/processed/ml_datasets/test_dataset.csv"
)

print("Test Dataset Columns:")
print(test_df.columns.tolist())

# Create a complete model evaluation summary
model_evaluation_df = pd.DataFrame({
    "Model": [
        "Naive Forecast",
        "Random Forest",
        "XGBoost",
        "LSTM",
        "Prophet",
        "ARIMA (1,1,1)"
    ],
    "MAE": [
        25.4771,
        65.6836,
        61.5937,
        183.35,
        557.3965,
        372.6308
    ],
    "RMSE": [
        86.5076,
        97.9999,
        94.0938,
        209.02,
        609.7118,
        439.2860
    ],
    "R2": [
        0.9192,
        0.8963,
        0.9044,
        0.5285,
        -25.6675,
        -2.3993
    ],
    "Evaluation_Scope": [
        "All wells - common test set",
        "All wells - common test set",
        "All wells - common test set",
        "All wells - sequence test set",
        "F12 H only",
        "F12 H only"
    ]
})

# Display the evaluation summary
print("\nComplete Model Evaluation Summary:")
print(model_evaluation_df.to_string(index=False))

# Export model evaluation summary
model_evaluation_df.to_csv(
    "results/forecasting/tables/model_evaluation_summary.csv",
    index=False
)

print("\nModel evaluation summary exported successfully.")