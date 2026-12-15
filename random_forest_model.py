import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# Check the Matplotlib graphical backend
print("Matplotlib backend:", plt.get_backend())


# Load the previously processed training and testing datasets

train_df = pd.read_csv(
    "data/processed/ml_datasets/train_dataset_processed.csv"
)

test_df = pd.read_csv(
    "data/processed/ml_datasets/test_dataset_processed.csv"
)

# Display the dimensions of both datasets

print("Training dataset shape:", train_df.shape)
print("Testing dataset shape:", test_df.shape)

# Display the first five rows of the training dataset

print(train_df.head())


# Separate input features (X) and target variable (y)

X_train = train_df.drop(columns=["TARGET_OIL_VOL", "DATEPRD"])
y_train = train_df["TARGET_OIL_VOL"]

X_test = test_df.drop(columns=["TARGET_OIL_VOL", "DATEPRD"])
y_test = test_df["TARGET_OIL_VOL"]

# Display the dimensions of input features and target variables

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# Display the input feature names

print("\nInput features:")
print(X_train.columns.tolist())


# Check whether training and testing features have matching columns

print("Do training and testing features match?",
      X_train.columns.equals(X_test.columns))

# Check for missing values

print("\nMissing values in training features:", X_train.isnull().sum().sum())
print("Missing values in testing features:", X_test.isnull().sum().sum())

# Check target variable statistics

print("\nTraining target statistics:")
print(y_train.describe())


# Initialize the Random Forest Regression model

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

# Train the Random Forest model using training data

rf_model.fit(X_train, y_train)

# Display training completion message

print("Random Forest model training completed successfully!")


# Check the date ranges

print("\nTraining date range:")
print(train_df["DATEPRD"].min(), "to", train_df["DATEPRD"].max())

print("\nTesting date range:")
print(test_df["DATEPRD"].min(), "to", test_df["DATEPRD"].max())


# Generate oil production predictions using the trained model

y_pred = rf_model.predict(X_test)

# Display the first ten predicted values

print("First 10 predicted oil production values:")
print(y_pred[:10])

# Display the first ten actual values

print("\nFirst 10 actual oil production values:")
print(y_test.iloc[:10].values)


# Calculate Mean Absolute Error

mae = mean_absolute_error(y_test, y_pred)

# Calculate Root Mean Squared Error

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

# Calculate R-squared score

r2 = r2_score(y_test, y_pred)

# Display Random Forest evaluation results

print("\nRandom Forest Model Performance")
print("--------------------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# Plot actual versus predicted oil production

plt.figure(figsize=(10, 6))

plt.plot(
    y_test.values[:200],
    label="Actual Oil Production",
    color="blue"
)

plt.plot(
    y_pred[:200],
    label="Predicted Oil Production",
    color="red"
)

plt.title("Random Forest - Actual vs Predicted Oil Production")
plt.xlabel("Test Observations")
plt.ylabel("Oil Production (bpd)")
plt.legend()
plt.grid(True)

plt.show()


# Calculate residuals between actual and predicted production

residuals = y_test.values - y_pred

# Plot residuals against predicted production

plt.figure(figsize=(10, 6))

plt.scatter(y_pred, residuals, alpha=0.5)

# Add horizontal reference line at zero

plt.axhline(y=0, color="red", linestyle="--")

plt.title("Random Forest - Residual Analysis")
plt.xlabel("Predicted Oil Production (bpd)")
plt.ylabel("Residuals (bpd)")
plt.grid(True)

plt.show()


# Identify zero-production observations in the testing dataset

zero_actual_count = (y_test == 0).sum()

# Calculate the percentage of zero-production observations

zero_actual_percentage = (zero_actual_count / len(y_test)) * 100

# Display the results

print("Zero actual production records:", zero_actual_count)

print("Percentage of zero production records:",
      zero_actual_percentage)

# Check whether the diagonal residual pattern comes from zero production

zero_residuals = residuals[y_test.values == 0]

print("\nFirst 10 residuals where actual production is zero:")
print(zero_residuals[:10])


# Separate zero and non-zero actual production observations

zero_mask = (y_test.values == 0)
nonzero_mask = (y_test.values > 0)

# Calculate prediction errors for zero-production observations

zero_mae = mean_absolute_error(
    y_test.values[zero_mask],
    y_pred[zero_mask]
)

# Calculate prediction errors for non-zero production observations

nonzero_mae = mean_absolute_error(
    y_test.values[nonzero_mask],
    y_pred[nonzero_mask]
)

# Display the comparison

print("\nPerformance by Production Category")
print("----------------------------------")

print("Zero production MAE:", zero_mae)
print("Non-zero production MAE:", nonzero_mae)

print("\nAverage prediction for zero-production records:",
      y_pred[zero_mask].mean())

print("\nAverage prediction for non-zero production records:",
      y_pred[nonzero_mask].mean())


# Calculate feature importance from the trained Random Forest model

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf_model.feature_importances_
})

# Sort features according to their importance

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

# Display the top 15 most important features

print("\nTop 15 Important Features:")
print(feature_importance.head(15))


# Select the top 15 important features

top_features = feature_importance.head(15)

# Create a horizontal bar chart

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

# Display the most important feature at the top

plt.gca().invert_yaxis()

# Add chart labels and title

plt.title("Random Forest - Top 15 Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.show()


# Identify all unique production dates in chronological order
unique_dates = sorted(train_df["DATEPRD"].unique())

# Determine the date-based 80% training split
date_split_index = int(len(unique_dates) * 0.80)

# Identify the first validation date
split_date = unique_dates[date_split_index]

# Divide datasets using the selected production date
train_mask = train_df["DATEPRD"] < split_date
val_mask = train_df["DATEPRD"] >= split_date

# Create training and validation features
X_train_tuning = X_train.loc[train_mask].copy()
X_val = X_train.loc[val_mask].copy()

# Create training and validation targets
y_train_tuning = y_train.loc[train_mask].copy()
y_val = y_train.loc[val_mask].copy()

# Display the dataset shapes
print("\nTraining data for tuning:", X_train_tuning.shape)
print("Validation data:", X_val.shape)
print("Training target:", y_train_tuning.shape)
print("Validation target:", y_val.shape)

# Verify chronological separation
print("\nLast training date:",
      train_df.loc[train_mask, "DATEPRD"].max())

print("First validation date:",
      train_df.loc[val_mask, "DATEPRD"].min())

print("First final test date:",
      test_df["DATEPRD"].iloc[0])

# Verify that training and validation dates do not overlap
training_dates = set(train_df.loc[train_mask, "DATEPRD"])
validation_dates = set(train_df.loc[val_mask, "DATEPRD"])
overlapping_dates = training_dates.intersection(validation_dates)

print("\nNumber of overlapping dates:", len(overlapping_dates))


# Create an empty list to store hyperparameter tuning results
tuning_results = []
# Define a reusable function to train and evaluate Random Forest models
def evaluate_random_forest(n_estimators, max_depth,
                           min_samples_split, min_samples_leaf):

    # Initialize the Random Forest model
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )

    # Train the model using the training dataset
    model.fit(X_train_tuning, y_train_tuning)

    # Generate predictions using the validation dataset
    predictions = model.predict(X_val)

    # Calculate Mean Absolute Error
    mae = mean_absolute_error(y_val, predictions)

    # Calculate Root Mean Squared Error
    mse = mean_squared_error(y_val, predictions)
    rmse = np.sqrt(mse)

    # Store hyperparameters and evaluation results
    tuning_results.append({
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "MAE": mae,
        "RMSE": rmse
    })

    # Display model evaluation results
    print("\nRandom Forest Model Performance")
    print("--------------------------------")
    print("MAE:", mae)
    print("RMSE:", rmse)

    # Return the trained model
    return model
# Store all Random Forest candidate configurations
candidates = [

    # Candidate 1
    {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 2,
        "min_samples_leaf": 1
    },

    # Candidate 2
    {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 2,
        "min_samples_leaf": 1
    },

    # Candidate 3
    {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2
    },

    # Candidate 4
    {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2
    },

    # Candidate 5
    {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 2
    },

    # Candidate 6
    {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_split": 5,
        "min_samples_leaf": 2
    },

    # Candidate 7
    {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 10,
        "min_samples_leaf": 2
    },

    # Candidate 8
    {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 5
    },

    # Candidate 9
    {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 1
    }
]
# Create a dictionary to store all trained Random Forest models
trained_models = {}
# Iterate through all candidate configurations
for index, params in enumerate(candidates, start=1):

    # Create a candidate name
    candidate_name = f"Candidate {index}"

    # Display the candidate currently being evaluated
    print(f"\nEvaluating {candidate_name}...")

    # Train and evaluate the candidate using the reusable function
    model = evaluate_random_forest(**params)

    # Store the trained model in the dictionary
    trained_models[candidate_name] = model

# Convert all candidate evaluation results into a DataFrame
results_df = pd.DataFrame(tuning_results)

# Add candidate names to the results
results_df.insert(
    0,
    "Model",
    [f"RF Candidate {i}" for i in range(1, len(results_df) + 1)]
)

# Sort candidates by MAE in ascending order
results_df = results_df.sort_values(by="MAE")

# Save Random Forest hyperparameter tuning results
tuning_output_path = Path("results/forecasting/tables/random_forest_tuning_results.csv")
results_df.to_csv(tuning_output_path, index=False)

print("\nRandom Forest tuning results saved successfully.")

# Display the final comparison table
print("\nRandom Forest Hyperparameter Tuning Results")
print("-------------------------------------------")
print(results_df.to_string(index=False))

# Initialize the final Random Forest model using the best hyperparameters
final_rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)
# Train the final Random Forest model using the complete training dataset
final_rf_model.fit(X_train, y_train)

# Display training completion message
print("\nFinal Random Forest Model Training Completed!")
# Generate oil production predictions using the final Random Forest model
final_predictions = final_rf_model.predict(X_test)


# Export tuned Random Forest predictions for Power BI

from pathlib import Path

# Load original test data for date and well information
test_metadata_df = pd.read_csv(
    "data/processed/ml_datasets/test_dataset.csv"
)

# Prepare prediction results
rf_results = pd.DataFrame({
    "DATEPRD": test_metadata_df["DATEPRD"],
    "WELL_BORE_CODE": test_metadata_df["WELL_BORE_CODE"],
    "Actual_Oil": y_test.reset_index(drop=True),
    "Predicted_Oil": final_predictions
})

# Save prediction results
output_path = Path(
    "results/forecasting/tables/random_forest_predictions.csv"
)

rf_results.to_csv(output_path, index=False)

print("\nTuned Random Forest predictions exported successfully.")
print(rf_results.head())


# Display the first 10 predictions
print("\nFirst 10 Final Random Forest Predictions:")
print(final_predictions[:10])

# Calculate Mean Absolute Error
final_mae = mean_absolute_error(y_test, final_predictions)

# Calculate Mean Squared Error
final_mse = mean_squared_error(y_test, final_predictions)

# Calculate Root Mean Squared Error
final_rmse = np.sqrt(final_mse)

# Calculate R-squared score
final_r2 = r2_score(y_test, final_predictions)

# Display final model performance
print("\nFinal Random Forest Model Performance")
print("--------------------------------------")
print("MAE:", final_mae)
print("MSE:", final_mse)
print("RMSE:", final_rmse)
print("R2 Score:", final_r2)

# Plot actual vs predicted oil production for the final Random Forest model
plt.figure(figsize=(12, 6))

# Plot actual oil production
plt.plot(y_test.values[:200], label="Actual Oil Production")

# Plot predicted oil production
plt.plot(final_predictions[:200], label="Predicted Oil Production")

# Add chart title and axis labels
plt.title("Final Random Forest: Actual vs Predicted Oil Production")
plt.xlabel("Test Observations")
plt.ylabel("Oil Production (bbl/day)")

# Add legend and grid
plt.legend()
plt.grid(True)

# Display the plot
# Save final Random Forest forecasting figure
plt.tight_layout()

plt.savefig(
    "results/forecasting/figures/random_forest_actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Calculate residuals for the final Random Forest model
final_residuals = y_test.values - final_predictions

# Display the first 10 residual values
print("\nFirst 10 Final Random Forest Residuals:")
print(final_residuals[:10])

# Plot residuals against predicted oil production
plt.figure(figsize=(10, 6))

# Create the residual scatter plot
plt.scatter(final_predictions, final_residuals, alpha=0.5)

# Add a horizontal reference line at zero
plt.axhline(y=0, color="red", linestyle="--")

# Add chart title and axis labels
plt.title("Final Random Forest: Residual Analysis")
plt.xlabel("Predicted Oil Production (bbl/day)")
plt.ylabel("Residuals (bbl/day)")

# Add grid
plt.grid(True)

# Save the residual analysis figure
plt.tight_layout()
plt.savefig(
    "results/forecasting/figures/random_forest_residual_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

# Display the plot
plt.show()

# Identify zero and non-zero production observations
zero_mask = (y_test.values == 0)
nonzero_mask = (y_test.values > 0)

# Calculate tuned model MAE for zero-production observations
tuned_zero_mae = mean_absolute_error(
    y_test.values[zero_mask],
    final_predictions[zero_mask]
)

# Calculate tuned model MAE for non-zero production observations
tuned_nonzero_mae = mean_absolute_error(
    y_test.values[nonzero_mask],
    final_predictions[nonzero_mask]
)

# Display tuned model subgroup performance
print("\nTuned Random Forest: Zero vs Non-Zero Production")
print("------------------------------------------------")
print("Zero-production observations:", zero_mask.sum())
print("Non-zero production observations:", nonzero_mask.sum())
print("Zero-production MAE:", tuned_zero_mae)
print("Non-zero-production MAE:", tuned_nonzero_mae)










