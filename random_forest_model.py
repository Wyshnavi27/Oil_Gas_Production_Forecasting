import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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







