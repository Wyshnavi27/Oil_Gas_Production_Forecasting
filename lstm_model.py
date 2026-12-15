# Import required libraries
import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Import MinMaxScaler for feature scaling
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the processed training dataset
train_df = pd.read_csv(
    "data/processed/ml_datasets/train_dataset_processed.csv"
)

# Load the processed testing dataset
test_df = pd.read_csv(
    "data/processed/ml_datasets/test_dataset_processed.csv"
)

# Convert date columns into datetime format
train_df["DATEPRD"] = pd.to_datetime(train_df["DATEPRD"])
test_df["DATEPRD"] = pd.to_datetime(test_df["DATEPRD"])

# Display dataset shapes
print("Training Dataset Shape:", train_df.shape)
print("Testing Dataset Shape:", test_df.shape)

# Display date ranges
print("\nTraining Date Range:")
print(train_df["DATEPRD"].min(), "to", train_df["DATEPRD"].max())

print("\nTesting Date Range:")
print(test_df["DATEPRD"].min(), "to", test_df["DATEPRD"].max())

# Display column names
print("\nDataset Columns:")
print(train_df.columns.tolist())

# Separate input features and target variable

# Remove target and date columns from training inputs
X_train = train_df.drop(
    columns=["TARGET_OIL_VOL", "DATEPRD"]
)

# Extract training target
y_train = train_df["TARGET_OIL_VOL"]

# Remove target and date columns from testing inputs
X_test = test_df.drop(
    columns=["TARGET_OIL_VOL", "DATEPRD"]
)

# Extract testing target
y_test = test_df["TARGET_OIL_VOL"]


# Display shapes
print("\nInput and Target Shapes")
print("-----------------------")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# Scale input features using MinMaxScaler

# Create the scaler
scaler_X = MinMaxScaler()

# Fit on training data and transform
X_train_scaled = scaler_X.fit_transform(X_train)

# Transform testing data using the same scaler
X_test_scaled = scaler_X.transform(X_test)

# Display scaled dataset shapes
print("\nScaled Input Shapes")
print("-------------------")
print("X_train_scaled:", X_train_scaled.shape)
print("X_test_scaled:", X_test_scaled.shape)

# Scale target variable

# Create a separate scaler for oil production
scaler_y = MinMaxScaler()

# Reshape target data into a 2D format
y_train_reshaped = y_train.values.reshape(-1, 1)

# Fit and transform training target
y_train_scaled = scaler_y.fit_transform(y_train_reshaped)

# Reshape testing target
y_test_reshaped = y_test.values.reshape(-1, 1)

# Transform testing target using training scaler
y_test_scaled = scaler_y.transform(y_test_reshaped)

# Display target shapes
print("\nScaled Target Shapes")
print("--------------------")
print("y_train_scaled:", y_train_scaled.shape)
print("y_test_scaled:", y_test_scaled.shape)

# Identify the well for each observation

# Select all one-hot encoded well columns
well_columns = [
    col for col in train_df.columns
    if col.startswith("cat__WELL_BORE_CODE_")
]

# Identify the well from the one-hot encoded columns
train_df["WELL_ID"] = train_df[well_columns].idxmax(axis=1)

test_df["WELL_ID"] = test_df[well_columns].idxmax(axis=1)

# Remove the technical column prefix
train_df["WELL_ID"] = train_df["WELL_ID"].str.replace(
    "cat__WELL_BORE_CODE_", "", regex=False
)

test_df["WELL_ID"] = test_df["WELL_ID"].str.replace(
    "cat__WELL_BORE_CODE_", "", regex=False
)

# Identify the omitted well represented by all-zero values
train_df.loc[
    train_df[well_columns].sum(axis=1) == 0, "WELL_ID"
] = "NO 15/9-F-5 AH"

test_df.loc[
    test_df[well_columns].sum(axis=1) == 0, "WELL_ID"
] = "NO 15/9-F-5 AH"

# Display observations per well
print("\nTraining Observations Per Well")
print("------------------------------")
print(train_df["WELL_ID"].value_counts().sort_index())

print("\nTesting Observations Per Well")
print("----------------------------")
print(test_df["WELL_ID"].value_counts().sort_index())

# Sort training data by well and date
train_sorted = train_df.sort_values(
    by=["WELL_ID", "DATEPRD"]
).reset_index(drop=True)

# Sort testing data by well and date
test_sorted = test_df.sort_values(
    by=["WELL_ID", "DATEPRD"]
).reset_index(drop=True)


# Re-create scaled inputs in the new sorted order
X_train_sorted = scaler_X.transform(
    train_sorted[X_train.columns]
)

X_test_sorted = scaler_X.transform(
    test_sorted[X_test.columns]
)


# Re-create scaled targets in the new sorted order
y_train_sorted = scaler_y.transform(
    train_sorted[["TARGET_OIL_VOL"]].to_numpy()
)

y_test_sorted = scaler_y.transform(
    test_sorted[["TARGET_OIL_VOL"]].to_numpy()
)


# Display sorted dataset information
print("\nSorted Dataset Shapes")
print("---------------------")
print("X_train_sorted:", X_train_sorted.shape)
print("y_train_sorted:", y_train_sorted.shape)
print("X_test_sorted:", X_test_sorted.shape)
print("y_test_sorted:", y_test_sorted.shape)

print("\nFirst 5 Training Observations")
print(train_sorted[["WELL_ID", "DATEPRD"]].head())

# Define the number of observations in each sequence
sequence_length = 7

# Create empty lists to store training sequences and targets
X_train_sequences = []
y_train_sequences = []

# Process each well separately
for well in train_sorted["WELL_ID"].unique():

    # Get the row positions belonging to this well
    well_indices = train_sorted.index[
        train_sorted["WELL_ID"] == well
    ].to_numpy()

    # Extract the scaled features and targets for this well
    X_well = X_train_sorted[well_indices]
    y_well = y_train_sorted[well_indices]

    # Create sequences of seven observations
    for i in range(sequence_length - 1, len(X_well)):

        # Select seven consecutive observations
        X_train_sequences.append(
            X_well[i - sequence_length + 1:i + 1]
        )

        # Store the target associated with the final observation
        y_train_sequences.append(y_well[i])

# Convert the lists into NumPy arrays
X_train_sequences = np.array(X_train_sequences)
y_train_sequences = np.array(y_train_sequences)

# Display the resulting shapes
print("\nTraining Sequence Shapes")
print("------------------------")
print("X_train_sequences:", X_train_sequences.shape)
print("y_train_sequences:", y_train_sequences.shape)

# Create empty lists for test sequences and targets
X_test_sequences = []
y_test_sequences = []
test_sequence_metadata = []

# Process each well separately
for well in test_sorted["WELL_ID"].unique():

    # Get training and testing row positions for this well
    train_indices = train_sorted.index[
        train_sorted["WELL_ID"] == well
    ].to_numpy()

    test_indices = test_sorted.index[
        test_sorted["WELL_ID"] == well
    ].to_numpy()

    # Extract the test features and targets
    X_test_well = X_test_sorted[test_indices]
    y_test_well = y_test_sorted[test_indices]

    # Get the last six training observations, if available
    if len(train_indices) > 0:

        X_train_context = X_train_sorted[train_indices][-6:]

        # Combine training history with test observations
        X_combined = np.concatenate(
            [X_train_context, X_test_well],
            axis=0
        )

    else:
        # No training history is available for this well
        X_combined = X_test_well

    # Create seven-observation test sequences
    for i in range(sequence_length - 1, len(X_combined)):

        X_test_sequences.append(
            X_combined[i - sequence_length + 1:i + 1]
        )

        # Match the sequence with its corresponding test target
        target_index = i - (len(X_combined) - len(X_test_well))

        y_test_sequences.append(y_test_well[target_index])

        test_sequence_metadata.append({
            "DATEPRD": test_sorted.iloc[test_indices[target_index]]["DATEPRD"],
            "WELL_BORE_CODE": test_sorted.iloc[test_indices[target_index]]["WELL_ID"]
        })

# Convert lists into NumPy arrays
X_test_sequences = np.array(X_test_sequences)
y_test_sequences = np.array(y_test_sequences)

# Display test sequence shapes
print("\nTest Sequence Shapes")
print("--------------------")
print("X_test_sequences:", X_test_sequences.shape)
print("y_test_sequences:", y_test_sequences.shape)

# Build the LSTM model
model = tf.keras.Sequential([

    # Input and LSTM layer
    tf.keras.layers.Input(shape=(sequence_length, X_train_sequences.shape[2])),

    tf.keras.layers.LSTM(64),

    # Fully connected layer
    tf.keras.layers.Dense(32, activation="relu"),

    # Output layer: predict one oil production value
    tf.keras.layers.Dense(1)
])

# Display the model architecture
model.summary()

# Compile the LSTM model
model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

print("\nLSTM model compiled successfully!")

# Train the LSTM model
history = model.fit(
    X_train_sequences,
    y_train_sequences,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    shuffle=False
)

# Generate predictions using the test sequences
y_pred_scaled = model.predict(X_test_sequences)

# Convert predictions back to actual oil production values
y_pred = scaler_y.inverse_transform(y_pred_scaled)

# Convert actual test targets back to actual oil production values
y_actual = scaler_y.inverse_transform(y_test_sequences)

# Export LSTM predictions
from pathlib import Path

lstm_results = pd.DataFrame({
    "DATEPRD": [item["DATEPRD"] for item in test_sequence_metadata],
    "WELL_BORE_CODE": [item["WELL_BORE_CODE"] for item in test_sequence_metadata],
    "Actual_Oil": y_actual.flatten(),
    "Predicted_Oil": y_pred.flatten()
})

output_path = Path("results/forecasting/tables/lstm_predictions.csv")
lstm_results.to_csv(output_path, index=False)

print("\nLSTM predictions exported successfully.")
print(lstm_results.head())

# Calculate evaluation metrics
mae = mean_absolute_error(y_actual, y_pred)

mse = mean_squared_error(y_actual, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_actual, y_pred)

# Display model performance
print("\nLSTM Model Performance")
print("----------------------")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Plot training and validation loss
plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("LSTM Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    "results/forecasting/figures/lstm_training_validation_loss.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()