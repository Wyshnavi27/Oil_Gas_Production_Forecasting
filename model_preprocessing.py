
# Import pandas for data manipulation
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os

# Load the prepared training dataset
train_df = pd.read_csv(
    "data/processed/ml_datasets/train_dataset.csv"
)

# Load the prepared testing dataset
test_df = pd.read_csv(
    "data/processed/ml_datasets/test_dataset.csv"
)

# Separate input features from the target variable
X_train = train_df.drop(
    columns=["TARGET_OIL_VOL", "DATEPRD"]
)

X_test = test_df.drop(
    columns=["TARGET_OIL_VOL", "DATEPRD"]
)

# Extract the target variable
y_train = train_df["TARGET_OIL_VOL"]
y_test = test_df["TARGET_OIL_VOL"]



# Identify numerical input features
numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Identify categorical input features
categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# Display numerical features
print("Numerical Features:")
print(numerical_features)

# Display categorical features
print("\nCategorical Features:")
print(categorical_features)

# Display the total number of features in each group
print("\nNumber of numerical features:", len(numerical_features))
print("Number of categorical features:", len(categorical_features))


# Check missing values in numerical features
print("Missing values in numerical features:")
print(
    X_train[numerical_features]
    .isna()
    .sum()
)

# Check missing values in categorical features
print("\nMissing values in categorical features:")
print(
    X_train[categorical_features]
    .isna()
    .sum()
)


# Create a numerical imputer using the median strategy
numerical_imputer = SimpleImputer(strategy="median")

#Create a categorical encoder using One Hot Encoding
categorical_encoder = OneHotEncoder(handle_unknown="ignore")

#Combine numerical and categorical transformations
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_imputer, numerical_features),
        ("cat", categorical_encoder, categorical_features)
    ]
)


# Create a machine learning preprocessing pipeline
preprocessing_pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor)
    ]
)

#Fit the preprocessing pipeline on training data and transform it
X_train_processed = preprocessing_pipeline.fit_transform(X_train)

# Transform testing data using preprocessing rules learned from training data
X_test_processed = preprocessing_pipeline.transform(X_test)

# Display the shapes of the processed training and testing datasets
print("Processed training data shape:", X_train_processed.shape)
print("Processed testing data shape:", X_test_processed.shape)

# Check for missing values in the processed training data
print("Missing values in processed training data:",
      pd.DataFrame(X_train_processed).isna().sum().sum())

# Check for missing values in the processed testing data
print("Missing values in processed testing data:",
      pd.DataFrame(X_test_processed).isna().sum().sum())

# Display the shapes of the training and testing target variables
print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)

# Retrieve feature names generated during preprocessing
processed_feature_names = preprocessing_pipeline.get_feature_names_out()

# Display the generated feature names
print("Processed feature names:")
print(processed_feature_names)

# Display unique well categories in the training dataset
print("Training well categories:")
print(X_train["WELL_BORE_CODE"].unique())

# Display unique well categories in the testing dataset
print("\nTesting well categories:")
print(X_test["WELL_BORE_CODE"].unique())

# Convert processed training features into a pandas DataFrame
X_train_processed_df = pd.DataFrame(
    X_train_processed,
    columns=processed_feature_names,
    index=X_train.index
)

# Convert processed testing features into a pandas DataFrame
X_test_processed_df = pd.DataFrame(
    X_test_processed,
    columns=processed_feature_names,
    index=X_test.index
)

# Display the shapes of the processed pandas DataFrames
print("Processed training DataFrame shape:", X_train_processed_df.shape)
print("Processed testing DataFrame shape:", X_test_processed_df.shape)

# Add the target variable to the processed training DataFrame
X_train_processed_df["TARGET_OIL_VOL"] = y_train

# Add the target variable to the processed testing DataFrame
X_test_processed_df["TARGET_OIL_VOL"] = y_test

# Display the final training and testing dataset shapes
print("Final training dataset shape:", X_train_processed_df.shape)
print("Final testing dataset shape:", X_test_processed_df.shape)

# Create the directory for saving processed machine learning datasets
os.makedirs("data/processed/ml_datasets", exist_ok=True)

# Preserve dates as metadata in the processed training dataset
X_train_processed_df["DATEPRD"] = train_df["DATEPRD"]

# Preserve dates as metadata in the processed testing dataset
X_test_processed_df["DATEPRD"] = test_df["DATEPRD"]

# Save the processed training dataset
X_train_processed_df.to_csv(
    "data/processed/ml_datasets/train_dataset_processed.csv",
    index=False
)

# Save the processed testing dataset
X_test_processed_df.to_csv(
    "data/processed/ml_datasets/test_dataset_processed.csv",
    index=False
)

# Confirm that the processed datasets have been saved
print("\nProcessed datasets saved successfully!")

# Load the saved processed training dataset
saved_train_df = pd.read_csv(
    "data/processed/ml_datasets/train_dataset_processed.csv"
)

# Load the saved processed testing dataset
saved_test_df = pd.read_csv(
    "data/processed/ml_datasets/test_dataset_processed.csv"
)

# Display the saved dataset shapes
print("Saved training dataset shape:", saved_train_df.shape)
print("Saved testing dataset shape:", saved_test_df.shape)

# Check whether the date columns are present
print("\nTraining date column exists:", "DATEPRD" in saved_train_df.columns)
print("Testing date column exists:", "DATEPRD" in saved_test_df.columns)