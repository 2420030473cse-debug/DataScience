
# CODVEDA TECHNOLOGIES
# Level 1 - Task 2
# Data Cleaning and Preprocessing

# Step 1: Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.preprocessing import StandardScaler


# Step 2: Load dataset

df = pd.read_csv("data/churn-bigml-80.csv")

print("Dataset Loaded Successfully!")

print("\nFirst 5 Rows:")
print(df.head())


# Step 3: Understand the dataset

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)

print("\nStatistical Information:")
print(df.describe())


# Step 4: Check missing values

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())


# Step 5: Handle missing values

# Fill numerical missing values with median

for column in df.select_dtypes(include=np.number).columns:

    df[column] = df[column].fillna(df[column].median())


# Fill categorical missing values with mode

for column in df.select_dtypes(include="object").columns:

    df[column] = df[column].fillna(df[column].mode()[0])


print("\nMissing Values Handled!")


# Step 6: Remove duplicate records

print("\nDuplicate Records Before:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicate Records After:")
print(df.duplicated().sum())


# Step 7: Detect outliers using IQR

# Area code is an identifier, so exclude it.
# Churn is the target column, so exclude it too.

numeric_columns = [
    col for col in df.select_dtypes(include=np.number).columns
    if col not in ["Area code", "Churn"]
]

outlier_count = 0

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)

    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 3 * IQR

    upper = Q3 + 3 * IQR

    outliers = ((df[column] < lower) |
                (df[column] > upper))

    outlier_count += outliers.sum()

print("\nTotal Outlier Values Detected:")
print(outlier_count)


# Step 8: Remove extreme outliers

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)

    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 3 * IQR

    upper = Q3 + 3 * IQR

    df = df[
        (df[column] >= lower) &
        (df[column] <= upper)
    ]

print("\nOutlier Treatment Completed!")

print("Dataset Shape After Cleaning:")
print(df.shape)


# Step 9: Save cleaned dataset

os.makedirs("outputs", exist_ok=True)

df.to_csv("outputs/cleaned_data.csv", index=False)

print("\nCleaned Dataset Saved!")


# Step 10: Separate input and output columns

X = df.drop("Churn", axis=1)

y = df["Churn"]


# Step 11: Convert categorical values into numbers

# Convert Area code into a category

X["Area code"] = X["Area code"].astype(str)

X = pd.get_dummies(
    X,
    columns=["State", "Area code",
             "International plan", "Voice mail plan"],
    drop_first=True,
    dtype=int
)

print("\nCategorical Encoding Completed!")

print(X.head())


# Step 12: Feature scaling

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_scaled = pd.DataFrame(
    X_scaled,
    columns=X.columns
)

print("\nFeature Scaling Completed!")

print(X_scaled.head())


# Step 13: Combine features and target

final_data = X_scaled.copy()

final_data["Churn"] = y.reset_index(drop=True)

final_data.to_csv(
    "outputs/preprocessed_data.csv",
    index=False
)

print("\nPreprocessed Dataset Saved!")


# Step 14: Visualize missing values

missing = df.isnull().sum()

plt.figure(figsize=(10, 5))

missing.plot(kind="bar")

plt.title("Missing Values in Dataset")

plt.xlabel("Columns")

plt.ylabel("Missing Values")

plt.tight_layout()

plt.savefig("outputs/missing_values.png")

plt.show()


# Step 15: Visualize dataset

plt.figure(figsize=(6, 4))

df["Churn"].value_counts().plot(
    kind="bar"
)

plt.title("Customer Churn Distribution")

plt.xlabel("Churn Status")

plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig("outputs/churn_distribution.png")

plt.show()


# Step 16: Final results

print("\n========== FINAL RESULTS ==========")

print("Original Dataset Rows:", len(pd.read_csv(
    "data/churn-bigml-80.csv"
)))

print("Cleaned Dataset Rows:", len(df))

print("Missing Values:", df.isnull().sum().sum())

print("Duplicate Records:", df.duplicated().sum())

print("Final Processed Dataset Shape:", final_data.shape)

print("\nALL TASKS COMPLETED SUCCESSFULLY!")
