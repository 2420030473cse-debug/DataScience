
# -----------------------------------------
# CODVEDA INTERNSHIP
# LEVEL 1 - TASK 3
# EXPLORATORY DATA ANALYSIS (EDA)
# -----------------------------------------

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Step 2: Create output folder
os.makedirs("outputs", exist_ok=True)

# Step 3: Load dataset
df = pd.read_csv("data/churn-bigml-80.csv")

print("DATASET LOADED SUCCESSFULLY")
print("--------------------------------")

# Step 4: Display first five rows
print("\nFirst 5 rows:")
print(df.head())

# Step 5: Display dataset information
print("\nDataset Information:")
df.info()

# Step 6: Find number of rows and columns
print("\nDataset Shape:")
print(df.shape)

# Step 7: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 8: Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Step 9: Calculate statistical measures
print("\nStatistical Summary:")
print(df.describe())

# Save statistical summary
df.describe().to_csv("outputs/statistical_summary.csv")

# Step 10: Calculate mean, median and mode
numeric_data = df.select_dtypes(include=np.number)

print("\nMean:")
print(numeric_data.mean())

print("\nMedian:")
print(numeric_data.median())

print("\nMode:")
print(numeric_data.mode().iloc[0])

print("\nStandard Deviation:")
print(numeric_data.std())

# Step 11: Customer churn distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.savefig("outputs/churn_distribution.png")
plt.show()

# Step 12: Analyze customer day minutes
plt.figure(figsize=(7, 4))
plt.hist(df["Total day minutes"], bins=20)
plt.title("Distribution of Total Day Minutes")
plt.xlabel("Total Day Minutes")
plt.ylabel("Number of Customers")
plt.savefig("outputs/day_minutes_distribution.png")
plt.show()

# Step 13: Analyze customer service calls
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="Customer service calls")
plt.title("Customer Service Calls")
plt.xlabel("Number of Service Calls")
plt.ylabel("Number of Customers")
plt.savefig("outputs/customer_service_calls.png")
plt.show()

# Step 14: Churn based on international plan
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="International plan", hue="Churn")
plt.title("Churn Based on International Plan")
plt.xlabel("International Plan")
plt.ylabel("Number of Customers")
plt.savefig("outputs/international_plan_churn.png")
plt.show()

correlation_data = numeric_data.copy()
correlation_data["Churn"] = df["Churn"].astype(int)

correlation = correlation_data.corr()

print("\nCorrelation Matrix:")
print(correlation)

correlation.to_csv("outputs/correlation_matrix.csv")

plt.figure(figsize=(12, 8))
sns.heatmap(correlation, annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("outputs/correlation_heatmap.png")
plt.show()

churn_by_calls = df.groupby("Customer service calls")["Churn"].mean()

print("\nChurn Rate Based on Customer Service Calls:")
print(churn_by_calls)

churn_by_calls.to_csv("outputs/churn_by_service_calls.csv")

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Check the outputs folder for graphs and results.")
