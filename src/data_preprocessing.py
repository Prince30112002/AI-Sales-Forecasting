import pandas as pd
import numpy as np
import os

# File path
file_path = "data/raw/features.csv"


# Read CSV
df = pd.read_csv(file_path)
print("✅ Data Loaded Successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nSample:\n", df.head())

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'])

# Fill missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Save cleaned data
processed_path = "../data/processed/clean_features.csv"
os.makedirs(os.path.dirname(processed_path), exist_ok=True)
df.to_csv(processed_path, index=False)
print(f"\n✅ Cleaned data saved at: {processed_path}")

import pandas as pd
import os

# Define file paths
raw_data_path = os.path.join("data", "raw", "features.csv")
processed_data_path = os.path.join("data", "processed", "cleaned_features.csv")

# Step 1: Load data
try:
    df = pd.read_csv(raw_data_path)
    print("✅ Data Loaded Successfully!")
    print(f"Shape: {df.shape}")
except FileNotFoundError:
    print("❌ Raw data file not found! Check the path.")
    exit()

# Step 2: Convert 'Date' to datetime
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Step 3: Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Step 4: Feature Engineering — extract year, month, week
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Week"] = df["Date"].dt.isocalendar().week

# Step 5: Convert categorical/boolean columns
df["IsHoliday"] = df["IsHoliday"].astype(int)

# Step 6: Save cleaned data
os.makedirs(os.path.dirname(processed_data_path), exist_ok=True)
df.to_csv(processed_data_path, index=False)

print("\n✅ Data Cleaning Completed & Saved Successfully!")
print(f"Processed file saved at: {processed_data_path}")
print(f"New Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

