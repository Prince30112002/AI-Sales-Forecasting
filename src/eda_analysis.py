import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==============================
# Load Processed Data
# ==============================
file_path = os.path.join("data", "processed", "cleaned_features.csv")

df = pd.read_csv(file_path)
print("✅ Data Loaded for EDA!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# ==============================
# Basic Info
# ==============================
print("\n🔹 Data Summary:")
print(df.describe())
print("\n🔹 Missing Values:")
print(df.isnull().sum())

# ==============================
# Plot 1: Temperature vs Fuel Price
# ==============================
plt.figure(figsize=(8, 5))
sns.scatterplot(x="Temperature", y="Fuel_Price", data=df, alpha=0.6)
plt.title("Temperature vs Fuel Price")
plt.savefig("reports/temperature_vs_fuelprice.png")
plt.close()

# ==============================
# Plot 2: Unemployment Distribution
# ==============================
plt.figure(figsize=(8, 5))
sns.histplot(df["Unemployment"], bins=20, kde=True)
plt.title("Unemployment Distribution")
plt.savefig("reports/unemployment_distribution.png")
plt.close()

# ==============================
# Plot 3: Holiday Count by Month
# ==============================
plt.figure(figsize=(8, 5))
sns.countplot(x="Month", hue="IsHoliday", data=df)
plt.title("Holiday Distribution by Month")
plt.savefig("reports/holiday_by_month.png")
plt.close()

# ==============================
# Plot 4: Correlation Heatmap
# ==============================
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.savefig("reports/correlation_heatmap.png")
plt.close()

print("\n✅ EDA Completed Successfully!")
print("Plots saved inside 📁 'reports/' folder.")

