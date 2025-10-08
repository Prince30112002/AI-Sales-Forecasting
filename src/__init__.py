import pandas as pd

# Correct path to your CSV file
df = pd.read_csv("data/raw/features.csv")

print(df.shape)
print(df.columns)
print(df.head())
