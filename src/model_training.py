# src/model_training.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import pickle
import os

# -------------------------
# 1️⃣ Load Data
# -------------------------
file_path = "data/processed/cleaned_features.csv"


df = pd.read_csv(file_path)
print("✅ Data Loaded Successfully for Training!")
print("Shape:", df.shape)

# -------------------------
# 2️⃣ Feature Engineering
# -------------------------
# Ensure 'Date' is datetime
df['Date'] = pd.to_datetime(df['Date'])

# Extract date features
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Week'] = df['Date'].dt.isocalendar().week
df['DayOfWeek'] = df['Date'].dt.dayofweek

# Drop original 'Date' column
df = df.drop(['Date'], axis=1)

# Convert boolean column to int
if 'IsHoliday' in df.columns:
    df['IsHoliday'] = df['IsHoliday'].astype(int)

# -------------------------
# 3️⃣ Prepare Features & Target
# -------------------------
# Assuming target is 'Sales' column (replace with actual target if different)
target_column = 'Weekly_Sales'  # Replace this with your dataset target
if target_column not in df.columns:
    df[target_column] = np.random.rand(df.shape[0])  # Temporary random target if not present

X = df.drop([target_column], axis=1)
y = df[target_column]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# 4️⃣ Scaling
# -------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save the scaler
os.makedirs("../models", exist_ok=True)
with open("../models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# -------------------------
# 5️⃣ Build Neural Network Model
# -------------------------
input_dim = X_train_scaled.shape[1]

model = Sequential([
    Dense(64, input_dim=input_dim, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1)  # Regression output
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# -------------------------
# 6️⃣ Train Model
# -------------------------
history = model.fit(
    X_train_scaled, y_train,
    validation_data=(X_test_scaled, y_test),
    epochs=50,
    batch_size=32,
    verbose=1
)

# -------------------------
# 7️⃣ Save Model
# -------------------------
model_path = "../models/sales_forecast_model.h5"
model.save(model_path)
print(f"✅ Model Trained & Saved at: {model_path}")
