import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import os

# ==============================
# 🎯 PAGE CONFIGURATION
# ==============================
st.set_page_config(
    page_title="🧠 AI Sales Forecasting Dashboard",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.title("🧠 AI Sales Forecasting Dashboard")
st.write("Upload your sales feature data to predict future sales.")

# ==============================
# 📁 MODEL LOADING
# ==============================
MODEL_PATH = "../models/sales_forecast_model.h5"

@st.cache_resource
def load_trained_model():
    try:
        model = load_model(MODEL_PATH, compile=False)
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

model = load_trained_model()

# ==============================
# 📤 FILE UPLOAD SECTION
# ==============================
uploaded_file = st.file_uploader("📂 Upload feature CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        # Read and clean CSV
        df = pd.read_csv(uploaded_file)
        st.success("✅ File uploaded successfully!")

        st.subheader("📊 Uploaded Data Preview:")
        st.dataframe(df.head())

        # Ensure numeric columns only
        df_numeric = df.select_dtypes(include=[np.number])
        if df_numeric.empty:
            st.error("❌ The uploaded file must contain numeric columns only!")
        else:
            # Normalize features
            scaler = StandardScaler()
            features_scaled = scaler.fit_transform(df_numeric)

            # ==============================
            # 🔮 PREDICTION SECTION
            # ==============================
            if st.button("🚀 Predict Sales"):
                try:
                    predictions = model.predict(features_scaled)
                    df['Predicted_Sales'] = predictions

                    st.subheader("📈 Predicted Sales Results:")
                    st.dataframe(df[['Predicted_Sales']].head())

                    # Option to download
                    csv_download = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Predictions",
                        data=csv_download,
                        file_name="sales_predictions.csv",
                        mime="text/csv"
                    )
                except Exception as e:
                    st.error(f"❌ Prediction error: {e}")

    except Exception as e:
        st.error(f"❌ Error reading file: {e}")

else:
    st.info("📁 Please upload a CSV file to continue.")

# ==============================
# 🧾 FOOTER
# ==============================
st.markdown("---")
st.caption("⚙️ Developed by Prince Rajak — AI Sales Forecasting Project")
