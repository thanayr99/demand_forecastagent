# app.py

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from forecast_agent import forecast_sales
from explain_agent import explain_forecast

st.set_page_config(page_title="AI Demand Forecast Agent", layout="wide")

# 🎯 App Title
st.title("🧠 Demand Forecast & Explainability Agent")
st.write("Predict future sales and understand the reasons behind demand changes.")

# 🧩 User Inputs
col1, col2, col3 = st.columns(3)
with col1:
    store_id = st.number_input("🏬 Store ID", min_value=1, max_value=45, value=1)
with col2:
    dept_id = st.number_input("📦 Department ID", min_value=1, max_value=99, value=1)
with col3:
    days = st.number_input("📅 Days to Predict", min_value=7, max_value=90, value=30)

if st.button("🚀 Generate Forecast"):
    with st.spinner("Analyzing data and forecasting... ⏳"):
        avg_sales, forecast = forecast_sales(store_id, dept_id, days)

        if avg_sales is None:
            st.error("No data found for this store/department combination.")
        else:
            # Display forecast results
            st.success(f"📈 Predicted average weekly sales for next {days} days: **${avg_sales:,.2f}**")

            # Plot forecasted sales
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(np.arange(1, len(forecast) + 1), forecast, label="Forecasted Sales", linewidth=2)
            ax.set_xlabel("Days Ahead")
            ax.set_ylabel("Predicted Weekly Sales ($)")
            ax.set_title(f"Store {store_id} | Dept {dept_id} | {days}-Day Forecast")
            ax.grid(True)
            ax.legend()
            st.pyplot(fig)

            # Generate AI explanation
            context_factors = {
                "Season": "Possible holiday or festival season",
                "Fuel_Price": "Stable fuel price trend",
                "Temperature": "Average seasonal temperature",
                "Economic_Trend": "Steady inflation and unemployment rates"
            }
            explanation = explain_forecast(store_id, dept_id, avg_sales, context_factors)

            # Show explanation
            st.subheader("🧠 AI Explanation")
            st.write(explanation)
