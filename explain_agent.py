import numpy as np
import os
import google.generativeai as genai
from dotenv import load_dotenv

# -------------------- Load Gemini API Key --------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("❌ GEMINI_API_KEY not found in .env file")

# -------------------- Configure Gemini --------------------
genai.configure(api_key=api_key)

try:
    AVAILABLE_MODELS = [m.name for m in genai.list_models()]
except Exception:
    AVAILABLE_MODELS = []

if "models/gemini-2.5-flash" in AVAILABLE_MODELS:
    MODEL_NAME = "models/gemini-2.5-flash"
elif "models/gemini-2.5-pro" in AVAILABLE_MODELS:
    MODEL_NAME = "models/gemini-2.5-pro"
else:
    MODEL_NAME = "models/gemini-flash-latest"

model = genai.GenerativeModel(model_name=MODEL_NAME)
print(f"✅ explain_agent using: {MODEL_NAME}")


# -------------------- Explanation Function --------------------
def explain_forecast(store_id, dept_id, avg_sales, metrics, forecast):
    """
    Generate an intelligent business explanation for forecast results
    using Google's Gemini 2.5 model.
    """
    if forecast is None or len(forecast) == 0:
        return "⚠️ No forecast data available to explain."

    forecast = np.array(forecast).flatten()
    start = float(np.round(forecast[0], 2))
    end = float(np.round(forecast[-1], 2))
    trend = "increasing" if end > start else "decreasing" if end < start else "stable"
    volatility = float(np.round(np.std(forecast), 2))

    metrics_summary = (
        f"MAE={metrics.get('MAE', 'NA')}, RMSE={metrics.get('RMSE', 'NA')}, "
        f"R²={metrics.get('R2', 'NA')}, Bias={metrics.get('Bias', 'NA')}"
    )

    prompt = f"""
    You are a senior retail business intelligence analyst.

    Analyze the following department-level sales forecast and provide a
    concise interpretation (4–6 lines), highlighting:
    - The trend pattern (growth, decline, or stability)
    - Likely causes (seasonal demand, economic conditions, promotions, etc.)
    - Operational or inventory implications
    - Risk factors or actionable recommendations

    Forecast Summary:
    • Store ID: {store_id}
    • Department ID: {dept_id}
    • Forecast Horizon: {len(forecast)} weeks
    • Average Predicted Weekly Sales: ${avg_sales:,.2f}
    • Trend Direction: {trend}
    • Volatility: {volatility}
    • Metrics: {metrics_summary}
    """

    try:
        response = model.generate_content(prompt)
        explanation = response.text.strip() if hasattr(response, "text") else str(response)
    except Exception as e:
        explanation = f"⚠️ Gemini explanation unavailable: {e}"

    return explanation


if __name__ == "__main__":
    fake_forecast = np.linspace(20000, 26000, 12) + np.random.randn(12) * 200
    fake_metrics = {"MAE": 950.2, "RMSE": 1210.6, "R2": 0.92, "Bias": -30.1}
    avg_sales = np.mean(fake_forecast)

    print("\n🧠 Forecast Insight:\n")
    print(explain_forecast(store_id=1, dept_id=1, avg_sales=avg_sales,
                           metrics=fake_metrics, forecast=fake_forecast))
