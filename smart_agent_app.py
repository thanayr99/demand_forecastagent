# smart_intelligence_app.py — Gemini 2.5 Powered Smart Forecast Dashboard
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import os, json
from forecast_agent import forecast_sales
from explain_agent import explain_forecast
import google.generativeai as genai
from dotenv import load_dotenv

# ---------------------- SETUP ----------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("❌ GEMINI_API_KEY not found in .env file.")
    st.stop()

genai.configure(api_key=api_key)
AVAILABLE_MODELS = [m.name for m in genai.list_models()]
MODEL_NAME = (
    "models/gemini-2.5-flash"
    if "models/gemini-2.5-flash" in AVAILABLE_MODELS
    else "models/gemini-flash-latest"
)
model = genai.GenerativeModel(model_name=MODEL_NAME)

# ---------------------- PAGE CONFIG ----------------------
st.set_page_config(page_title="🧠 Smart Demand Intelligence Agent", layout="wide", page_icon="🤖")

st.markdown("""
<style>
.stApp { background-color: #0f172a; color: white; }
.main-title { text-align:center; color:#00ADB5; font-size:2.3rem; font-weight:700; margin-bottom:10px; }
.chat-bubble-user { background-color:#00ADB5; color:white; padding:10px; border-radius:10px; max-width:80%; margin-left:auto; margin-bottom:8px; }
.chat-bubble-bot { background-color:#1a2433; color:#eee; padding:10px; border-radius:10px; max-width:80%; margin-right:auto; margin-bottom:8px; }
.metric-box { background-color:#1a2433; padding:10px; border-radius:8px; margin-top:5px; }
.gemini-box { background-color:#1a2433; border-left:4px solid #00ADB5; padding:10px; border-radius:6px; margin-top:10px; color:#eee; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-title'>💬 Smart Demand Intelligence Agent</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Predict, compare, analyze, and understand your retail demand — powered by Gemini 2.5 AI.</p>", unsafe_allow_html=True)

# ---------------------- SESSION ----------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_forecasts" not in st.session_state:
    st.session_state.last_forecasts = {}

# ---------------------- HELPER FUNCTIONS ----------------------
def interpret_input(msg):
    """Extract structured forecast intent from user query using Gemini 2.5."""
    prompt = f"""
    You are a retail forecasting AI. Analyze the user's message and output a pure JSON intent object:
    {{
      "intent": "forecast" | "compare" | "explain" | "recommend",
      "store1": int,
      "dept1": int,
      "store2": int,
      "dept2": int,
      "days": int,
      "notes": "brief summary"
    }}
    Message: "{msg}"
    Return valid JSON only, no text.
    """
    try:
        res = model.generate_content(contents=prompt)
        txt = res.text.strip()
        start, end = txt.find("{"), txt.rfind("}")
        return json.loads(txt[start:end+1])
    except Exception:
        return {"intent": "forecast", "store1": 1, "dept1": 1, "days": 30}

def plot_forecast(forecasts, labels, title="Forecast Comparison"):
    fig = go.Figure()
    for label, forecast in zip(labels, forecasts):
        fig.add_trace(go.Scatter(
            y=forecast.flatten(),
            mode="lines+markers",
            name=label,
            line=dict(width=3)
        ))
    fig.update_layout(
        template="plotly_dark",
        title=title,
        height=420,
        xaxis_title="Days Ahead",
        yaxis_title="Predicted Sales ($)"
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------------- MODE SELECTOR ----------------------
mode = st.sidebar.radio("Select Mode", ["💬 Chat Assistant", "📊 Forecast Dashboard"])

# ---------------------- CHAT MODE ----------------------
if mode == "💬 Chat Assistant":
    user_input = st.chat_input("Ask about store performance, comparisons, or trends...")

    for msg in st.session_state.chat_history:
        role_class = "chat-bubble-user" if msg["role"] == "user" else "chat-bubble-bot"
        st.markdown(f"<div class='{role_class}'>{msg['content']}</div>", unsafe_allow_html=True)

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.markdown(f"<div class='chat-bubble-user'>{user_input}</div>", unsafe_allow_html=True)

        with st.spinner("Analyzing your request with Gemini... 🤖"):
            parsed = interpret_input(user_input)
            intent = parsed.get("intent", "forecast")
            store1, dept1, days = parsed.get("store1", 1), parsed.get("dept1", 1), parsed.get("days", 30)
            store2, dept2 = parsed.get("store2", None), parsed.get("dept2", 1)
            response = ""

            # FORECAST
            if intent == "forecast":
                avg, forecast, metrics = forecast_sales(store1, dept1, days)
                if avg:
                    st.session_state.last_forecasts[f"{store1}-{dept1}"] = forecast
                    explanation = explain_forecast(store1, dept1, avg, metrics, forecast)
                    response = f"""
                    📊 **Forecast: Store {store1}, Dept {dept1} ({days} days)**  
                    **Avg Weekly Sales:** ${avg:,.2f}  
                    **Metrics:** `{metrics}`  
                    🧠 **Gemini Insight:** {explanation}
                    """
                    plot_forecast([forecast], [f"Store {store1}, Dept {dept1}"])
                else:
                    response = f"⚠️ Not enough data for Store {store1}, Dept {dept1}. Try another combination."

            # COMPARE
            elif intent == "compare" and store2:
                avg1, forecast1, m1 = forecast_sales(store1, dept1, days)
                avg2, forecast2, m2 = forecast_sales(store2, dept2, days)
                if avg1 and avg2:
                    st.session_state.last_forecasts.update({
                        f"{store1}-{dept1}": forecast1,
                        f"{store2}-{dept2}": forecast2
                    })
                    compare_prompt = f"""
                    Compare Store {store1} (avg={avg1:.2f}, metrics={m1})
                    and Store {store2} (avg={avg2:.2f}, metrics={m2}).
                    Provide a concise 3-line business insight.
                    """
                    cmp_res = model.generate_content(contents=compare_prompt)
                    response = f"""
                    🆚 **Comparison: Store {store1} vs Store {store2} ({days} days)**  
                    Store {store1}: ${avg1:,.2f} | Store {store2}: ${avg2:,.2f}  
                    🧠 **Gemini Insight:** {cmp_res.text.strip()}
                    """
                    plot_forecast([forecast1, forecast2], [f"Store {store1}", f"Store {store2}"], "Store Comparison")
                else:
                    response = "⚠️ Could not compare — insufficient data."

            # EXPLAIN
            elif intent == "explain":
                if st.session_state.last_forecasts:
                    last_key = list(st.session_state.last_forecasts.keys())[-1]
                    fc = st.session_state.last_forecasts[last_key].flatten()
                    variation = np.diff(fc)
                    dip_day = np.argmin(variation) + 1
                    drop = abs(variation.min())
                    prompt = f"""
                    The forecast shows a drop on day {dip_day} by {drop:.2f}.
                    As a retail analyst, explain probable causes and corrective actions.
                    """
                    exp_res = model.generate_content(contents=prompt)
                    response = f"📉 **Gemini Analysis:** {exp_res.text.strip()}"
                else:
                    response = "⚠️ No forecast data available yet."

            # RECOMMEND
            elif intent == "recommend":
                prompt = "Suggest 3 smart retail strategies to boost future sales based on demand forecasting."
                rec_res = model.generate_content(contents=prompt)
                response = f"💡 **Recommendations:**\n{rec_res.text.strip()}"

            else:
                response = "🤖 I can forecast, compare, explain trends, and recommend actions. Try asking 'compare store 1 and store 2 for 30 days'."

        st.markdown(f"<div class='chat-bubble-bot'>{response}</div>", unsafe_allow_html=True)
        st.session_state.chat_history.append({"role": "assistant", "content": response})

# ---------------------- DASHBOARD MODE ----------------------
else:
    st.subheader("📊 Forecast Dashboard — Manual Control")
    st.markdown("Select a store and department to generate forecast predictions and insights:")

    col1, col2, col3 = st.columns(3)
    with col1: store = st.number_input("Store ID", 1, 45, 1)
    with col2: dept = st.number_input("Dept ID", 1, 99, 1)
    with col3: days = st.slider("Forecast Days", 7, 90, 30)

    if st.button("Generate Forecast"):
        with st.spinner("Generating Forecast with LSTM + Gemini AI..."):
            avg, forecast, metrics = forecast_sales(store, dept, days)
            if avg:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Avg Weekly Sales", f"${avg:,.0f}")
                c2.metric("MAE", f"{metrics['MAE']:.2f}")
                c3.metric("RMSE", f"{metrics['RMSE']:.2f}")
                c4.metric("R²", f"{metrics['R2']:.2f}")
                plot_forecast([forecast], [f"Store {store}, Dept {dept}"], f"{days}-Day Forecast")

                explanation = explain_forecast(store, dept, avg, metrics, forecast)
                st.markdown("### 🧠 Gemini Insight")
                st.markdown(f"<div class='gemini-box'>{explanation}</div>", unsafe_allow_html=True)
            else:
                st.warning("⚠️ Not enough data available for this store/department.")
