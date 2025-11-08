import streamlit as st
import numpy as np
import plotly.graph_objects as go
import json, os
import pandas as pd
from dotenv import load_dotenv
from forecast_agent import forecast_sales
from explain_agent import explain_forecast
import google.generativeai as genai

# -------------------- Setup Gemini --------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("❌ GEMINI_API_KEY not found in .env file.")
    st.stop()

genai.configure(api_key=api_key)
AVAILABLE_MODELS = [m.name for m in genai.list_models()]
if "models/gemini-2.5-flash" in AVAILABLE_MODELS:
    MODEL_NAME = "models/gemini-2.5-flash"
elif "models/gemini-2.5-pro" in AVAILABLE_MODELS:
    MODEL_NAME = "models/gemini-2.5-pro"
else:
    MODEL_NAME = "models/gemini-flash-latest"
model = genai.GenerativeModel(model_name=MODEL_NAME)

# -------------------- Streamlit UI --------------------
st.set_page_config(page_title="🧠 Smart Demand Intelligence Dashboard", layout="wide", page_icon="🤖")

st.markdown(f"""
<style>
.stApp {{ background-color: #0f172a; color: white; }}
.header {{ text-align:center; color:#00ADB5; font-size:2rem; font-weight:700; margin-bottom:6px; }}
.chat-bubble-user {{ background-color:#00ADB5; color:white; padding:10px; border-radius:10px; max-width:80%; margin-left:auto; margin-bottom:8px; }}
.chat-bubble-bot {{ background-color:#1a2433; color:#eee; padding:10px; border-radius:10px; max-width:80%; margin-right:auto; margin-bottom:8px; }}
</style>
""", unsafe_allow_html=True)

st.markdown(f"<div class='header'>💬 Smart Demand Intelligence Dashboard — Gemini Model: <b>{MODEL_NAME}</b></div>", unsafe_allow_html=True)

# -------------------- Session Setup --------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_forecasts" not in st.session_state:
    st.session_state.last_forecasts = {}

# -------------------- Sidebar --------------------
st.sidebar.title("🧭 Control & Quick Actions")
mode = st.sidebar.radio("Mode", ["Chat", "Dashboard"])
if st.sidebar.button("Predict Store 1 Dept 1 (30d)"):
    st.session_state.quick = "forecast store 1 dept 1 for 30 days"
if st.sidebar.button("Compare Store 1 & 2 (30d)"):
    st.session_state.quick = "compare store 1 and store 2 for 30 days"
if st.sidebar.button("Explain dip in sales"):
    st.session_state.quick = "why did it dip on day 5"

# -------------------- Intent Parser --------------------
def parse_intent(user_text):
    prompt = f"""
    You are a structured retail AI assistant.
    Analyze the user message and return ONLY valid JSON.

    Format:
    {{
      "intent": "forecast" | "compare" | "explain" | "recommend",
      "store1": 1,
      "dept1": 1,
      "store2": 2,
      "dept2": 1,
      "days": 30
    }}

    Message: "{user_text}"
    """
    try:
        response = model.generate_content(contents=prompt)
        raw_text = response.text.strip()
        if not raw_text.startswith("{"):
            start_idx = raw_text.find("{")
            end_idx = raw_text.rfind("}")
            if start_idx != -1 and end_idx != -1:
                raw_text = raw_text[start_idx:end_idx + 1]
        parsed = json.loads(raw_text)
        parsed.setdefault("intent", "forecast")
        parsed.setdefault("store1", 1)
        parsed.setdefault("dept1", 1)
        parsed.setdefault("days", 30)
        return parsed
    except Exception as e:
        st.warning(f"⚠️ Intent parse failed: {e}")
        return {"intent": "forecast", "store1": 1, "dept1": 1, "days": 30}

# -------------------- Plot Helper --------------------
def plot_forecast(forecasts, labels, title="Forecast"):
    fig = go.Figure()
    for label, forecast in zip(labels, forecasts):
        fig.add_trace(go.Scatter(y=forecast.flatten(), mode="lines+markers", name=label))
    fig.update_layout(template="plotly_dark", title=title,
                      xaxis_title="Days Ahead", yaxis_title="Predicted Sales ($)", height=420)
    st.plotly_chart(fig, width='stretch')

# -------------------- CHAT MODE --------------------
if mode == "Chat":
    user_input = st.session_state.pop("quick", st.chat_input("Ask me about forecasts, trends or comparisons..."))

    # Display chat history
    for msg in st.session_state.chat_history:
        cls = "chat-bubble-user" if msg["role"] == "user" else "chat-bubble-bot"
        st.markdown(f"<div class='{cls}'>{msg['content']}</div>", unsafe_allow_html=True)

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.markdown(f"<div class='chat-bubble-user'>{user_input}</div>", unsafe_allow_html=True)

        with st.spinner("Analyzing with Gemini 2.5... 🤖"):
            parsed = parse_intent(user_input)
            intent = parsed.get("intent")
            s1, d1 = parsed.get("store1"), parsed.get("dept1")
            s2, d2 = parsed.get("store2"), parsed.get("dept2")
            days = parsed.get("days", 30)

            # 1️⃣ Forecast Intent
            if intent == "forecast":
                avg, forecast, metrics = forecast_sales(s1, d1, days)
                if avg:
                    st.session_state.last_forecasts[f"{s1}-{d1}"] = forecast
                    explanation = explain_forecast(s1, d1, avg, metrics, forecast)
                    resp = f"""
                    📊 **Forecast: Store {s1}, Dept {d1} ({days} days)**  
                    **Avg Weekly Sales:** ${avg:,.2f}  
                    **Metrics:** `{metrics}`  
                    🧠 **Gemini Insight:** {explanation}
                    """
                    st.markdown(f"<div class='chat-bubble-bot'>{resp}</div>", unsafe_allow_html=True)
                    st.session_state.chat_history.append({"role": "assistant", "content": resp})
                    plot_forecast([forecast], [f"Store {s1} Dept {d1}"], title=f"Store {s1} Dept {d1} Forecast")
                else:
                    st.error(f"No data found for Store {s1}, Dept {d1}.")

            # 2️⃣ Compare Intent
            elif intent == "compare" and s2:
                avg1, f1, m1 = forecast_sales(s1, d1, days)
                avg2, f2, m2 = forecast_sales(s2, d2, days)

                if avg1 is not None and avg2 is not None:
                    cmp_prompt = f"""
                    Compare Store {s1} (avg={avg1:.2f}, metrics={m1})
                    and Store {s2} (avg={avg2:.2f}, metrics={m2}).
                    Provide a concise, actionable 3-line insight.
                    Mention if fallback/synthetic data used.
                    """
                    cmp_res = model.generate_content(contents=cmp_prompt)
                    explanation = cmp_res.text.strip()
                    resp = f"""
                    🆚 **Comparison: Store {s1} vs Store {s2} ({days} days)**  
                    Store {s1}: ${avg1:,.2f} | Store {s2}: ${avg2:,.2f}  
                    🧠 **Gemini Analysis:** {explanation}
                    """
                    st.markdown(f"<div class='chat-bubble-bot'>{resp}</div>", unsafe_allow_html=True)
                    st.session_state.chat_history.append({"role": "assistant", "content": resp})
                    plot_forecast([f1, f2], [f"Store {s1}", f"Store {s2}"], title=f"Store {s1} vs {s2}")
                else:
                    st.warning("⚠️ Could not compare due to insufficient data.")

            # 3️⃣ Explain Intent
            elif intent == "explain":
                if st.session_state.last_forecasts:
                    last_key = list(st.session_state.last_forecasts.keys())[-1]
                    fc = st.session_state.last_forecasts[last_key].flatten()
                    variation = np.diff(fc)
                    dip_day = np.argmin(variation) + 1
                    drop = abs(variation.min())
                    exp_prompt = f"The forecast shows a dip on day {dip_day} by {drop:.2f}. Explain likely causes and remedies."
                    exp_res = model.generate_content(contents=exp_prompt)
                    resp = f"📉 **Trend Analysis:** {exp_res.text.strip()}"
                else:
                    resp = "No forecast data available to analyze dips."
                st.markdown(f"<div class='chat-bubble-bot'>{resp}</div>", unsafe_allow_html=True)
                st.session_state.chat_history.append({"role": "assistant", "content": resp})

            # 4️⃣ Recommend Intent
            elif intent == "recommend":
                rec_prompt = "Suggest business strategies to increase sales and improve forecasting accuracy."
                rec = model.generate_content(contents=rec_prompt)
                resp = f"💡 **Recommendation:** {rec.text.strip()}"
                st.markdown(f"<div class='chat-bubble-bot'>{resp}</div>", unsafe_allow_html=True)
                st.session_state.chat_history.append({"role": "assistant", "content": resp})

            else:
                resp = "🤖 I can forecast, compare, explain dips, and recommend strategies. Try: 'compare store 1 and 2 for 30 days'."
                st.markdown(f"<div class='chat-bubble-bot'>{resp}</div>", unsafe_allow_html=True)
                st.session_state.chat_history.append({"role": "assistant", "content": resp})

# -------------------- DASHBOARD MODE --------------------
else:
    st.subheader("📊 Dashboard Mode — Generate Forecast")
    store = st.number_input("Store ID", 1, 45, 1)
    dept = st.number_input("Dept ID", 1, 99, 1)
    days = st.slider("Days", 7, 90, 30)

    if st.button("Run Forecast"):
        with st.spinner("Generating Forecast..."):
            avg, forecast, metrics = forecast_sales(store, dept, days)
            if avg:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Avg Weekly Sales", f"${avg:,.2f}")
                c2.metric("MAE", f"{metrics['MAE']}")
                c3.metric("RMSE", f"{metrics['RMSE']}")
                c4.metric("R²", f"{metrics['R2']}")
                plot_forecast([forecast], [f"Store {store} Dept {dept}"])
                explanation = explain_forecast(store, dept, avg, metrics, forecast)
                st.info(explanation)
            else:
                st.error("No data for selected store/dept.")
