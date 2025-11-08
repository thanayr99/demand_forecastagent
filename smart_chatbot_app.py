# smart_intelligence_app.py
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import os, json
from forecast_agent import forecast_sales
from explain_agent import explain_forecast
import google.generativeai as genai
from dotenv import load_dotenv


load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))


st.set_page_config(page_title="🧠 Smart Demand Intelligence Agent", layout="wide", page_icon="🤖")

st.markdown("""
<style>
.stApp { background-color: #0f172a; color: white; }
.main-title { text-align:center; color:#00ADB5; font-size:2.3rem; font-weight:700; margin-bottom:10px; }
.chat-bubble-user { background-color:#00ADB5; color:white; padding:10px; border-radius:10px; max-width:80%; margin-left:auto; margin-bottom:8px; }
.chat-bubble-bot { background-color:#1a2433; color:#eee; padding:10px; border-radius:10px; max-width:80%; margin-right:auto; margin-bottom:8px; }
.metric-box { background-color:#1a2433; padding:10px; border-radius:8px; margin-top:5px; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-title'>💬 Smart Demand Intelligence Agent</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Predict, compare, analyze, and understand your retail demand — all through natural conversation.</p>", unsafe_allow_html=True)

# Session memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_forecasts" not in st.session_state:
    st.session_state.last_forecasts = {}

# Intent parser
def interpret_input(msg):
    prompt = f"""
    You are an AI retail analyst. Extract structured intent.
    Input: "{msg}"
    Return JSON:
    {{
      "intent": "forecast" | "compare" | "explain" | "recommend",
      "store1": int,
      "dept1": int,
      "store2": int,
      "dept2": int,
      "days": int,
      "notes": "brief natural summary"
    }}
    """
    res = client.chat.completions.create(model="gpt-4o-mini", messages=[{"role":"user","content":prompt}])
    try: return json.loads(res.choices[0].message.content)
    except: return {"intent":"forecast","store1":1,"dept1":1,"days":30}

# Plot helper
def plot_forecast(forecasts, labels, title="Forecast Comparison"):
    fig = go.Figure()
    for label, forecast in zip(labels, forecasts):
        fig.add_trace(go.Scatter(y=forecast.flatten(), mode="lines+markers", name=label, line=dict(width=3)))
    fig.update_layout(template="plotly_dark", title=title, height=400)
    st.plotly_chart(fig, use_container_width=True)

# Chat
user_input = st.chat_input("Ask about store performance, comparisons, or trends...")

for msg in st.session_state.chat_history:
    role = "chat-bubble-user" if msg["role"]=="user" else "chat-bubble-bot"
    st.markdown(f"<div class='{role}'>{msg['content']}</div>", unsafe_allow_html=True)

if user_input:
    st.session_state.chat_history.append({"role":"user","content":user_input})
    st.markdown(f"<div class='chat-bubble-user'>{user_input}</div>", unsafe_allow_html=True)

    with st.spinner("Analyzing..."):
        parsed = interpret_input(user_input)
        intent = parsed.get("intent","forecast")
        store1, dept1, days = parsed.get("store1",1), parsed.get("dept1",1), parsed.get("days",30)
        store2, dept2 = parsed.get("store2",None), parsed.get("dept2",1)
        response = ""

        # Forecast
        if intent == "forecast":
            avg, forecast, metrics = forecast_sales(store1, dept1, days)
            if avg:
                st.session_state.last_forecasts[f"{store1}-{dept1}"] = forecast
                explanation = explain_forecast(store1, dept1, avg, metrics, forecast)
                response = f"""
                📊 **Store {store1}, Dept {dept1} ({days} days)**  
                Avg Sales: **${avg:,.2f}**  
                Metrics: `{metrics}`  
                🧠 **Analysis:** {explanation}
                """
                plot_forecast([forecast],[f"Store {store1}, Dept {dept1}"])
            else:
                response = f"❌ No data for Store {store1}, Dept {dept1}"

        # Compare
        elif intent == "compare" and store2:
            avg1, forecast1, m1 = forecast_sales(store1, dept1, days)
            avg2, forecast2, m2 = forecast_sales(store2, dept2, days)
            if avg1 and avg2:
                st.session_state.last_forecasts.update({
                    f"{store1}-{dept1}": forecast1,
                    f"{store2}-{dept2}": forecast2
                })
                compare_prompt = f"""
                Compare these two stores analytically:
                Store {store1}: Avg ${avg1:,.2f}, Metrics {m1}
                Store {store2}: Avg ${avg2:,.2f}, Metrics {m2}
                Mention which performs better, reasons, and business insight.
                """
                comp = client.chat.completions.create(model="gpt-4o-mini", messages=[{"role":"user","content":compare_prompt}])
                response = f"""
                🆚 **Store {store1} vs Store {store2} ({days} days)**  
                Store {store1}: ${avg1:,.2f} | Store {store2}: ${avg2:,.2f}  
                🧠 **Insight:** {comp.choices[0].message.content.strip()}
                """
                plot_forecast([forecast1, forecast2],[f"Store {store1}", f"Store {store2}"],"Store Comparison")
            else:
                response = "❌ Could not compare — missing data."

        # Explain dip/spike
        elif intent == "explain":
            if st.session_state.last_forecasts:
                last_key = list(st.session_state.last_forecasts.keys())[-1]
                fc = st.session_state.last_forecasts[last_key].flatten()
                variation = np.diff(fc)
                dip_day = np.argmin(variation)+1
                avg_drop = abs(variation.min())
                prompt = f"""
                The forecast shows a drop on day {dip_day} by {avg_drop:.2f}.
                Explain the most probable causes as a retail analyst.
                """
                exp = client.chat.completions.create(model="gpt-4o-mini", messages=[{"role":"user","content":prompt}])
                response = exp.choices[0].message.content.strip()
            else:
                response = "No forecast data available yet."

        # Recommend
        elif intent == "recommend":
            response = "💡 Suggestion: Promote underperforming products, adjust prices, and boost seasonal offers."

        else:
            response = "🤖 I can forecast, compare, or analyze — try asking 'compare store 1 and store 2 for 30 days'."

    st.markdown(f"<div class='chat-bubble-bot'>{response}</div>", unsafe_allow_html=True)
    st.session_state.chat_history.append({"role":"assistant","content":response})
