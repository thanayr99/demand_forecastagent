# chat_agent_app.py

import streamlit as st
from openai import OpenAI
from forecast_agent import forecast_sales
from explain_agent import explain_forecast
import numpy as np
import json
import os
from dotenv import load_dotenv

# Load OpenAI key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

st.set_page_config(page_title="🤖 AI Demand Forecast Chatbot", layout="wide")
st.title("💬 AI Demand Forecast Chatbot")
st.write("Chat naturally — I’ll understand, remember, and forecast your store’s demand trends!")

# Initialize memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_context" not in st.session_state:
    st.session_state.last_context = {"store": 1, "dept": 1, "days": 30}


# 🧠 GPT intent parser (now handles multiple forecasts)
def interpret_queries_with_gpt(user_input, last_context):
    """
    Uses GPT to extract one or more forecast requests from messy or informal English queries.
    Returns a list of dicts with store, dept, days.
    """
    prompt = f"""
    You are a helpful data assistant that extracts all forecasting requests from a user's message.
    The user may speak informally or combine multiple queries.

    Given this message: "{user_input}"
    And the last used values: {last_context}

    Extract one or more requests as a JSON list, where each request has:
    - "store": integer (default to last_context.store if missing)
    - "dept": integer (default to last_context.dept if missing)
    - "days": integer (default to last_context.days if missing)

    Example output:
    [
      {{"store": 1, "dept": 2, "days": 30}},
      {{"store": 2, "dept": 10, "days": 15}}
    ]

    Only output valid JSON — no extra text.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )

    try:
        parsed = json.loads(response.choices[0].message.content)
        if isinstance(parsed, dict):  # if GPT outputs single dict
            parsed = [parsed]
    except Exception:
        parsed = [last_context]

    return parsed


# 🧩 Display previous chat
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 💬 Chat input
user_input = st.chat_input("Ask me about store demand (e.g. 'next month store 1 dept 2, and store 2 dept 10 for 15 days')")

if user_input:
    st.chat_message("user").markdown(user_input)
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.spinner("Analyzing your request... 🤔"):
        # Extract one or more queries from message
        queries = interpret_queries_with_gpt(user_input, st.session_state.last_context)

        full_reply = ""
        for q in queries:
            store, dept, days = q.get("store", 1), q.get("dept", 1), q.get("days", 30)

            # Save last context for future turns
            st.session_state.last_context = {"store": store, "dept": dept, "days": days}

            avg_sales, forecast = forecast_sales(store, dept, days)

            if avg_sales is None:
                reply = f"❌ No data found for Store {store}, Dept {dept}."
            else:
                # AI explanation
                context_factors = {
                    "Season": "Holiday or promotion period",
                    "Fuel_Price": "Stable pricing trend",
                    "Economic_Trend": "Moderate inflation and consumer activity"
                }
                explanation = explain_forecast(store, dept, avg_sales, context_factors)

                reply = (
                    f"📊 **Forecast for Store {store}, Dept {dept} (next {days} days)**\n"
                    f"- Predicted Avg Weekly Sales: **${avg_sales:,.2f}**\n"
                    f"- **AI Explanation:** {explanation}\n"
                    f"_Sample forecasted values:_ {np.round(forecast[:5].flatten(), 2).tolist()}\n\n"
                )

            full_reply += reply + "\n"

    # 🧠 Display assistant response
    with st.chat_message("assistant"):
        st.markdown(full_reply)

    st.session_state.chat_history.append({"role": "assistant", "content": full_reply})
