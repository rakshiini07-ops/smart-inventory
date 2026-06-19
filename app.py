import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import base64

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Air Quality Intelligence",
    page_icon="🌍",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Text */
label, .stMarkdown, h1, h2, h3, h4, p, span {
    color: white !important;
}

/* Inputs */
.stNumberInput,
.stSelectbox {
    background: rgba(0,0,0,0.5);
    padding: 10px;
    border-radius: 12px;
}

/* Button */
.stButton > button {
    background: #2563eb;
    color: white;
    font-size: 18px;
    font-weight: bold;
    border-radius: 12px;
    padding: 12px;
    border: none;
    width: 100%;
}

.stButton > button:hover {
    background: #1d4ed8;
}

/* Metrics */
[data-testid="metric-container"] {
    background: rgba(15,23,42,0.75);
    border-radius: 15px;
    padding: 15px;
}

/* Charts */
[data-testid="stPlotlyChart"] {
    background: rgba(15,23,42,0.65);
    border-radius: 15px;
    padding: 10px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- BACKGROUND ----------------
def set_bg(image_file):
    try:
        with open(image_file, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()

        st.markdown(
            f"""
            <style>
            .stApp {{
                background: url("data:image/jpeg;base64,{encoded}") no-repeat center center fixed;
                background-size: cover;
            }}

            .stApp::before {{
                content: "";
                position: fixed;
                inset: 0;
                background: rgba(0,0,0,0.45);
                z-index: 0;
            }}

            .block-container {{
                position: relative;
                z-index: 1;
            }}
            </style>
            """,
            unsafe_allow_html=True
        )
    except:
        pass

set_bg("assets/bg1.jpg")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("aqi.xlsx.csv")

# ---------------- LOAD MODEL ----------------
model = joblib.load("model.pkl")
state_encoder = joblib.load("state_encoder.pkl")
area_encoder = joblib.load("area_encoder.pkl")
pollutant_encoder = joblib.load("pollutant_encoder.pkl")
status_encoder = joblib.load("status_encoder.pkl")

# ---------------- RISK FUNCTION ----------------
def get_risk_label(status):
    status = str(status).lower()

    if status == "good":
        return "🟢 Safe"

    elif status in ["satisfactory", "moderate"]:
        return "🟡 Moderate"

    elif status == "poor":
        return "🟠 Unhealthy"

    else:
        return "🔴 Hazardous"

# ---------------- HEADER ----------------
st.markdown("""
<div style="
padding:35px;
border-radius:24px;
background:rgba(15,23,42,0.75);
backdrop-filter:blur(15px);
text-align:center;
margin-bottom:25px;
">
<h1 style="color:white;">
🌍 Air Quality Intelligence
</h1>

<p style="color:#cbd5e1;font-size:18px;">
AI Powered Environmental Analytics Dashboard
</p>
</div>
""", unsafe_allow_html=True)

# ---------------- KPI ----------------
c1, c2, c3, c4 = st.columns(4)

c1.metric("States", df["state"].nunique())
c2.metric("Areas", df["area"].nunique())
c3.metric("Records", f"{len(df):,}")
c4.metric("Avg AQI", round(df["aqi_value"].mean()))

st.markdown("---")

# ---------------- INPUTS ----------------
col1, col2 = st.columns(2)

with col1:

    aqi = st.number_input(
        "AQI Value",
        min_value=0,
        max_value=500,
        value=100
    )

    state = st.selectbox(
        "State",
        sorted(state_encoder.classes_)
    )

    area = st.selectbox(
        "Area",
        sorted(area_encoder.classes_)
    )

with col2:

    stations = st.number_input(
        "Monitoring Stations",
        min_value=1,
        max_value=50,
        value=5
    )

    pollutant = st.selectbox(
        "Pollutant",
        sorted(pollutant_encoder.classes_)
    )

    st.info("Fill values and click Predict")

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict Air Quality Status"):

    try:
        state_val = state_encoder.transform([state])[0]
        area_val = area_encoder.transform([area])[0]
        pollutant_val = pollutant_encoder.transform([pollutant])[0]

        features = np.array([
            [
                aqi,
                state_val,
                area_val,
                stations,
                pollutant_val
            ]
        ])

        prediction = model.predict(features)

        result = status_encoder.inverse_transform(prediction)[0]

        st.markdown(f"""
        <div style="text-align:center;">
           <div style="color:white;font-size:40px;font-weight:700;">
            {result}
           </div>

          <div style="color:#cbd5e1;font-size:20px;margin-top:6px;">
             {get_risk_label(result)}
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.progress(min(aqi / 500, 1.0))
        st.write(f"### AQI Value: {aqi}")

    except Exception as e:
        st.error(f"Prediction Error: {e}")

# ---------------- CHARTS ----------------
c1, c2 = st.columns(2)

with c1:

    st.subheader("📊 AQI Distribution")

    fig = px.histogram(
        df,
        x="aqi_value",
        nbins=50
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.75)",
        font_color="white"
    )

    st.plotly_chart(fig, use_container_width=True)

with c2:

    st.subheader("🌫 Top Pollutants")

    pollutants = (
        df["prominent_pollutants"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    pollutants.columns = ["Pollutant", "Count"]

    fig2 = px.bar(
        pollutants,
        x="Pollutant",
        y="Count"
    )

    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.75)",
        font_color="white"
    )

    st.plotly_chart(fig2, use_container_width=True)

# ---------------- STATE ANALYSIS ----------------
st.subheader("🏙 Top States by AQI")

state_avg = (
    df.groupby("state")["aqi_value"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig3 = px.bar(
    state_avg,
    x="state",
    y="aqi_value"
)

fig3.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.75)",
    font_color="white"
)

st.plotly_chart(fig3, use_container_width=True)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "<center><p style='color:white;'>Built with Streamlit • Machine Learning • Python</p></center>",
    unsafe_allow_html=True
)