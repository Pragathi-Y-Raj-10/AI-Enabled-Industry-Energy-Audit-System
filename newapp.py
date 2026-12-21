import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import plotly.graph_objects as go
from sklearn.metrics import r2_score, mean_absolute_error

import warnings
warnings.filterwarnings("ignore")

st.set_option('client.showErrorDetails', False)

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="AI Energy Audit System",
    page_icon="⚡",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Poppins', sans-serif;
        }

        .stApp { background-color: #f4f7fb; }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #e7f0fd 10%, #b6d0ff 90%);
            color: #0b1e4e;
        }

        .stSidebar h2, .stSidebar h3, .stSidebar p, .stSidebar label {
            color: #0b1e4e !important;
        }

        .stSidebar h2 { font-weight: 700; color: #0b5394 !important; }

        /* Tabs */
        div[data-baseweb="tab-list"] > div {
            background-color: #dbe7ff;
            color: #0b1e4e;
            border-radius: 8px;
            margin-right: 5px;
            padding: 5px 15px;
            font-weight: 600;
        }

        div[data-baseweb="tab-list"] > div[aria-selected="true"] {
            background-color: #0b5394 !important;
            color: white !important;
        }

        /* Upload box */
        section[data-testid="stFileUploader"] {
            background-color: white;
            border: 1.5px solid #b6d0ff;
            border-radius: 10px;
            padding: 1em;
            box-shadow: 0px 3px 8px rgba(0,0,0,0.05);
        }

        section[data-testid="stFileUploader"] label {
            color: #0b1e4e !important;
            font-weight: 600;
        }

        section[data-testid="stFileUploader"] button {
            background: linear-gradient(90deg, #0b5394, #1a73e8) !important;
            color: white !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
            border: none !important;
            padding: 0.5em 1em !important;
            transition: 0.3s ease !important;
        }

        section[data-testid="stFileUploader"] button:hover {
            background: linear-gradient(90deg, #094276, #0b5394) !important;
            transform: scale(1.03);
        }

        /* Metric card */
        .metric-card {
            padding: 20px;
            border-radius: 15px;
            text-align: center;
            background: white;
            box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
        }

        .green { color: #198754; font-weight: 700; font-size: 1.3rem; }
        .red { color: #dc3545; font-weight: 700; font-size: 1.3rem; }
        .blue { color: #0d6efd; font-weight: 700; font-size: 1.3rem; }

        .streamlit-expanderHeader {
            background-color: #dbe7ff !important;
            color: #0b5394 !important;
            font-weight: bold;
        }

        footer { visibility: hidden; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.markdown("<h2>AI Energy Audit</h2>", unsafe_allow_html=True)
st.sidebar.write("Analyze, predict, and enhance industrial energy efficiency using AI.")
st.sidebar.divider()

model_choice = st.sidebar.radio(" Choose Model:", ["Random Forest", "ANN"])
uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])
st.sidebar.caption("Example: Steel_industry_data.csv")

# ==========================================
# LOAD MODELS
# ==========================================
@st.cache_resource
def load_models():
    rf = joblib.load("models/energy_model.pkl")
    ann = tf.keras.models.load_model("models/ann_energy_model.h5", compile=False)
    scaler = joblib.load("models/scaler.pkl")
    return rf, ann, scaler

rf_model, ann_model, scaler = load_models()

# ==========================================
# TABS
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Overview",
    "📊 Prediction Results",
    "📈 Energy Graph",
    "💡 Recommendations"
])

# ==========================================
# IF NO FILE UPLOADED
# ==========================================
if uploaded_file is None:
    st.info(" Please upload your dataset to continue.")

else:
    # Load data
    data = pd.read_csv(uploaded_file)

    # Preprocess
    X = data.drop(columns=['Usage_kWh', "date", "Date", "DateTime", "Timestamp"], errors="ignore")
    X = pd.get_dummies(X)
    y = data["Usage_kWh"]

    # Prediction
    if model_choice == "Random Forest":
        data['Predicted_kWh'] = rf_model.predict(X)
    else:
        X_scaled = scaler.transform(X)
        data['Predicted_kWh'] = ann_model.predict(X_scaled)

    # Metrics
    data['Loss%'] = abs(data['Usage_kWh'] - data['Predicted_kWh']) / data['Predicted_kWh'] * 100
    avg_loss = data["Loss%"].mean()
    efficiency = 100 - avg_loss
    r2 = r2_score(y, data['Predicted_kWh'])
    mae = mean_absolute_error(y, data['Predicted_kWh'])

    # ==========================================
    # TAB 1 — OVERVIEW
    # ==========================================
    with tab1:
        st.markdown("<h2>⚡ AI-Enabled Industrial Energy Audit System</h2>", unsafe_allow_html=True)

        with st.expander("Dataset Preview", expanded=True):
            st.dataframe(data.head(10), width="stretch")

        st.subheader("Performance Metrics")
        c1, c2, c3, c4 = st.columns(4)

        c1.markdown(f"<div class='metric-card'><h4>Avg Energy Loss</h4><p class='red'>{avg_loss:.2f}%</p></div>", unsafe_allow_html=True)
        c2.markdown(f"<div class='metric-card'><h4>Avg Efficiency</h4><p class='green'>{efficiency:.2f}%</p></div>", unsafe_allow_html=True)
        c3.markdown(f"<div class='metric-card'><h4>R² Score</h4><p class='blue'>{r2:.3f}</p></div>", unsafe_allow_html=True)
        c4.markdown(f"<div class='metric-card'><h4>MAE (kWh)</h4><p class='blue'>{mae:.3f}</p></div>", unsafe_allow_html=True)

    # ==========================================
    # TAB 2 — PREDICTION RESULTS
    # ==========================================
    with tab2:
        st.subheader(" Detailed Prediction Results")
        st.dataframe(data[['Usage_kWh', 'Predicted_kWh', 'Loss%']], width="stretch")

        csv = data.to_csv(index=False).encode('utf-8')
        st.download_button(" Download CSV", csv, "Energy_Audit_Results.csv")

    # ==========================================
    # TAB 3 — SPLIT GRAPHS (0–110 & 110–200) + FULL DATASET
    # ==========================================
    with tab3:
        st.subheader("Actual vs Predicted Energy Consumption")

        split_index = 110

        # LOW REGION
        st.markdown("### 🔵 Low Energy Region (0–110 samples)")

        fig_low = go.Figure()
        fig_low.add_trace(go.Scatter(
            y=data['Usage_kWh'][:split_index], 
            mode="lines+markers", 
            name="Actual",
            line=dict(color="orange", width=2)
        ))
        fig_low.add_trace(go.Scatter(
            y=data['Predicted_kWh'][:split_index], 
            mode="lines+markers", 
            name="Predicted",
            line=dict(color="royalblue", width=2, dash="dash")
        ))

        fig_low.update_layout(
            xaxis_title="Samples (0–110)",
            yaxis_title="Energy (kWh)",
            template="plotly_white",
            hovermode="x unified"
        )

        st.plotly_chart(fig_low, width="stretch")

        st.divider()

        # HIGH REGION
        st.markdown("### 🔴 High Energy Region (110–200 samples)")

        fig_high = go.Figure()
        fig_high.add_trace(go.Scatter(
            y=data['Usage_kWh'][split_index:200], 
            mode="lines+markers", 
            name="Actual",
            line=dict(color="orange", width=2)
        ))
        fig_high.add_trace(go.Scatter(
            y=data['Predicted_kWh'][split_index:200], 
            mode="lines+markers", 
            name="Predicted",
            line=dict(color="royalblue", width=2, dash="dash")
        ))

        fig_high.update_layout(
            xaxis_title="Samples (110–200)",
            yaxis_title="Energy (kWh)",
            template="plotly_white",
            hovermode="x unified"
        )

        st.plotly_chart(fig_high, width="stretch")

        # ============================
        # FULL DATASET GRAPH (ADDED)
        # ============================
        st.divider()
        st.markdown("### 🟣 Full Dataset Energy Consumption (0 – Entire Dataset)")

        fig_full = go.Figure()
        fig_full.add_trace(go.Scatter(
            y=data['Usage_kWh'],
            mode="lines+markers",
            name="Actual",
            line=dict(color="orange", width=2)
        ))
        fig_full.add_trace(go.Scatter(
            y=data['Predicted_kWh'],
            mode="lines+markers",
            name="Predicted",
            line=dict(color="royalblue", width=2, dash="dash")
        ))

        fig_full.update_layout(
            xaxis_title=f"Samples (0–{len(data)})",
            yaxis_title="Energy (kWh)",
            template="plotly_white",
            hovermode="x unified"
        )

        st.plotly_chart(fig_full, width="stretch")

    # ==========================================
    # TAB 4 — AI RECOMMENDATIONS (UPGRADED UI)
    # ==========================================
    with tab4:
        st.subheader(" AI Recommendations")

        # Classification based on Loss %
        def classify_loss(loss):
            if loss >= 30: return "High Loss"
            elif loss >= 10: return "Medium Loss"
            return "Normal"

        data['Category'] = data['Loss%'].apply(classify_loss)

        # Summary counts
        high_count = (data['Category'] == "High Loss").sum()
        med_count = (data['Category'] == "Medium Loss").sum()
        normal_count = (data['Category'] == "Normal").sum()

        st.markdown("### Summary of Energy Efficiency")

        s1, s2, s3 = st.columns(3)
        s1.markdown(f"""
            <div class='metric-card' style='border-left: 6px solid #dc3545;'>
                <h4 style='color:#dc3545;'>High Loss</h4>
                <p style='font-size:24px;font-weight:700;'>{high_count}</p>
            </div>
        """, unsafe_allow_html=True)

        s2.markdown(f"""
            <div class='metric-card' style='border-left: 6px solid #ffc107;'>
                <h4 style='color:#d39e00;'>Medium Loss</h4>
                <p style='font-size:24px;font-weight:700;'>{med_count}</p>
            </div>
        """, unsafe_allow_html=True)

        s3.markdown(f"""
            <div class='metric-card' style='border-left: 6px solid #198754;'>
                <h4 style='color:#198754;'>Normal</h4>
                <p style='font-size:24px;font-weight:700;'>{normal_count}</p>
            </div>
        """, unsafe_allow_html=True)

        st.divider()

        # AI Recommendation logic
        def final_recommendation(row):
            if row['Category'] == "High Loss":
                if row.get('Lagging_Current_Power_Factor', 1) < 0.85:
                    return "Increase power factor using capacitor banks."
                if row.get('CO2(tCO2)', 0) > 50:
                    return "Reduce furnace emissions—check burner efficiency."
                if row.get('Load_Type', 0) == 2:
                    return "Heavy-load imbalance detected. Inspect motors & drives."
                return "Major inefficiency detected. Inspect machinery."

            elif row['Category'] == "Medium Loss":
                return "⚠️ Moderate loss—optimize load distribution."

            return "✅ Operating efficiently."

        data["Recommendation"] = data.apply(final_recommendation, axis=1)

        st.markdown("### 📋 Detailed Recommendations (Color Coded)")

        styled_df = data[['Usage_kWh', 'Predicted_kWh', 'Loss%', 'Category', 'Recommendation']].copy()

        def color_rows(row):
            if row['Category'] == "High Loss":
                return ['background-color: #f8d7da'] * len(row)
            elif row['Category'] == "Medium Loss":
                return ['background-color: #fff3cd'] * len(row)
            else:
                return ['background-color: #d1e7dd'] * len(row)

        st.dataframe(styled_df.style.apply(color_rows, axis=1), width="stretch")

        st.divider()

        st.markdown("### AI Insights Summary")

        if high_count: 
            st.markdown(f"- 🔴 **{high_count} high-loss samples detected – urgent attention required.**")
        if med_count: 
            st.markdown(f"- 🟡 **{med_count} moderate-loss samples found – improvements possible.**")
        if normal_count: 
            st.markdown(f"- 🟢 **{normal_count} samples are efficient – systems normal.**")

        if avg_loss > 25:
            st.markdown("Overall energy loss is high. Recommend immediate audit.")
        elif avg_loss > 10:
            st.markdown("Overall energy loss is moderate. Optimization suggested.")
        else:
            st.markdown("Overall system efficiency is good.")

# ==========================================
# FOOTER
# ==========================================
st.markdown(
    "<p style='text-align:center; color:#6c757d; margin-top:2rem;'>AI-Enabled Industrial Energy Audit Dashboard • Streamlit</p>",
    unsafe_allow_html=True
)
