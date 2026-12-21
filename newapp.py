import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import plotly.graph_objects as go
from sklearn.metrics import r2_score, mean_absolute_error
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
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

from pathlib import Path

CSS_PATH = Path(__file__).resolve().parent.parent / "static" / "style.css"

if CSS_PATH.exists():
    with open(CSS_PATH, encoding="utf-8") as css_file:
        st.markdown(
            f"<style>{css_file.read()}</style>",
            unsafe_allow_html=True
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
    rf = joblib.load(BASE_DIR / "models" / "energy_model.pkl")

    ann = tf.keras.models.load_model(
        BASE_DIR / "models" / "ann_energy_model.h5",
        compile=False
    )

    scaler = joblib.load(BASE_DIR / "models" / "scaler.pkl")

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
    
    try:
        uploaded_file.seek(0)
        data = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            uploaded_file.seek(0)
            data = pd.read_csv(uploaded_file, encoding="cp1252")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            data = pd.read_csv(uploaded_file, encoding="latin1")

    # Preprocess using the same encoding as training.
    y = data["Usage_kWh"] if "Usage_kWh" in data.columns else None
    X = data.drop(columns=['Usage_kWh', 'date', 'Date', 'DateTime', 'Timestamp'], errors='ignore')
    X = pd.get_dummies(X)
    expected = getattr(rf_model if model_choice == "Random Forest" else scaler, "feature_names_in_", None)
    if expected is not None:
        missing = [c for c in expected if c not in X.columns]
        missing_numeric = [c for c in missing if not c.startswith(('WeekStatus_', 'Day_of_week_', 'Load_Type_'))]
        if missing_numeric:
            st.error(f"Missing required features: {missing_numeric}")
            st.stop()
        X = X.reindex(columns=expected, fill_value=0)
    if model_choice == "Random Forest":
        predictions = rf_model.predict(X)
    else:
        predictions = ann_model.predict(scaler.transform(X), verbose=0)
    data['Predicted_kWh'] = np.asarray(predictions).reshape(-1)
    has_actual = y is not None
    if has_actual:
        data['Absolute_Error_kWh'] = (y - data['Predicted_kWh']).abs()
        denominator = data['Predicted_kWh'].abs().replace(0, np.nan)
        data['Deviation%'] = data['Absolute_Error_kWh'] / denominator * 100
        mae = mean_absolute_error(y, data['Predicted_kWh'])
        r2 = r2_score(y, data['Predicted_kWh']) if len(y) > 1 else np.nan

    with tab1:
        st.markdown("<h2>⚡ AI-Enabled Industrial Energy Audit System</h2>", unsafe_allow_html=True)
        with st.expander("Dataset Preview", expanded=True):
            st.dataframe(data.head(10), width="stretch")
        st.subheader("Performance Metrics" if has_actual else "Prediction Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Samples", len(data))
        c2.metric("Average predicted kWh", f"{data['Predicted_kWh'].mean():.2f}")
        if has_actual:
            c3.metric("R² Score", f"{r2:.3f}")
            c4.metric("MAE (kWh)", f"{mae:.3f}")
        else:
            c3.metric("Total predicted kWh", f"{data['Predicted_kWh'].sum():.2f}")
            c4.metric("Peak predicted kWh", f"{data['Predicted_kWh'].max():.2f}")
            st.info("Prediction-only mode: actual energy values are not required.")

    with tab2:
        st.subheader("Detailed Prediction Results")
        cols = ['Usage_kWh', 'Predicted_kWh', 'Deviation%'] if has_actual else list(data.columns)
        st.dataframe(data[cols], width="stretch")
        st.download_button("Download CSV", data.to_csv(index=False).encode('utf-8'), "Energy_Audit_Results.csv")

    with tab3:
        st.subheader("Actual vs Predicted Energy Consumption" if has_actual else "Predicted Energy Consumption")
        for title, start, end in [("First 110 samples", 0, 110), ("Samples 110–200", 110, 200), ("Full dataset", 0, len(data))]:
            subset = data.iloc[start:end]
            if subset.empty:
                continue
            st.markdown(f"### {title}")
            fig = go.Figure()
            if has_actual:
                fig.add_trace(go.Scatter(x=subset.index, y=subset['Usage_kWh'], mode='lines+markers', name='Actual', line=dict(color='orange')))
            fig.add_trace(go.Scatter(x=subset.index, y=subset['Predicted_kWh'], mode='lines+markers', name='Predicted', line=dict(color='royalblue', dash='dash')))
            fig.update_layout(xaxis_title='Samples', yaxis_title='Energy (kWh)', template='plotly_white', hovermode='x unified')
            st.plotly_chart(fig, width='stretch', key=f'energy_{title}')

    with tab4:
        st.subheader("Energy Recommendations")
        if has_actual:
            st.caption("Prediction deviation is not a measurement of physical energy loss or efficiency.")
            def classify(value):
                if pd.isna(value): return 'Unavailable'
                if value >= 30: return 'High deviation'
                if value >= 10: return 'Medium deviation'
                return 'Low deviation'
            data['Category'] = data['Deviation%'].apply(classify)
            data['Recommendation'] = data['Category'].map({'High deviation': 'Investigate operating conditions and model error.', 'Medium deviation': 'Review load and measurement conditions.', 'Low deviation': 'Continue monitoring.', 'Unavailable': 'Review zero prediction.'})
            st.dataframe(data[['Usage_kWh', 'Predicted_kWh', 'Deviation%', 'Category', 'Recommendation']], width='stretch')
        else:
            st.info("Actual readings are needed to assess prediction deviation. These suggestions identify relatively high predicted consumption, not measured energy loss.")
            threshold = data['Predicted_kWh'].quantile(0.90)
            high = data.loc[data['Predicted_kWh'] >= threshold].copy()
            st.metric("90th percentile predicted kWh", f"{threshold:.2f}")
            st.write("Review high predicted consumption periods for load scheduling and equipment checks.")
            st.dataframe(high.sort_values('Predicted_kWh', ascending=False), width='stretch')

# ==========================================
# FOOTER
# ==========================================
st.markdown(
    "<p style='text-align:center; color:#6c757d; margin-top:2rem;'>AI-Enabled Industrial Energy Audit Dashboard • Streamlit</p>",
    unsafe_allow_html=True
)
