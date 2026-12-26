
"""MSME-RiskX Streamlit application."""

from pathlib import Path

import joblib
import streamlit as st

from components.navigation import render_navigation
from components.theme import apply_theme

from riskx_pages.overview import render_page as render_overview
from riskx_pages.risk_assessment import render_page as render_risk_assessment
from riskx_pages.company_analysis import render_page as render_company_analysis
from riskx_pages.risk_analytics import render_page as render_risk_analytics
from riskx_pages.prediction_records import render_page as render_prediction_records
from riskx_pages.model_insights import render_page as render_model_insights
from riskx_pages.about_model import render_page as render_about_model


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "m3_calibrated_isotonic.pkl"

# Deployed FastAPI backend on Render
API_BASE_URL = "https://msme-riskx-api.onrender.com"

st.set_page_config(
    page_title="AI MSME Credit Risk Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()


# --------------------------------------------------
# Session initialization
# --------------------------------------------------

if "riskx_results" not in st.session_state:
    st.session_state["riskx_results"] = None

if "riskx_input_data" not in st.session_state:
    st.session_state["riskx_input_data"] = None

# Make the deployed API URL available to application pages
st.session_state["riskx_api_base_url"] = API_BASE_URL


# --------------------------------------------------
# Model loading
# --------------------------------------------------

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()


@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


try:
    model = load_model(str(MODEL_PATH))

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


expected_features = getattr(model, "feature_names_in_", None)

if expected_features is None:
    st.error("The model does not expose its expected feature names.")
    st.stop()

expected_features = list(expected_features)


# --------------------------------------------------
# Dashboard navigation
# --------------------------------------------------

page = render_navigation()

if page != "Overview":
    st.markdown(
        f'<div class="riskx-page-title">{page}</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Finance-aware company analysis and "
        "model-estimated bankruptcy probabilities."
    )

    st.divider()


# --------------------------------------------------
# Page rendering
# --------------------------------------------------

results = st.session_state.get("riskx_results")

PAGE_RENDERERS = {
    "Overview": render_overview,
    "Risk Assessment": render_risk_assessment,
    "Company Analysis": render_company_analysis,
    "Risk Analytics": render_risk_analytics,
    "Prediction Records": render_prediction_records,
    "Model Insights": render_model_insights,
    "About the Model": render_about_model,
}

renderer = PAGE_RENDERERS.get(page)

if renderer:
    renderer(model, expected_features, results)
else:
    st.error("Page not found.")
