"""MSME-RiskX entry point. Run with: streamlit run app/app.py"""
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "m3_calibrated_isotonic.pkl"

st.set_page_config(
    page_title="AI MSME Credit Risk Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
page = render_navigation()

if page != "Overview":
    st.markdown(f'<div class="riskx-page-title">{page}</div>', unsafe_allow_html=True)
    st.caption("Finance-aware company analysis and model-estimated bankruptcy probabilities.")
    st.divider()

if not MODEL_PATH.exists():

    st.error(f"Model file not found: {MODEL_PATH}")

    st.info("Verify that `m3_calibrated_isotonic.pkl` exists inside the project's `models` folder.")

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

    st.error(

        "The loaded model does not expose feature names. Verify the feature schema used during training. "

        "If the artifact is a pipeline or calibrated wrapper, expose/verify the original feature schema."

    )

    st.stop()

expected_features = list(expected_features)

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
PAGE_RENDERERS[page](model, expected_features, results)