
"""MSME-RiskX Streamlit application."""

from pathlib import Path
import json
import urllib.request
import urllib.error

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

API_BASE_URL = "https://msme-riskx-api.onrender.com"

st.set_page_config(
    page_title="AI MSME Credit Risk Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

st.session_state["riskx_api_base_url"] = API_BASE_URL


# --------------------------------------------------
# API helper
# --------------------------------------------------

def api_request(endpoint, payload):
    url = f"{API_BASE_URL.rstrip('/')}/{endpoint.lstrip('/')}"

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as error:
        try:
            details = error.read().decode("utf-8")
        except Exception:
            details = str(error)
        raise RuntimeError(details) from error

    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Cannot connect to the backend: {error.reason}"
        ) from error


# --------------------------------------------------
# Authentication
# --------------------------------------------------

def render_authentication():

    st.markdown(
        """
        <div style="text-align:center; padding:35px 0 15px 0;">
            <h1 style="color:#4B91FF;">◇ MSME-RiskX</h1>
            <p style="color:#9CA3AF;">
                AI-POWERED CREDIT RISK INTELLIGENCE
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([1, 1.5, 1])

    with center:
        st.markdown("## Welcome")
        st.caption("Sign in to access your credit risk workspace.")

        login_tab, register_tab = st.tabs(["Login", "Register"])

        with login_tab:
            with st.form("login_form"):
                email = st.text_input("Email address")
                password = st.text_input(
                    "Password",
                    type="password",
                )

                submitted = st.form_submit_button(
                    "Login",
                    use_container_width=True,
                )

                if submitted:
                    if not email.strip() or not password:
                        st.error("Enter your email and password.")
                    else:
                        try:
                            result = api_request(
                                "/login",
                                {
                                    "email": email.strip(),
                                    "password": password,
                                },
                            )

                            st.session_state["riskx_token"] = (
                                result["access_token"]
                            )

                            st.session_state["riskx_user"] = (
                                result["user"]
                            )

                            st.session_state["riskx_results"] = None
                            st.session_state["riskx_input_data"] = None

                            st.rerun()

                        except Exception as error:
                            st.error(f"Login failed: {error}")

        with register_tab:
            with st.form("register_form"):
                username = st.text_input("Username")
                email = st.text_input(
                    "Email address",
                    key="register_email",
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    key="register_password",
                )

                confirm_password = st.text_input(
                    "Confirm password",
                    type="password",
                )

                submitted = st.form_submit_button(
                    "Create account",
                    use_container_width=True,
                )

                if submitted:
                    if not username.strip() or not email.strip():
                        st.error("Complete all required fields.")

                    elif not password:
                        st.error("Enter a password.")

                    elif password != confirm_password:
                        st.error("Passwords do not match.")

                    else:
                        try:
                            api_request(
                                "/register",
                                {
                                    "username": username.strip(),
                                    "email": email.strip(),
                                    "password": password,
                                },
                            )

                            st.success(
                                "Account created successfully. "
                                "Please log in."
                            )

                        except Exception as error:
                            st.error(f"Registration failed: {error}")


# --------------------------------------------------
# Session initialization
# --------------------------------------------------

if "riskx_results" not in st.session_state:
    st.session_state["riskx_results"] = None

if "riskx_input_data" not in st.session_state:
    st.session_state["riskx_input_data"] = None


# --------------------------------------------------
# Authentication gate
# --------------------------------------------------

if not st.session_state.get("riskx_user") or not st.session_state.get(
    "riskx_token"
):
    render_authentication()
    st.stop()


# --------------------------------------------------
# Sidebar account controls
# --------------------------------------------------

with st.sidebar:
    st.markdown("### Account")

    user = st.session_state["riskx_user"]

    st.write(f"**{user.get('username', 'User')}**")
    st.caption(user.get("email", ""))

    if user.get("role") == "admin":
        st.caption("Administrator")

    if st.button("Logout", use_container_width=True):
        for key in (
            "riskx_user",
            "riskx_token",
            "riskx_results",
            "riskx_input_data",
        ):
            st.session_state.pop(key, None)

        st.rerun()

    st.divider()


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
