"""The Model Insights page for the MSME-RiskX dashboard."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.helpers import (
    RISK_BINS, RISK_LABELS, RISK_COLORS, assign_risk_category,
    make_results_frame, style_chart, render_risk_cards, show_risk_distribution,
)

def render_page(model, expected_features, results):
    st.markdown("### Model and prediction interpretation")

    st.markdown(

        """

        <div class="riskx-panel">

        <strong>Model</strong><br>

        M3 — Finance-Enhanced XGBoost with an isotonic-calibrated artifact.<br><br>

        <strong>Output</strong><br>

        A model-estimated bankruptcy probability for each input row.<br><br>

        <strong>Important distinction</strong><br>

        Calibration can improve the agreement between predicted probabilities and observed outcomes on suitable validation data.

        It does not guarantee that predictions transfer to a different country, industry, or lending population.

        </div>

        """,

        unsafe_allow_html=True,

    )

    st.markdown("### Risk bands used in this dashboard")

    bands = pd.DataFrame({

        "Displayed category": ["Low", "Medium", "High"],

        "Probability band": ["0%–5%", ">5%–20%", ">20%"],

        "Interpretation": [

            "Lower model-estimated probability within this project's display bands",

            "Intermediate model-estimated probability within this project's display bands",

            "Higher model-estimated probability within this project's display bands",

        ],

    })

    st.dataframe(bands, width="stretch", hide_index=True)

    st.markdown("### Explainability options")

    st.write("- Use SHAP only after confirming the saved artifact type and compatibility.")

    st.write("- Report feature importance as model association, not proof of causation.")

    st.write("- Include ROC-AUC, PR-AUC, recall, precision, F1, Brier score, log loss, and calibration plots in research evaluation.")

    st.markdown("### Research limitations to document")

    st.write("- Dataset origin and population represented by the training data.")

    st.write("- Whether preprocessing at inference matches training preprocessing.")

    st.write("- Validation performance and calibration evidence.")

    st.write("- Suitability before applying predictions to real lending decisions.")
