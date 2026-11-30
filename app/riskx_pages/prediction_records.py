"""The Prediction Records page for the MSME-RiskX dashboard."""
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
    st.caption("View and filter results generated in this session.")

    if results is None:

        st.info("No predictions are available yet. Start with Risk Assessment.")

    else:

        category_filter = st.multiselect("Filter by risk category", RISK_LABELS, default=RISK_LABELS)

        min_probability, max_probability = st.slider(

            "Probability range (%)",

            min_value=0.0,

            max_value=100.0,

            value=(0.0, 100.0),

            step=1.0,

        )

        filtered = results[

            results["Illustrative Risk Category"].astype(str).isin(category_filter)

            & results["Predicted Bankruptcy Probability (%)"].between(min_probability, max_probability)

        ]
        st.caption(f"Showing {len(filtered):,} of {len(results):,} records")

        st.dataframe(filtered, width="stretch", height=480, hide_index=True)
