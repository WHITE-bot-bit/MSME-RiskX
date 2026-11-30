"""The Risk Analytics page for the MSME-RiskX dashboard."""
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
    st.caption("Explore prediction results generated in this session.")

    if results is None:

        st.info("Run a risk assessment first to populate these analytics.")

    else:

        probabilities = results["Predicted Bankruptcy Probability"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Records", f"{len(results):,}")

        c2.metric("Mean Probability", f"{probabilities.mean():.2%}")

        c3.metric("Median Probability", f"{probabilities.median():.2%}")

        c4.metric("Probability Std. Dev.", f"{probabilities.std(ddof=0):.2%}")

        left, right = st.columns(2)

        with left:

            st.markdown("#### Probability distribution")

            fig = px.histogram(results, x="Predicted Bankruptcy Probability (%)", nbins=30)

            fig.update_traces(marker_color="#3B82F6", marker_line_color="#93C5FD", marker_line_width=0.5)

            st.plotly_chart(style_chart(fig), width="stretch", key="analytics_hist")

        with right:

            st.markdown("#### Risk category mix")

            counts = results["Illustrative Risk Category"].value_counts().reindex(RISK_LABELS, fill_value=0).reset_index()

            counts.columns = ["Risk Category", "Companies"]

            fig = px.pie(counts, names="Risk Category", values="Companies", color="Risk Category", color_discrete_map=RISK_COLORS, hole=0.58)

            fig.update_traces(textposition="inside", textinfo="label+percent")

            st.plotly_chart(style_chart(fig), width="stretch", key="analytics_pie")

        st.markdown("#### Probability summary")

        st.dataframe(probabilities.describe().to_frame("Probability"), width="stretch")

        st.markdown("#### Highest predicted probabilities")

        st.dataframe(

            results.nlargest(min(10, len(results)), "Predicted Bankruptcy Probability"),

            width="stretch",

            hide_index=True,

        )

        st.caption("These are model outputs for the uploaded dataset; they do not establish actual future outcomes.")
