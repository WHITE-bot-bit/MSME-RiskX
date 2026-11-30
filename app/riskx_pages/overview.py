"""The Overview page for the MSME-RiskX dashboard."""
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
    st.markdown('<div class="riskx-hero-title">AI MSME Credit Risk Assistant</div>', unsafe_allow_html=True)

    st.markdown('<div class="riskx-hero-subtitle">Explainable, finance-aware bankruptcy-risk analysis</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="riskx-note">A research decision-support prototype that estimates bankruptcy probability from company financial features. '
        'It does not make lending decisions.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Risk Overview")

    if results is None or results.empty:
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        k1.metric("Companies Analyzed", "—")
        k2.metric("Average Probability", "—")
        k3.metric("High-Risk Records", "—")
        k4.metric("Highest Probability", "—")
        st.info("No prediction results yet. Open **Risk Assessment** from the left navigation, upload your prepared feature CSV, and run the analysis.")
        st.markdown("### How to get started")
        step1, step2, step3 = st.columns(3, gap="medium")
        with step1:
            st.markdown('<div class="riskx-panel"><div class="riskx-step">01 · INPUT</div><h4>Upload data</h4><p class="riskx-muted">Provide company financial features in CSV format.</p></div>', unsafe_allow_html=True)
        with step2:
            st.markdown('<div class="riskx-panel"><div class="riskx-step">02 · ASSESS</div><h4>Run analysis</h4><p class="riskx-muted">Validate required fields and estimate probabilities.</p></div>', unsafe_allow_html=True)
        with step3:
            st.markdown('<div class="riskx-panel"><div class="riskx-step">03 · EXPLORE</div><h4>Review results</h4><p class="riskx-muted">Inspect risk categories, charts, and downloadable records.</p></div>', unsafe_allow_html=True)
    else:
        probabilities = results["Predicted Bankruptcy Probability"]
        categories = results["Illustrative Risk Category"]
        high_count = int((categories == "High").sum())
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        k1.metric("Companies Analyzed", f"{len(results):,}")
        k2.metric("Average Probability", f"{probabilities.mean():.1%}")
        k3.metric("High-Risk Records", f"{high_count:,}", f"{high_count / len(results):.1%} of this upload")
        k4.metric("Highest Probability", f"{probabilities.max():.1%}")

        st.markdown("### Risk Distribution")
        chart1, chart2 = st.columns(2, gap="large")
        with chart1:
            st.markdown("#### Risk category mix")
            counts = categories.value_counts().reindex(RISK_LABELS, fill_value=0)
            fig = px.pie(
                names=counts.index, values=counts.values, hole=0.62,
                color=counts.index, color_discrete_map=RISK_COLORS,
            )
            fig.update_traces(textposition="inside", textinfo="percent", marker=dict(line=dict(color="#06172D", width=3)))
            fig.update_layout(
                showlegend=True, legend_title_text="",
                annotations=[dict(text=f"<b>{len(results):,}</b><br>Companies", x=0.5, y=0.5, showarrow=False,
                                   font=dict(size=15, color="#F1F5FF"))],
            )
            st.plotly_chart(style_chart(fig, 330), width="stretch", key="overview_risk_donut")
        with chart2:
            st.markdown("#### Probability distribution")
            fig = px.histogram(results, x="Predicted Bankruptcy Probability (%)", nbins=24)
            fig.update_traces(marker_color="#49A5FF", marker_line_color="#9BCFFF", marker_line_width=0.5)
            fig.update_layout(xaxis_title="Predicted probability (%)", yaxis_title="Companies")
            st.plotly_chart(style_chart(fig, 330), width="stretch", key="overview_probability_distribution")

        st.markdown("### Company Review")
        table1, table2 = st.columns(2, gap="large")
        name_candidates = [column for column in results.columns if column.lower() in {"company", "company_name", "company_id", "name", "id", "companyid"}]
        display_cols = name_candidates[:1] + ["Predicted Bankruptcy Probability (%)", "Illustrative Risk Category"]
        with table1:
            st.markdown("#### Highest-risk companies")
            high_risk = results[categories == "High"].sort_values("Predicted Bankruptcy Probability", ascending=False).head(10).copy()
            if high_risk.empty:
                st.success("No companies fall in the current illustrative High-risk band.")
            else:
                high_risk["Predicted Bankruptcy Probability (%)"] = high_risk["Predicted Bankruptcy Probability (%)"].round(2)
                st.dataframe(high_risk[display_cols], width="stretch", hide_index=True, height=300)
        with table2:
            st.markdown("#### Recent assessment records")
            recent = results.tail(min(10, len(results))).iloc[::-1].copy()
            recent["Predicted Bankruptcy Probability (%)"] = recent["Predicted Bankruptcy Probability (%)"].round(2)
            st.dataframe(recent[display_cols], width="stretch", hide_index=True, height=300)

        st.caption("Illustrative project thresholds: Low ≤ 5%, Medium > 5%–20%, High > 20%. These are not universal lending standards.")
