
"""MSME-RiskX — Premium Risk Command Center."""

import html

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.helpers import RISK_LABELS, RISK_COLORS, style_chart


BG = "#0b1120"
PANEL = "#131f32"
BORDER = "#263b55"
TEXT = "#f8fafc"
MUTED = "#91a3ba"


def card(label, value, description, accent="#438ee8"):
    st.markdown(
        f"""
        <div class="riskx-kpi" style="border-top:3px solid {accent};">
            <div class="riskx-kpi-label">{label}</div>
            <div class="riskx-kpi-value">{value}</div>
            <div class="riskx-kpi-foot">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title, subtitle=None):
    st.markdown(
        f'<div class="riskx-section-title">{title}</div>',
        unsafe_allow_html=True,
    )
    if subtitle:
        st.caption(subtitle)


def render_hero(total, average):
    risk_color = (
        "#ef4444" if average > 0.20
        else "#f59e0b" if average > 0.05
        else "#22c55e"
    )

    gauge_value = max(0, min(average * 100, 100))

    left, right = st.columns([2.2, 1], gap="large")

    with left:
        st.markdown(
            """
            <div class="riskx-overview-hero">
                <div class="riskx-eyebrow">
                    FINANCIAL INTELLIGENCE / PORTFOLIO MONITORING
                </div>
                <div class="riskx-overview-title">
                    Risk Command Center
                </div>
                <div class="riskx-overview-subtitle">
                    A consolidated view of company-level estimated
                    bankruptcy probabilities, portfolio exposure
                    and financial risk intelligence.
                </div>
                <div style="margin-top:24px;color:#8ca7c8;font-size:12px;">
                    MSME-RiskX &nbsp; / &nbsp; AI-POWERED ANALYTICS
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            f"""
            <div class="riskx-overview-hero"
                 style="height:100%;text-align:center;">
                <div class="riskx-eyebrow">PORTFOLIO INDICATOR</div>
                <div style="
                    width:145px;height:145px;margin:18px auto;
                    border-radius:50%;
                    background:conic-gradient(
                        {risk_color} {gauge_value}%,
                        #26364b {gauge_value}% 100%
                    );
                    display:flex;align-items:center;
                    justify-content:center;">
                    <div style="
                        width:119px;height:119px;
                        background:#101b30;border-radius:50%;
                        display:flex;flex-direction:column;
                        align-items:center;justify-content:center;">
                        <div style="font-size:27px;font-weight:800;
                                    color:#f8fafc;">
                            {average:.1%}
                        </div>
                        <div style="font-size:10px;color:#91a3ba;">
                            AVG. PROBABILITY
                        </div>
                    </div>
                </div>
                <div style="font-size:12px;color:#91a3ba;">
                    {total:,} companies assessed
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_empty_state():
    render_hero(0, 0)

    section("Your portfolio starts here")

    st.info(
        "No assessment results are available yet. "
        "Upload your prepared company feature CSV to begin."
    )

    a, b, c = st.columns(3)

    with a:
        st.markdown("### 01 / Import")
        st.caption("Upload company financial features.")

    with b:
        st.markdown("### 02 / Assess")
        st.caption("Validate features and estimate risk.")

    with c:
        st.markdown("### 03 / Understand")
        st.caption("Explore predictions and portfolio insights.")

    st.button(
        "Start a company assessment →",
        type="primary",
        width="stretch",
        on_click=lambda: st.session_state.update(
            {"riskx_page": "Risk Assessment"}
        ),
    )


def render_insights(total, average, high, high_pct, highest, low, medium):
    section(
        "AI Portfolio Intelligence",
        "Observations calculated from the current assessment results.",
    )

    left, right = st.columns([1.5, 1], gap="large")

    with left:
        st.markdown(
            """
            <div class="riskx-overview-hero"
                 style="margin-top:0;padding:23px;">
                <div class="riskx-eyebrow">PORTFOLIO OBSERVATIONS</div>
            """,
            unsafe_allow_html=True,
        )

        if high > 0:
            st.markdown(
                f"""
                <div style="padding:9px 0;color:#fca5a5;">
                    ● <b>{high:,} companies</b> fall in the
                    illustrative High-risk category.
                    This represents {high_pct:.1f}% of the assessed batch.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "● No assessed companies currently fall in the "
                "illustrative High-risk category."
            )

        st.markdown(
            f"""
            <div style="padding:9px 0;color:#cbd5e1;">
                ● Average estimated bankruptcy probability:
                <b>{average:.1%}</b>.
            </div>
            <div style="padding:9px 0;color:#cbd5e1;">
                ● Maximum observed estimated probability:
                <b>{highest:.1%}</b>.
            </div>
            <div style="padding:9px 0;color:#cbd5e1;">
                ● The portfolio contains {low:,} Low-risk and
                {medium:,} Medium-risk records.
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            f"""
            <div class="riskx-risk-card" style="height:100%;">
                <div class="riskx-eyebrow">ASSESSMENT SNAPSHOT</div>
                <div style="font-size:35px;font-weight:800;
                            color:#f8fafc;margin:15px 0;">
                    {total:,}
                </div>
                <div class="riskx-muted">Total companies assessed</div>
                <hr style="border-color:#263b55;">
                <div class="riskx-muted">
                    These observations summarize model outputs.
                    They are not lending recommendations or
                    independent credit decisions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_page(model, expected_features, results):

    if results is None or results.empty:
        render_empty_state()
        return

    required = [
        "Predicted Bankruptcy Probability",
        "Illustrative Risk Category",
    ]

    missing = [column for column in required if column not in results.columns]

    if missing:
        st.error("Required assessment columns are missing: " + ", ".join(missing))
        return

    data = results.copy()

    data["Predicted Bankruptcy Probability"] = pd.to_numeric(
        data["Predicted Bankruptcy Probability"], errors="coerce"
    )

    data = data.dropna(
        subset=["Predicted Bankruptcy Probability"]
    )

    if data.empty:
        st.warning("No valid probability values are available.")
        return

    probabilities = data["Predicted Bankruptcy Probability"]
    categories = data["Illustrative Risk Category"]

    total = len(data)
    average = probabilities.mean()
    highest = probabilities.max()

    counts = categories.value_counts().reindex(
        RISK_LABELS, fill_value=0
    )

    low = int(counts.get("Low", 0))
    medium = int(counts.get("Medium", 0))
    high = int(counts.get("High", 0))

    high_pct = high / total * 100

    # Create the percentage column only if not already present.
    if "Predicted Bankruptcy Probability (%)" not in data.columns:
        data["Predicted Bankruptcy Probability (%)"] = probabilities * 100

    # HERO
    render_hero(total, average)

    # KPI CARDS
    section("Portfolio performance", "Key indicators from the current assessment batch.")

    kpis = [
        ("COMPANIES ANALYZED", f"{total:,}", "Total records assessed", "#438ee8"),
        ("AVERAGE PROBABILITY", f"{average:.1%}", "Mean estimated probability", "#8b9cf7"),
        ("HIGH-RISK RECORDS", f"{high:,}", f"{high_pct:.1f}% of the portfolio", "#ef4444"),
        ("HIGHEST PROBABILITY", f"{highest:.1%}", "Maximum observed probability", "#f59e0b"),
    ]

    cols = st.columns(4, gap="medium")

    for col, item in zip(cols, kpis):
        with col:
            card(*item)

    # RISK COMPOSITION
    section("Portfolio risk composition")

    risk_data = [
        ("LOW RISK", low, "#22c55e"),
        ("MEDIUM RISK", medium, "#f59e0b"),
        ("HIGH RISK", high, "#ef4444"),
    ]

    cols = st.columns(3, gap="medium")

    for col, (label, count, color) in zip(cols, risk_data):
        percentage = count / total * 100

        with col:
            st.markdown(
                f"""
                <div class="riskx-risk-card">
                    <div class="riskx-risk-label">{label}</div>
                    <div class="riskx-risk-value">{count:,}</div>
                    <div class="riskx-muted">
                        {percentage:.1f}% of assessed companies
                    </div>
                    <div class="riskx-risk-track">
                        <div class="riskx-risk-fill"
                             style="width:{percentage}%;background:{color};">
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # CHARTS
    section("Risk analytics", "Explore the distribution of estimated probabilities.")

    chart1, chart2 = st.columns(2, gap="large")

    with chart1:
        st.markdown("**Risk category distribution**")

        fig = px.pie(
            names=counts.index,
            values=counts.values,
            hole=0.72,
            color=counts.index,
            color_discrete_map=RISK_COLORS,
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent",
            marker=dict(line=dict(color=BG, width=3)),
        )

        fig.update_layout(
            showlegend=True,
            legend_title_text="Risk category",
            annotations=[
                dict(
                    text=f"<b>{total:,}</b><br>Companies",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=16, color=TEXT),
                )
            ],
        )

        st.plotly_chart(
            style_chart(fig, 340),
            width="stretch",
            key="overview_risk_donut",
        )

    with chart2:
        st.markdown("**Probability distribution**")

        fig = px.histogram(
            data,
            x="Predicted Bankruptcy Probability (%)",
            nbins=24,
        )

        fig.update_traces(
            marker_color="#438ee8",
            marker_line_color="#8dbdff",
            marker_line_width=0.6,
        )

        fig.update_layout(
            xaxis_title="Estimated probability (%)",
            yaxis_title="Company count",
            bargap=0.08,
        )

        st.plotly_chart(
            style_chart(fig, 340),
            width="stretch",
            key="overview_probability_distribution",
        )

    # INSIGHTS
    render_insights(
        total, average, high, high_pct, highest, low, medium
    )

    # COMPANY INTELLIGENCE
    section("Company intelligence", "Review records that need closer attention.")

    name_candidates = [
        column for column in data.columns
        if column.lower() in {
            "company", "company_name", "company_id",
            "name", "id", "companyid"
        }
    ]

    display_cols = name_candidates[:1] + [
        "Predicted Bankruptcy Probability (%)",
        "Illustrative Risk Category",
    ]

    high_risk = (
        data[categories.loc[data.index] == "High"]
        .sort_values(
            "Predicted Bankruptcy Probability",
            ascending=False,
        )
        .head(10)
        .copy()
    )

    recent = data.tail(min(10, total)).iloc[::-1].copy()

    for frame in (high_risk, recent):
        frame["Predicted Bankruptcy Probability (%)"] = (
            frame["Predicted Bankruptcy Probability (%)"].round(2)
        )

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("**Highest-risk companies**")

        if high_risk.empty:
            st.success("No companies currently fall in the High-risk band.")
        else:
            st.dataframe(
                high_risk[display_cols],
                width="stretch",
                hide_index=True,
                height=300,
            )

    with right:
        st.markdown("**Recent assessment records**")

        st.dataframe(
            recent[display_cols],
            width="stretch",
            hide_index=True,
            height=300,
        )

    st.divider()

    st.caption(
        "MSME-RiskX Research Prototype | Illustrative thresholds: "
        "Low ≤ 5%, Medium > 5%–20%, High > 20%. "
        "These thresholds are not universal lending standards. "
        "Model outputs are not lending decisions."
    )
