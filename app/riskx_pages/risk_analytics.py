
"""MSME-RiskX — Portfolio Intelligence Workspace.

Interactive portfolio analytics built from prediction results generated
by the existing risk-assessment pipeline.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.helpers import (
    RISK_BINS,
    RISK_LABELS,
    RISK_COLORS,
    assign_risk_category,
    style_chart,
)


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

BG = "#0B1220"
PANEL = "#131F32"
BLUE = "#3B82F6"
RED = "#EF4444"
GREEN = "#22C55E"
AMBER = "#F59E0B"

PROBABILITY_COL = "Predicted Bankruptcy Probability"
PERCENT_COL = "Predicted Bankruptcy Probability (%)"
CATEGORY_COL = "Illustrative Risk Category"


def section_heading(number, title, subtitle):
    st.markdown(
        f"""
        <div style="
            margin-top:28px;
            margin-bottom:14px;
            padding-bottom:12px;
            border-bottom:1px solid #26364D;">
            <div style="
                color:#60A5FA;
                font-size:10px;
                font-weight:800;
                letter-spacing:2px;">
                {number} / PORTFOLIO INTELLIGENCE
            </div>
            <div style="
                color:#F1F5F9;
                font-size:25px;
                font-weight:750;
                margin-top:7px;">
                {title}
            </div>
            <div style="
                color:#94A3B8;
                font-size:13px;
                margin-top:5px;">
                {subtitle}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, description, accent="#60A5FA"):
    st.markdown(
        f"""
        <div style="
            background:linear-gradient(145deg,#17263D,#101B2D);
            border:1px solid #293B55;
            border-top:3px solid {accent};
            border-radius:13px;
            padding:19px;
            min-height:125px;">
            <div style="
                color:#94A3B8;
                font-size:12px;
                font-weight:600;">
                {label}
            </div>
            <div style="
                color:#F8FAFC;
                font-size:29px;
                font-weight:750;
                margin-top:12px;">
                {value}
            </div>
            <div style="
                color:#8295B2;
                font-size:11px;
                margin-top:5px;">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def prepare_results(results):
    """Normalize probability values without modifying original results."""

    df = results.copy()

    if PERCENT_COL in df.columns:
        probability = pd.to_numeric(df[PERCENT_COL], errors="coerce")
    elif PROBABILITY_COL in df.columns:
        probability = pd.to_numeric(df[PROBABILITY_COL], errors="coerce")
    else:
        raise ValueError(
            "The results DataFrame does not contain a recognized "
            "bankruptcy probability column."
        )

    probability = probability.replace([np.inf, -np.inf], np.nan)

    # The original probability column is normally stored between 0 and 1.
    # Percentage columns are normally stored between 0 and 100.
    if PERCENT_COL in df.columns:
        df["_probability_pct"] = probability
    else:
        max_value = probability.max()
        if pd.notna(max_value) and max_value <= 1:
            df["_probability_pct"] = probability * 100
        else:
            df["_probability_pct"] = probability

    df = df.dropna(subset=["_probability_pct"]).copy()
    df["_probability_pct"] = df["_probability_pct"].clip(0, 100)

    if CATEGORY_COL not in df.columns:
        df[CATEGORY_COL] = df["_probability_pct"].apply(
            lambda value: assign_risk_category(value / 100)
        )

    return df


# ---------------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------------

def render_page(model, expected_features, results):

    st.markdown(
        """
        <div style="
            padding:25px 27px;
            background:linear-gradient(115deg,#172C49,#101B2D);
            border:1px solid #29476B;
            border-radius:16px;
            margin-bottom:20px;">
            <div style="
                color:#60A5FA;
                font-size:11px;
                font-weight:800;
                letter-spacing:2px;">
                MSME-RISKX / INTELLIGENCE CENTER
            </div>
            <div style="
                color:#F8FAFC;
                font-size:30px;
                font-weight:800;
                margin-top:8px;">
                Portfolio Intelligence
            </div>
            <div style="
                color:#A8BAD2;
                font-size:14px;
                margin-top:8px;">
                Monitor model-estimated risk across assessed companies.
                Filter, compare and investigate portfolio-level patterns.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if results is None or len(results) == 0:
        st.info(
            "No prediction records are available yet. "
            "Run a risk assessment to populate portfolio analytics."
        )
        return

    try:
        df = prepare_results(results)
    except (ValueError, TypeError) as error:
        st.error(str(error))
        return

    if df.empty:
        st.warning("No valid probability records were found.")
        return

    # -----------------------------------------------------
    # 01 — PORTFOLIO CONTROLS
    # -----------------------------------------------------

    section_heading(
        "01",
        "Portfolio controls",
        "Filter assessment records to investigate a specific risk segment.",
    )

    min_probability = float(df["_probability_pct"].min())
    max_probability = float(df["_probability_pct"].max())

    if min_probability == max_probability:
        max_probability = min_probability + 0.01

    available_categories = [
        category
        for category in RISK_LABELS
        if category in df[CATEGORY_COL].astype(str).unique()
    ]

    filter_col1, filter_col2 = st.columns([1, 2])

    with filter_col1:
        selected_category = st.selectbox(
            "Risk category",
            ["All categories"] + available_categories,
            key="analytics_category_filter",
        )

    with filter_col2:
        probability_range = st.slider(
            "Estimated probability range (%)",
            min_value=float(min_probability),
            max_value=float(max_probability),
            value=(float(min_probability), float(max_probability)),
            step=0.1,
            key="analytics_probability_filter",
        )

    filtered = df.copy()

    if selected_category != "All categories":
        filtered = filtered[
            filtered[CATEGORY_COL].astype(str) == selected_category
        ]

    filtered = filtered[
        filtered["_probability_pct"].between(
            probability_range[0],
            probability_range[1],
        )
    ]

    if filtered.empty:
        st.warning("No companies match the selected filters.")
        return

    probabilities = filtered["_probability_pct"]

    # -----------------------------------------------------
    # 02 — PORTFOLIO PERFORMANCE
    # -----------------------------------------------------

    section_heading(
        "02",
        "Portfolio performance",
        "Live indicators calculated from the filtered assessment records.",
    )

    high_risk_count = int(
        (filtered[CATEGORY_COL].astype(str) == "High").sum()
    )

    highest_probability = float(probabilities.max())
    average_probability = float(probabilities.mean())

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        metric_card(
            "Companies analyzed",
            f"{len(filtered):,}",
            "Records in current selection",
            BLUE,
        )

    with k2:
        metric_card(
            "Average probability",
            f"{average_probability:.2f}%",
            "Mean model-estimated probability",
            AMBER,
        )

    with k3:
        metric_card(
            "High-risk records",
            f"{high_risk_count:,}",
            "Illustrative high-risk category",
            RED,
        )

    with k4:
        metric_card(
            "Highest probability",
            f"{highest_probability:.2f}%",
            "Maximum in current selection",
            RED,
        )

    # -----------------------------------------------------
    # 03 — RISK DISTRIBUTION
    # -----------------------------------------------------

    section_heading(
        "03",
        "Risk distribution",
        "Understand how model-estimated probabilities are distributed.",
    )

    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.markdown("#### Probability distribution")

        fig = px.histogram(
            filtered,
            x="_probability_pct",
            nbins=25,
            labels={
                "_probability_pct": "Estimated probability (%)",
                "count": "Companies",
            },
        )

        fig.update_traces(
            marker_color=BLUE,
            marker_line_color="#93C5FD",
            marker_line_width=0.6,
        )

        fig.update_layout(
            bargap=0.12,
            showlegend=False,
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch",
            key="analytics_probability_histogram",
        )

    with chart_right:
        st.markdown("#### Risk category composition")

        category_counts = (
            filtered[CATEGORY_COL]
            .astype(str)
            .value_counts()
            .reindex(RISK_LABELS, fill_value=0)
            .reset_index()
        )

        category_counts.columns = ["Risk Category", "Companies"]
        category_counts = category_counts[
            category_counts["Companies"] > 0
        ]

        if not category_counts.empty:
            fig = px.pie(
                category_counts,
                names="Risk Category",
                values="Companies",
                color="Risk Category",
                color_discrete_map=RISK_COLORS,
                hole=0.65,
            )

            fig.update_traces(
                textposition="inside",
                textinfo="label+percent",
                marker=dict(line=dict(color=BG, width=3)),
            )

            st.plotly_chart(
                style_chart(fig),
                width="stretch",
                key="analytics_category_donut",
            )

    # -----------------------------------------------------
    # 04 — PROBABILITY SEGMENTATION
    # -----------------------------------------------------

    section_heading(
        "04",
        "Probability segmentation",
        "Compare the number of companies across probability intervals.",
    )

    bins = [0, 5, 10, 20, 40, 60, 80, 100]
    labels = [
        "0–5%",
        "5–10%",
        "10–20%",
        "20–40%",
        "40–60%",
        "60–80%",
        "80–100%",
    ]

    segmentation = pd.cut(
        probabilities,
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    segment_counts = (
        segmentation.value_counts()
        .reindex(labels, fill_value=0)
        .rename_axis("Probability interval")
        .reset_index(name="Companies")
    )

    fig = px.bar(
        segment_counts,
        x="Probability interval",
        y="Companies",
        text="Companies",
    )

    fig.update_traces(
        marker_color=BLUE,
        textposition="outside",
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        style_chart(fig),
        width="stretch",
        key="analytics_probability_segments",
    )

    # -----------------------------------------------------
    # 05 — PORTFOLIO RISK ALERTS
    # -----------------------------------------------------

    section_heading(
        "05",
        "Portfolio risk alerts",
        "Records that may deserve closer review based on model output.",
    )

    elevated = filtered[filtered["_probability_pct"] >= 60]
    high_category = filtered[
        filtered[CATEGORY_COL].astype(str) == "High"
    ]

    alert_left, alert_right = st.columns(2)

    with alert_left:
        st.markdown("#### Elevated probability records")

        st.markdown(
            f"""
            <div style="
                background:#351F2B;
                border:1px solid #71313D;
                border-radius:12px;
                padding:18px;
                color:#FCA5A5;">
                <div style="font-size:25px;font-weight:800;">
                    {len(elevated)}
                </div>
                <div style="font-size:13px;margin-top:5px;">
                    Record(s) have an estimated probability of 60% or higher.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with alert_right:
        st.markdown("#### High-risk category records")

        st.markdown(
            f"""
            <div style="
                background:#34321B;
                border:1px solid #70642B;
                border-radius:12px;
                padding:18px;
                color:#FDE68A;">
                <div style="font-size:25px;font-weight:800;">
                    {len(high_category)}
                </div>
                <div style="font-size:13px;margin-top:5px;">
                    Record(s) are classified in the illustrative high-risk category.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------
    # 06 — COMPANY RISK LEADERBOARD
    # -----------------------------------------------------

    section_heading(
        "06",
        "Company risk leaderboard",
        "Rank companies by their model-estimated bankruptcy probability.",
    )

    company_column = next(
        (
            col
            for col in [
                "Company",
                "Company Name",
                "company_name",
                "Name",
            ]
            if col in filtered.columns
        ),
        None,
    )

    leaderboard = filtered.sort_values(
        "_probability_pct",
        ascending=False,
    ).head(10).copy()

    leaderboard.insert(
        0,
        "Rank",
        range(1, len(leaderboard) + 1),
    )

    if company_column:
        leaderboard["Company"] = leaderboard[company_column].astype(str)
    else:
        leaderboard["Company"] = [
            f"Company {index + 1}"
            for index in range(len(leaderboard))
        ]

    leaderboard["Estimated probability"] = leaderboard[
        "_probability_pct"
    ].map(lambda value: f"{value:.2f}%")

    leaderboard["Risk Category"] = leaderboard[
        CATEGORY_COL
    ].astype(str)

    st.dataframe(
        leaderboard[
            [
                "Rank",
                "Company",
                "Estimated probability",
                "Risk Category",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    # -----------------------------------------------------
    # 07 — FINANCIAL RISK DRIVER EXPLORER
    # -----------------------------------------------------

    section_heading(
        "07",
        "Financial risk driver explorer",
        "Explore numerical associations between supplied financial features "
        "and model-estimated probabilities.",
    )

    excluded_columns = {
        PROBABILITY_COL,
        PERCENT_COL,
        CATEGORY_COL,
        "_probability_pct",
    }

    numeric_features = filtered.select_dtypes(
        include=np.number
    ).columns.tolist()

    numeric_features = [
        col for col in numeric_features
        if col not in excluded_columns
    ]

    if len(numeric_features) >= 1 and len(filtered) >= 3:
        correlation_frame = filtered[
            numeric_features + ["_probability_pct"]
        ].copy()

        correlations = (
            correlation_frame.corr(method="spearman")[
                "_probability_pct"
            ]
            .drop("_probability_pct")
            .dropna()
        )

        if not correlations.empty:
            correlations = correlations.reindex(
                correlations.abs()
                .sort_values(ascending=True)
                .index
            )

            driver_data = correlations.reset_index()
            driver_data.columns = ["Financial Feature", "Correlation"]

            fig = px.bar(
                driver_data,
                x="Correlation",
                y="Financial Feature",
                orientation="h",
                color="Correlation",
                color_continuous_scale="RdBu_r",
                range_color=[-1, 1],
            )

            fig.add_vline(
                x=0,
                line_dash="dash",
                line_color="#94A3B8",
            )

            st.plotly_chart(
                style_chart(fig),
                width="stretch",
                key="analytics_financial_drivers",
            )

            st.caption(
                "Correlation indicates association, not causation. "
                "These exploratory values do not establish that a "
                "feature causes bankruptcy."
            )
        else:
            st.info(
                "There is not enough variation in the available numerical "
                "features to calculate correlations."
            )
    else:
        st.info(
            "Financial feature analysis requires at least one numerical "
            "feature and three valid assessment records."
        )

    # -----------------------------------------------------
    # 08 — EXPORT
    # -----------------------------------------------------

    section_heading(
        "08",
        "Export portfolio results",
        "Download the records currently visible under your selected filters.",
    )

    export_df = filtered.drop(
        columns=["_probability_pct"],
        errors="ignore",
    )

    csv_data = export_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download filtered portfolio CSV",
        data=csv_data,
        file_name="msme_riskx_portfolio_analysis.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.caption(
        "Important: All probabilities and risk categories are model-estimated "
        "research outputs. They do not establish actual future outcomes, "
        "creditworthiness, or a lending decision."
    )
