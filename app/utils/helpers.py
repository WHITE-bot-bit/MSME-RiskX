"""Shared data and chart helpers used by page modules."""
import pandas as pd
import plotly.express as px
import streamlit as st

RISK_BINS = [-0.000001, 0.05, 0.20, 1.000001]

RISK_LABELS = ["Low", "Medium", "High"]

RISK_COLORS = {"Low": "#22C55E", "Medium": "#F59E0B", "High": "#EF4444"}

def assign_risk_category(probabilities):

    """Apply the project's illustrative probability thresholds."""

    return pd.cut(

        probabilities,

        bins=RISK_BINS,

        labels=RISK_LABELS,

        include_lowest=True,

    )

def make_results_frame(data, probabilities):

    results = data.copy()

    results["Predicted Bankruptcy Probability"] = probabilities

    results["Predicted Bankruptcy Probability (%)"] = probabilities * 100

    results["Illustrative Risk Category"] = assign_risk_category(probabilities)

    return results

def style_chart(fig, height=350):

    fig.update_layout(

        paper_bgcolor="rgba(0,0,0,0)",

        plot_bgcolor="rgba(0,0,0,0)",

        font_color="#DCE6F7",

        margin=dict(l=12, r=12, t=28, b=12),

        height=height,

    )

    fig.update_xaxes(gridcolor="#26334C", zerolinecolor="#26334C")

    fig.update_yaxes(gridcolor="#26334C", zerolinecolor="#26334C")

    return fig

def render_risk_cards(low_count, medium_count, high_count):
    """Render compact risk cards using valid, uninterrupted HTML blocks."""
    cards = [
        ("LOW RISK", low_count, "Probability ≤ 5%", "#102D27", "#22C55E", "#4ADE80", "#BBF7D0"),
        ("MEDIUM RISK", medium_count, "Probability > 5% to 20%", "#352710", "#F59E0B", "#FBBF24", "#FDE68A"),
        ("HIGH RISK", high_count, "Probability > 20%", "#35191F", "#EF4444", "#F87171", "#FECACA"),
    ]
    columns = st.columns(3, gap="medium")
    for column, (label, count, description, bg, border, value_color, description_color) in zip(columns, cards):
        with column:
            card_html = (
                f'<div class="riskx-risk-card" style="background:linear-gradient(135deg,{bg},{bg});border:1px solid {border};">'
                f'<div class="riskx-risk-label" style="color:{description_color};">{label}</div>'
                f'<div class="riskx-risk-count" style="color:{value_color};">{count:,}</div>'
                f'<div class="riskx-risk-description" style="color:{description_color};">{description}</div>'
                '</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)

def show_risk_distribution(results, key_prefix="riskx"):

    categories = results["Illustrative Risk Category"]

    counts = categories.value_counts().reindex(RISK_LABELS, fill_value=0)

    fig = px.bar(

        x=counts.index,

        y=counts.values,

        color=counts.index,

        color_discrete_map=RISK_COLORS,

        labels={"x": "Risk Category", "y": "Number of Companies"},

    )

    fig.update_layout(showlegend=False, xaxis_title="Risk Category", yaxis_title="Number of Companies")

    st.plotly_chart(style_chart(fig), width="stretch", key=f"{key_prefix}_category_chart")



    fig_hist = px.histogram(

        results,

        x="Predicted Bankruptcy Probability (%)",

        nbins=25,

        labels={"Predicted Bankruptcy Probability (%)": "Predicted Probability (%)"},

    )

    fig_hist.update_traces(marker_color="#3B82F6", marker_line_color="#93C5FD", marker_line_width=0.5)

    fig_hist.update_layout(xaxis_title="Predicted Probability (%)", yaxis_title="Number of Records")

    st.plotly_chart(style_chart(fig_hist), width="stretch", key=f"{key_prefix}_probability_histogram")
