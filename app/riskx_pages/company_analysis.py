
"""Company Intelligence Dossier — MSME-RiskX."""

import html
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.helpers import RISK_COLORS


# ---------------------------------------------------------
# SAFE DISPLAY HELPERS
# ---------------------------------------------------------

def display_safe_value(value):
    """Convert mixed Pandas/NumPy values into safe display strings."""
    if value is None:
        return "—"

    try:
        if pd.isna(value):
            return "—"
    except (TypeError, ValueError):
        pass

    if isinstance(value, (int, float, np.number)):
        return f"{value:.6g}"

    return str(value)


def render_html(content):
    """Render trusted page HTML directly instead of parsing it as Markdown."""
    cleaned_html = textwrap.dedent(content).strip()
    st.html(cleaned_html)


# ---------------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------------

def render_page(model, expected_features, results):

    # -----------------------------------------------------
    # PAGE STYLING
    # -----------------------------------------------------

    render_html("""
        <style>
        .dossier-hero {
            background:
                radial-gradient(circle at 90% 10%, #24466c 0%, transparent 35%),
                linear-gradient(120deg, #142640, #102039 65%, #172D49);
            border: 1px solid #29486D;
            border-radius: 18px;
            padding: 30px;
            margin: 12px 0 28px 0;
        }

        .dossier-eyebrow {
            color: #75B5FF;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 2px;
            margin-bottom: 13px;
        }

        .dossier-name {
            color: #F4F7FC;
            font-size: 29px;
            font-weight: 750;
            line-height: 1.25;
            margin: 0;
        }

        .dossier-subtitle {
            color: #A9BCD5;
            font-size: 13px;
            margin-top: 10px;
        }

        .intel-card {
            background: linear-gradient(145deg, #17263B, #111D30);
            border: 1px solid #293E5B;
            border-radius: 14px;
            padding: 20px;
            min-height: 132px;
        }

        .intel-label {
            color: #93A9C5;
            font-size: 10px;
            font-weight: 750;
            letter-spacing: 1px;
        }

        .intel-value {
            color: #F5F7FC;
            font-size: 28px;
            font-weight: 750;
            margin-top: 13px;
        }

        .intel-caption {
            color: #8298B5;
            font-size: 11px;
            margin-top: 6px;
        }

        .section-eyebrow {
            color: #6CAEFF;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 1.8px;
            margin-bottom: 7px;
        }

        .risk-panel {
            background: linear-gradient(145deg, #17263B, #111D30);
            border: 1px solid #304766;
            border-radius: 15px;
            padding: 24px;
            min-height: 250px;
        }

        .risk-high {
            border-left: 5px solid #F05252;
        }

        .risk-medium {
            border-left: 5px solid #F5AC36;
        }

        .risk-low {
            border-left: 5px solid #20C77A;
        }

        .risk-status {
            color: #F4F7FC;
            font-size: 25px;
            font-weight: 750;
            margin: 12px 0;
        }

        .risk-description {
            color: #A9BCD5;
            font-size: 13px;
            line-height: 1.7;
        }

        .dossier-note {
            background: #12243B;
            border: 1px solid #29486D;
            border-radius: 12px;
            padding: 14px 17px;
            color: #A9BCD5;
            font-size: 12px;
            line-height: 1.6;
            margin-top: 15px;
        }

        .company-index {
            color: #75B5FF;
            font-size: 11px;
            letter-spacing: 1px;
            font-weight: 700;
        }
        </style>
    """)

    # -----------------------------------------------------
    # CHECK ASSESSMENT RESULTS
    # -----------------------------------------------------

    if results is None or results.empty:
        st.info(
            "No company assessments are available yet. "
            "Open Risk Assessment and upload a prepared feature CSV."
        )
        return

    required_columns = [
        "Predicted Bankruptcy Probability",
        "Illustrative Risk Category",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in results.columns
    ]

    if missing_columns:
        st.error(f"Required prediction columns are missing: {missing_columns}")
        return

    # -----------------------------------------------------
    # COMPANY IDENTIFICATION
    # -----------------------------------------------------

    column_lookup = {
        str(column).strip().lower(): column
        for column in results.columns
    }

    id_col = None

    for candidate in (
        "company_name",
        "company",
        "company_id",
        "companyid",
        "business_name",
        "name",
        "id",
    ):
        if candidate in column_lookup:
            id_col = column_lookup[candidate]
            break

    if id_col is not None:
        choices = [
            str(value).strip()
            if pd.notna(value) and str(value).strip()
            else f"Record {index + 1}"
            for index, value in enumerate(results[id_col])
        ]
    else:
        choices = [
            f"Record {index + 1}"
            for index in range(len(results))
        ]

    st.markdown(
        '<div class="section-eyebrow">COMPANY LOOKUP / INVESTIGATION</div>',
        unsafe_allow_html=True,
    )

    selected = st.selectbox(
        "Select a company to investigate",
        range(len(choices)),
        format_func=lambda index: choices[index],
        key="company_analysis_select_company",
    )

    row = results.iloc[selected]
    company_name = choices[selected]

    # -----------------------------------------------------
    # RISK INFORMATION
    # -----------------------------------------------------

    try:
        probability = float(row["Predicted Bankruptcy Probability"])
        probability = float(np.clip(probability, 0, 1))
    except (TypeError, ValueError):
        st.error("Invalid probability value for the selected company.")
        return

    category = str(row["Illustrative Risk Category"]).strip()

    color = RISK_COLORS.get(category, "#60A5FA")

    category_class = {
        "High": "risk-high",
        "Medium": "risk-medium",
        "Low": "risk-low",
    }.get(category, "risk-medium")

    # -----------------------------------------------------
    # FEATURE INFORMATION
    # -----------------------------------------------------

    input_data = st.session_state.get("riskx_input_data")

    selected_features = None

    if (
        input_data is not None
        and selected < len(input_data)
    ):
        selected_features = input_data.iloc[selected]

    feature_count = (
        len(selected_features)
        if selected_features is not None
        else len(expected_features)
    )

    missing_count = (
        int(selected_features.isna().sum())
        if selected_features is not None
        else 0
    )

    # -----------------------------------------------------
    # COMPANY DOSSIER HEADER
    # -----------------------------------------------------

    safe_company_name = html.escape(company_name)

    render_html(f"""
        <div class="dossier-hero">
            <div class="dossier-eyebrow">
                MSME-RISKX / COMPANY INTELLIGENCE DOSSIER
            </div>
            <div class="dossier-name">{safe_company_name}</div>
            <div class="dossier-subtitle">
                Assessment record {selected + 1} of {len(results)}
                &nbsp; · &nbsp; Financial risk investigation
            </div>
        </div>
    """)

    # -----------------------------------------------------
    # COMPANY INTELLIGENCE METRICS
    # -----------------------------------------------------

    st.markdown("### Company intelligence")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (
            c1,
            "ESTIMATED PROBABILITY",
            f"{probability:.2%}",
            "Model-estimated output",
        ),
        (
            c2,
            "RISK CLASSIFICATION",
            category,
            "Illustrative risk category",
        ),
        (
            c3,
            "FEATURES ANALYSED",
            str(feature_count),
            "Available input variables",
        ),
        (
            c4,
            "MISSING VALUES",
            str(missing_count),
            "Selected company record",
        ),
    ]

    for column, label, value, caption in metrics:
        with column:
            safe_label = html.escape(label)
            safe_value = html.escape(value)
            safe_caption = html.escape(caption)

            render_html(f"""
                <div class="intel-card">
                    <div class="intel-label">{safe_label}</div>
                    <div class="intel-value">{safe_value}</div>
                    <div class="intel-caption">{safe_caption}</div>
                </div>
            """)

    st.divider()

    # -----------------------------------------------------
    # RISK INVESTIGATION
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-eyebrow">01 / RISK INVESTIGATION</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Bankruptcy probability profile")

    left, right = st.columns([1.05, 1])

    with left:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={
                    "suffix": "%",
                    "font": {
                        "size": 42,
                        "color": "#F1F5FF",
                    },
                },
                title={
                    "text": "Model-estimated probability",
                    "font": {
                        "size": 14,
                        "color": "#A9BCD5",
                    },
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "ticksuffix": "%",
                        "tickcolor": "#A9BCD5",
                    },
                    "bar": {
                        "color": color,
                        "thickness": 0.23,
                    },
                    "bgcolor": "#111D30",
                    "bordercolor": "#293E5B",
                    "steps": [
                        {
                            "range": [0, 5],
                            "color": "#153D32",
                        },
                        {
                            "range": [5, 20],
                            "color": "#493516",
                        },
                        {
                            "range": [20, 100],
                            "color": "#481F29",
                        },
                    ],
                },
            )
        )

        gauge.update_layout(
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#DCE6F7",
            margin=dict(l=20, r=20, t=55, b=15),
        )

        st.plotly_chart(
            gauge,
            width="stretch",
            config={"displayModeBar": False},
            key="company_dossier_gauge",
        )

    with right:
        safe_category = html.escape(category)

        render_html(f"""
            <div class="risk-panel {category_class}">
                <div class="section-eyebrow">
                    RISK CLASSIFICATION
                </div>

                <div class="risk-status" style="color:{color};">
                    {safe_category} Risk
                </div>

                <div class="risk-description">
                    Estimated probability: {probability:.2%}
                </div>

                <div class="dossier-note">
                    This category is an illustrative interpretation
                    of the model output. It is not a confirmed
                    bankruptcy outcome or lending decision.
                </div>
            </div>
        """)

        st.markdown("#### Assessment status")
        st.success("Prediction successfully generated.")

        st.markdown("#### What this result means")

        st.caption(
            "The probability is generated by the trained model "
            "using the supplied company features. Interpret it "
            "within the model's research scope."
        )

    st.divider()

    # -----------------------------------------------------
    # FINANCIAL FEATURE EXPLORER
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-eyebrow">02 / FINANCIAL INVESTIGATION</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Financial feature explorer")

    st.caption(
        "Search and inspect the original input values used "
        "for this company's assessment."
    )

    if selected_features is not None:

        feature_frame = pd.DataFrame({
            "Feature": selected_features.index.astype(str),
            "Input value": [
                display_safe_value(value)
                for value in selected_features.values
            ],
        })

        search = st.text_input(
            "Search financial features",
            placeholder="Search a feature name...",
            key="company_feature_search",
        )

        filtered = feature_frame[
            feature_frame["Feature"].str.contains(
                search,
                case=False,
                na=False,
            )
        ]

        st.dataframe(
            filtered,
            width="stretch",
            hide_index=True,
            height=350,
        )

        st.caption(
            f"Showing {len(filtered)} of {len(feature_frame)} features."
        )

    else:
        st.info(
            "Input feature values are unavailable in this session. "
            "Run the assessment again to populate the feature explorer."
        )

    st.divider()

    # -----------------------------------------------------
    # COMPLETE PREDICTION RECORD
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-eyebrow">03 / ASSESSMENT RECORD</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Complete prediction record")

    with st.expander("View all prediction fields"):

        safe_record = pd.DataFrame({
            "Field": row.index.astype(str),
            "Value": [
                display_safe_value(value)
                for value in row.values
            ],
        })

        st.dataframe(
            safe_record,
            width="stretch",
            hide_index=True,
        )
