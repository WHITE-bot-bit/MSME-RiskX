"""The Company Analysis page for the MSME-RiskX dashboard."""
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
    if results is None:

        st.info("Run a risk assessment first. Company-level analysis will appear here after predictions are generated.")

    else:

        st.markdown("Select a prediction row to inspect its probability and feature values.")

        column_lookup = {str(column).strip().lower(): column for column in results.columns}
        preferred_identifier = column_lookup.get("company_name")

        fallback_identifier = None
        if preferred_identifier is None:
            for candidate in ("company", "company_id", "companyid", "business_name", "name", "id"):
                if candidate in column_lookup:
                    fallback_identifier = column_lookup[candidate]
                    break

        id_col = preferred_identifier or fallback_identifier

        if id_col is not None:
            raw_names = results[id_col]
            choices = []
            for index, value in enumerate(raw_names.tolist()):
                if pd.isna(value) or not str(value).strip():
                    choices.append(f"Record {index + 1}")
                else:
                    choices.append(str(value).strip())

            selected = st.selectbox(
                "Select company",
                range(len(choices)),
                format_func=lambda i: choices[i],
                key="company_analysis_select_company",
            )
            st.caption(f"Selected: {choices[selected]}")
        else:
            
            choices = [f"Record {index + 1}" for index in range(len(results))]
            selected = st.selectbox(
                "Select company",
                range(len(choices)),
                format_func=lambda i: choices[i],
                key="company_analysis_select_company",
            )
            st.caption("No company-name or ID field was found; records are identified by CSV row number.")



        row = results.iloc[selected]

        probability = float(row["Predicted Bankruptcy Probability"])

        category = str(row["Illustrative Risk Category"])

        color = RISK_COLORS.get(category, "#60A5FA")

        c1, c2, c3 = st.columns(3)

        c1.metric("Predicted Bankruptcy Probability", f"{probability:.2%}")

        c2.metric("Illustrative Risk Category", category)

        c3.metric("Probability Score", f"{probability * 100:.2f} / 100")



        gauge = go.Figure(go.Indicator(

            mode="gauge+number",

            value=probability * 100,

            number={"suffix": "%", "font": {"color": "#F1F5FF"}},

            title={"text": "Model-estimated probability", "font": {"color": "#DCE6F7"}},

            gauge={

                "axis": {"range": [0, 100], "tickcolor": "#A8B5CC"},

                "bar": {"color": color},

                "bgcolor": "#111A2D",

                "bordercolor": "#293752",

                "steps": [

                    {"range": [0, 5], "color": "#153D32"},

                    {"range": [5, 20], "color": "#493516"},

                    {"range": [20, 100], "color": "#481F29"},

                ],

                "threshold": {"line": {"color": "#FFFFFF", "width": 3}, "thickness": 0.8, "value": probability * 100},

            },

        ))

        gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#DCE6F7", height=300, margin=dict(l=25, r=25, t=50, b=10))

        st.plotly_chart(gauge, width="stretch", key="company_probability_gauge")



        st.markdown("### Financial feature profile")

        input_data = st.session_state.get("riskx_input_data")

        if input_data is not None and selected < len(input_data):

            feature_values = input_data.iloc[selected].sort_values(key=lambda s: s.abs(), ascending=False)

            profile = feature_values.head(15).rename("Input value").reset_index()

            profile.columns = ["Feature", "Input value"]

            st.dataframe(profile, width="stretch", hide_index=True)

        else:

            st.info("Input feature values are not available in this session. Re-run the assessment to populate them.")



        st.markdown("### Selected record")

        st.dataframe(row.to_frame("Value"), width="stretch")
