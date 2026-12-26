from pathlib import Path

import joblib

import numpy as np

import pandas as pd

import plotly.express as px

import plotly.graph_objects as go

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "m3_calibrated_isotonic.pkl"

st.set_page_config(

    page_title="AI MSME Credit Risk Assistant",

    page_icon="📊",

    layout="wide",

    initial_sidebar_state="expanded",

)

st.markdown(

    """

    <style>

    .stApp { background: #0B1020; color: #E5EAF5; }

    .block-container { max-width: 1900px; padding-top: 4.25rem !important; padding-bottom: 1.5rem; padding-left: 1rem; padding-right: 1rem; }

    section[data-testid="stSidebar"] { background: linear-gradient(180deg,#06162D 0%,#071B35 100%); border-right: 1px solid #17365B; min-width: 250px; }

    section[data-testid="stSidebar"] > div { padding-top: 1.5rem; }

    h1, h2, h3, h4 { color: #F1F5FF !important; letter-spacing: -0.025em; }

    p, label, .stCaption { color: #A8B5CC; }

    div[data-testid="stMetric"] {

        background: linear-gradient(145deg, #071D38, #06162B);

        border: 1px solid #173A61; padding: 15px 16px; border-radius: 13px;

        box-shadow: 0 8px 24px rgba(0,0,0,0.16); min-height: 112px;

    }

    div[data-testid="stMetricLabel"] p { font-size: 0.88rem !important; }

    div[data-testid="stMetricDelta"] { font-size: 0.78rem !important; }

    div[data-testid="stPlotlyChart"] { background: #06172D; border: 1px solid #173A61; border-radius: 13px; padding: 5px 7px; }

    div[data-testid="stDataFrame"] { background: #06172D; border: 1px solid #173A61; border-radius: 12px; }

    h1 { font-size: 1.85rem !important; }

    h2 { font-size: 1.3rem !important; }

    h3 { font-size: 1.03rem !important; }

    div[data-testid="stMetricLabel"] { color: #A8B5CC !important; }

    div[data-testid="stMetricValue"] { color: #F3F7FF !important; font-weight: 700; }

    .stButton > button {

        min-height: 44px; width: 100%; border-radius: 7px; border: 1px solid #29415F;

        background: #111A2D; color: #DCE6F7; font-weight: 600; text-align: left;

    }

    .stButton > button:hover { background: #1B3150; border-color: #60A5FA; color: #FFFFFF; }
    section[data-testid="stSidebar"] .stButton > button { justify-content: flex-start; text-align: left; padding-left: 1rem; }

    .stDownloadButton > button {

        min-height: 42px; border-radius: 10px; border: 1px solid #3B82F6;

        background: #142544; color: #DBEAFE; font-weight: 600;

    }

    [data-testid="stFileUploader"] {
        background: #111A2D; border: 1px dashed #3B82F6; border-radius: 14px; padding: 14px;
        min-height: 150px;
    }

    /* Once a file is selected, hide the extra browse/add control while retaining
       the selected file's remove control. This keeps the uploader visually tidy. */
    [data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"]) [data-testid="stFileUploaderDropzone"] button {
        display: none !important;
    }

    .riskx-upload-spacer { height: 18px; width: 100%; }
    .riskx-input-requirements { margin-bottom: 18px; }

    [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid #293752; border-radius: 10px; }

    [data-testid="stAlert"] { border-radius: 12px; }

    hr { border-color: #26334C; }

    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {

        background-color: #111A2D; border-color: #334155; color: #E5EAF5;

    }

    a { color: #60A5FA !important; }

    .riskx-eyebrow {

        color: #60A5FA; text-transform: uppercase; letter-spacing: 0.14em;

        font-size: 0.72rem; font-weight: 700;

    }

    .riskx-panel {

        background: #111A2D; border: 1px solid #293752; border-radius: 15px; padding: 20px;

    }

    .riskx-muted { color: #94A3B8; font-size: 0.9rem; }

    .riskx-brand { font-size: 1.35rem; font-weight: 800; color: #F1F5FF; letter-spacing: -0.04em; }
    .riskx-top-brand { padding: 7px 2px 16px 2px; }
    .riskx-top-title { font-size: 2rem; font-weight: 850; line-height: 1.15; color: #F1F5FF; letter-spacing: -0.045em; margin-top: 5px; }
    .riskx-top-subtitle { color: #9FB2CC; font-size: 0.98rem; margin-top: 7px; }
    .riskx-page-title { font-size: 1.75rem; font-weight: 800; line-height: 1.2; color: #F1F5FF; letter-spacing: -0.035em; margin: 0.4rem 0 0.55rem 0; }
    div[data-testid="stHorizontalBlock"]:has(.riskx-page-title) { align-items: flex-start; }
    .riskx-page-title + div { margin-top: 0.25rem; }
    .riskx-hero-title { font-size: clamp(1.8rem, 3vw, 2.5rem); font-weight: 850; line-height: 1.14; color: #F1F5FF; letter-spacing: -0.045em; margin: 0.4rem 0 0.45rem 0; }
    .riskx-hero-subtitle { color: #9FB2CC; font-size: 1.05rem; margin-bottom: 1.25rem; }
    .riskx-step { color: #60A5FA; text-transform: uppercase; letter-spacing: 0.12em; font-size: 0.72rem; font-weight: 800; }
    .riskx-risk-card { overflow: hidden; }
    div[data-testid="stHorizontalBlock"] { gap: 1rem; }
    div[data-testid="stPlotlyChart"] { margin-bottom: 0.5rem; }
    .riskx-note { margin: 0.8rem 0 1.5rem 0; }
    @media (max-width: 900px) { .riskx-top-title { font-size: 1.55rem; } }


    .riskx-risk-card { border-radius: 16px; padding: 22px 16px; text-align: center; min-height: 145px; }

    .riskx-risk-label { font-size: 13px; font-weight: 700; letter-spacing: 0.12em; }

    .riskx-risk-count { font-size: 38px; font-weight: 800; line-height: 1.5; }

    .riskx-risk-description { font-size: 13px; }

    .riskx-note {

        background: #111A2D; border-left: 3px solid #3B82F6; padding: 12px 16px;

        border-radius: 8px; color: #B9C7DD;

    }

    </style>

    """,

    unsafe_allow_html=True,

)



# =========================================================

# 3. HELPERS

# =========================================================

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





# =========================================================
# 4. SIDEBAR WORKSPACE AND VERTICAL BUTTON NAVIGATION
# =========================================================
NAV_ITEMS = [
    "Overview",
    "Risk Assessment",
    "Company Analysis",
    "Risk Analytics",
    "Prediction Records",
    "Model Insights",
    "About the Model",
]
if "riskx_page" not in st.session_state:
    st.session_state["riskx_page"] = "Overview"

def set_riskx_page(target_page):
    st.session_state["riskx_page"] = target_page

with st.sidebar:
    st.markdown('<div class="riskx-brand">◈ AI MSME Credit Risk Assistant</div>', unsafe_allow_html=True)
    st.caption("FINANCIAL RISK INTELLIGENCE")
    st.divider()
    st.markdown("#### NAVIGATION")
    for nav_item in NAV_ITEMS:
        is_active = st.session_state["riskx_page"] == nav_item
        st.button(
            nav_item,
            key=f"riskx_nav_{nav_item.lower().replace(' ', '_')}",
            type="primary" if is_active else "secondary",
            width="stretch",
            on_click=set_riskx_page,
            args=(nav_item,),
        )
    st.divider()
    st.markdown("#### PROJECT")
    st.caption("MSME-RiskX · Finance-Aware Credit Risk Analytics")
    st.caption("Research decision-support prototype for batch bankruptcy-probability assessment.")


page = st.session_state["riskx_page"]

# Keep non-overview page headers clean: no eyebrow line or duplicate active-model card.
if page != "Overview":
    st.markdown(f'<div class="riskx-page-title">{page}</div>', unsafe_allow_html=True)
    st.caption("Finance-aware company analysis and model-estimated bankruptcy probabilities.")
    st.divider()


# 6. LOAD MODEL

# =========================================================

if not MODEL_PATH.exists():

    st.error(f"Model file not found: {MODEL_PATH}")

    st.info("Verify that `m3_calibrated_isotonic.pkl` exists inside the project's `models` folder.")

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

    st.error(

        "The loaded model does not expose feature names. Verify the feature schema used during training. "

        "If the artifact is a pipeline or calibrated wrapper, expose/verify the original feature schema."

    )

    st.stop()

expected_features = list(expected_features)



# =========================================================

results = st.session_state.get("riskx_results")


# 8. OVERVIEW

# =========================================================

if page == "Overview":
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

        # Keep the illustrative thresholds visible on the Overview page.
        st.caption("Illustrative project thresholds: Low ≤ 5%, Medium > 5%–20%, High > 20%. These are not universal lending standards.")


# =========================================================

# 9. RISK ASSESSMENT (UPLOAD, VALIDATE, PREDICT, EXPORT)

# =========================================================

elif page == "Risk Assessment":

    st.markdown("### Company data")

    st.caption("Upload a prepared CSV containing all required model input features.")

    upload_col, guide_col = st.columns([1.7, 1])

    with upload_col:

        uploaded_file = st.file_uploader(

            "Upload financial feature CSV",

            type=["csv"],

            key="riskx_upload",

            help="The file must contain the trained model's required features.",

        )

    with guide_col:

        st.markdown(

            '<div class="riskx-panel riskx-input-requirements"><strong>INPUT REQUIREMENTS</strong><br><br>'

            '<span class="riskx-muted">• CSV file format<br>• All required model features<br>'

            '• Numeric, finite values<br>• Same preprocessing as training</span></div>',

            unsafe_allow_html=True,

        )



    if uploaded_file is None:

        st.info("Upload a prepared feature CSV to begin the risk assessment.")

        st.markdown("### Assessment workflow")

        w1, w2, w3 = st.columns(3)

        with w1:

            st.markdown('<div class="riskx-panel"><span class="riskx-eyebrow">01 · INPUT</span><h4>Upload data</h4><span class="riskx-muted">Provide company feature data.</span></div>', unsafe_allow_html=True)

        with w2:

            st.markdown('<div class="riskx-panel"><span class="riskx-eyebrow">02 · ANALYSIS</span><h4>Validate and predict</h4><span class="riskx-muted">Check the schema and calculate probabilities.</span></div>', unsafe_allow_html=True)

        with w3:

            st.markdown('<div class="riskx-panel"><span class="riskx-eyebrow">03 · RESULTS</span><h4>Explore results</h4><span class="riskx-muted">Review indicators and export records.</span></div>', unsafe_allow_html=True)

    else:

        try:

            data = pd.read_csv(uploaded_file)

        except Exception as error:

            st.error(f"Unable to read CSV: {error}")

            st.stop()



        if data.empty:

            st.error("The uploaded CSV contains no records.")

            st.stop()



        missing_features = [feature for feature in expected_features if feature not in data.columns]

        if missing_features:

            st.error(f"Missing {len(missing_features)} required model features.")

            with st.expander("View missing features"):

                st.write(missing_features)

            st.stop()



        X = data[expected_features].copy()

        for column in X.columns:

            X[column] = pd.to_numeric(X[column], errors="coerce")



        if X.isnull().any().any():

            invalid_columns = X.columns[X.isnull().any()].tolist()

            st.error("Missing or non-numeric values were detected. Clean the input using the same preprocessing as training.")

            st.write("Affected features:", invalid_columns)

            st.stop()

        if not np.isfinite(X.to_numpy(dtype=float)).all():

            st.error("The uploaded data contains infinite values.")

            st.stop()



        st.markdown('<div class="riskx-upload-spacer"></div>', unsafe_allow_html=True)

        st.success(f"Data validated: {len(X):,} records and {len(expected_features)} required features.")

        with st.expander("Preview uploaded data"):

            st.dataframe(data.head(10), width="stretch", hide_index=True)



        # Include a file-content signature so different files with the same name/size are not confused.

        upload_signature = (uploaded_file.name, uploaded_file.size, tuple(data.columns), len(data), hash(uploaded_file.getvalue()))

        if st.session_state.get("riskx_upload_signature") != upload_signature:

            st.session_state.pop("riskx_results", None)

            st.session_state.pop("riskx_input_data", None)

            st.session_state["riskx_upload_signature"] = upload_signature



        if st.button("Run Credit Risk Analysis →", type="primary", width="stretch"):

            try:

                probabilities = model.predict_proba(X)[:, 1]

                if not np.isfinite(probabilities).all():

                    raise ValueError("The model returned non-finite probabilities.")

                probabilities = np.clip(probabilities, 0.0, 1.0)

                st.session_state["riskx_results"] = make_results_frame(data, probabilities)

                st.session_state["riskx_input_data"] = X.copy()

                st.success("Analysis completed successfully.")

            except Exception as error:

                st.error(f"Prediction failed: {error}")



        results = st.session_state.get("riskx_results")

        if results is not None:

            probabilities = results["Predicted Bankruptcy Probability"]

            categories = results["Illustrative Risk Category"]

            low_count = int((categories == "Low").sum())

            medium_count = int((categories == "Medium").sum())

            high_count = int((categories == "High").sum())



            st.divider()

            st.markdown("### Risk Classification")

            render_risk_cards(low_count, medium_count, high_count)



            st.markdown("### Risk Overview")

            m1, m2, m3, m4 = st.columns(4)

            m1.metric("Companies Analyzed", f"{len(results):,}")

            m2.metric("Average Probability", f"{probabilities.mean():.2%}")

            m3.metric("Highest Probability", f"{probabilities.max():.2%}")

            m4.metric("High-Risk Records", f"{high_count:,}")



            left, right = st.columns(2)

            with left:

                st.markdown("#### Risk Category Distribution")

                counts = categories.value_counts().reindex(RISK_LABELS, fill_value=0)

                fig = px.bar(

                    x=counts.index, y=counts.values, color=counts.index,

                    color_discrete_map=RISK_COLORS,

                    labels={"x": "Risk Category", "y": "Companies"},

                )

                fig.update_layout(showlegend=False)

                st.plotly_chart(style_chart(fig), width="stretch", key="assessment_categories")

            with right:

                st.markdown("#### Probability Distribution")

                fig = px.histogram(results, x="Predicted Bankruptcy Probability (%)", nbins=25)

                fig.update_traces(marker_color="#3B82F6", marker_line_color="#93C5FD", marker_line_width=0.5)

                st.plotly_chart(style_chart(fig), width="stretch", key="assessment_histogram")



            st.divider()

            st.markdown("### Company-Level Predictions")

            display_results = results.copy()

            display_results["Predicted Bankruptcy Probability (%)"] = display_results["Predicted Bankruptcy Probability (%)"].round(2)

            st.dataframe(display_results, width="stretch", height=380, hide_index=True)

            st.download_button(

                "Download Prediction Results (CSV)",

                data=results.to_csv(index=False).encode("utf-8"),

                file_name="msme_riskx_predictions.csv",

                mime="text/csv",

                width="stretch",

            )

            st.caption("Risk bands are illustrative project thresholds, not universal lending standards.")



# =========================================================

# 10. COMPANY ANALYSIS

# =========================================================

elif page == "Company Analysis":

    if results is None:

        st.info("Run a risk assessment first. Company-level analysis will appear here after predictions are generated.")

    else:

        st.markdown("Select a prediction row to inspect its probability and feature values.")

        # Identify companies automatically. Prefer Company_Name; use a sensible
        # fallback column only when Company_Name is not present.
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
            # If the upload has no recognizable company field, use stable row labels.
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



# =========================================================

# 11. RISK ANALYTICS

# =========================================================

elif page == "Risk Analytics":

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



# =========================================================

# 12. PREDICTION RECORDS

# =========================================================

elif page == "Prediction Records":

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

# =========================================================

# 13. MODEL INSIGHTS

# =========================================================

elif page == "Model Insights":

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



# =========================================================

# 14. ABOUT THE MODEL

# =========================================================

elif page == "About the Model":

    st.markdown("### Model Intelligence Lab")
    st.caption("Explore the four-model research pipeline, compare recorded evaluation metrics, and inspect company-level predictions where model artifacts are available.")

    st.markdown("#### Model Arena")
    arena = st.columns(4, gap="medium")
    model_cards = [
        ("M1", "Logistic Regression", "Baseline", "Linear benchmark", False),
        ("M2", "Standard XGBoost", "Benchmark", "Tree-based benchmark", False),
        ("M3", "Finance-Enhanced XGBoost", "Current model", "Financial features + isotonic calibration", True),
        ("M4", "Finance-Constrained XGBoost", "Research variant", "Finance-aware constraints", False),
    ]
    for col, (code, name, tag, desc, active) in zip(arena, model_cards):
        border_color = "#3B82F6" if active else "#293752"
        tag_color = "#60A5FA" if active else "#94A3B8"
        card_html = f"""<div style="background:linear-gradient(145deg,#10213B,#0B1629);border:1px solid {border_color};border-radius:14px;padding:16px 14px;min-height:168px;">
        <div style="font-size:12px;font-weight:800;letter-spacing:.12em;color:{tag_color};">{code} · {tag.upper()}</div>
        <div style="font-size:17px;font-weight:750;color:#F1F5FF;margin:12px 0 8px;line-height:1.25;">{name}</div>
        <div style="font-size:12px;color:#A8B5CC;line-height:1.45;">{desc}</div></div>"""
        col.markdown(card_html, unsafe_allow_html=True)


    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
    st.markdown("#### M3 · Model quality panel")
    st.caption("Evaluation results for the connected Finance-Enhanced XGBoost model. These are model-level test metrics, not an individual company’s prediction.")

    # Compact, grouped metric cards: detection performance and probability quality.
    st.markdown("""
    <style>
      .mx-metric-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:10px 0 18px;}
      .mx-metric-card{background:linear-gradient(145deg,#10213b,#0b1629);border:1px solid #293f5f;border-radius:14px;padding:16px 17px;min-height:112px;}
      .mx-metric-label{font-size:12px;letter-spacing:.09em;text-transform:uppercase;color:#9fb2cf;font-weight:750;}
      .mx-metric-value{font-size:29px;font-weight:850;letter-spacing:-.03em;color:#f3f7ff;margin:8px 0 5px;}
      .mx-metric-note{font-size:12px;line-height:1.45;color:#a8b5cc;}
      .mx-metric-card.detect{border-top:3px solid #60a5fa;}
      .mx-metric-card.prob{border-top:3px solid #34d399;}
      @media(max-width:800px){.mx-metric-grid{grid-template-columns:repeat(2,minmax(0,1fr));}}
    </style>
    <div class="mx-metric-grid">
      <div class="mx-metric-card detect"><div class="mx-metric-label">Recall</div><div class="mx-metric-value">0.7576</div><div class="mx-metric-note">Finds a large share of actual bankruptcy cases.</div></div>
      <div class="mx-metric-card detect"><div class="mx-metric-label">Precision</div><div class="mx-metric-value">0.1736</div><div class="mx-metric-note">Share of flagged cases that are actually positive.</div></div>
      <div class="mx-metric-card detect"><div class="mx-metric-label">F1-score</div><div class="mx-metric-value">0.2825</div><div class="mx-metric-note">Balances precision and recall.</div></div>
      <div class="mx-metric-card prob"><div class="mx-metric-label">Brier score</div><div class="mx-metric-value">0.0924</div><div class="mx-metric-note">Lower is better for probability accuracy.</div></div>
      <div class="mx-metric-card prob"><div class="mx-metric-label">Log loss</div><div class="mx-metric-value">0.4518</div><div class="mx-metric-note">Lower is better; penalizes confident wrong predictions.</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    st.markdown("#### Current model details")
    detail_left, detail_right = st.columns(2, gap="large")
    with detail_left:
        st.markdown(
            """<div class="riskx-panel"><strong>M3 — Finance-Enhanced XGBoost</strong><br><br>
            <span class="riskx-muted">Artifact: <code>m3_calibrated_isotonic.pkl</code><br>
            Output: model-estimated bankruptcy probability<br>
            Calibration: isotonic</span></div>""",
            unsafe_allow_html=True,
        )
    with detail_right:
        st.markdown("**Risk category display**")
        st.write("- **Low Risk:** Probability ≤ 5%")
        st.write("- **Medium Risk:** Probability > 5% and ≤ 20%")
        st.write("- **High Risk:** Probability > 20%")

    with st.expander("View expected model feature names"):
        st.write(expected_features)
