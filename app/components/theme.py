"""Global styling for the MSME-RiskX Streamlit workspace."""
import streamlit as st

def apply_theme():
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
