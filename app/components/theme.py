
"""Global styling for the MSME-RiskX Streamlit workspace."""

import streamlit as st


def apply_theme():
    """Apply the global Dark AI Workspace theme."""

    st.markdown(
        """
        <style>
        /* Global application */
        .stApp {
            background-color: #0b1120;
            color: #e2e8f0;
        }

        [data-testid="stHeader"] {
            background: rgba(11, 17, 32, 0.95);
        }

        [data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #253047;
        }

        [data-testid="stSidebar"] > div:first-child {
            background-color: #111827;
        }

        /* Brand */
        .riskx-brand {
            font-size: 21px;
            font-weight: 750;
            color: #60a5fa;
            padding: 12px 0 8px 0;
            letter-spacing: -0.5px;
        }

        /* Page heading */
        .riskx-page-title {
            font-size: 30px;
            font-weight: 750;
            color: #f8fafc;
            letter-spacing: -0.8px;
            margin-bottom: 5px;
        }

        /* Sidebar navigation buttons */
        [data-testid="stSidebar"] .stButton button {
            border-radius: 8px;
            min-height: 42px;
            text-align: left;
            font-weight: 550;
            transition: all 0.2s ease;
        }

        [data-testid="stSidebar"] .stButton button[kind="primary"] {
            background-color: #2563eb;
            border: 1px solid #3b82f6;
            color: white;
        }

        [data-testid="stSidebar"] .stButton button[kind="secondary"] {
            background-color: transparent;
            border: 1px solid transparent;
            color: #cbd5e1;
        }

        [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {
            background-color: #1e293b;
            border-color: #334155;
            color: white;
        }

        /* Metrics */
        [data-testid="stMetric"] {
            background-color: #151f32;
            border: 1px solid #26364f;
            padding: 18px;
            border-radius: 12px;
        }

        [data-testid="stMetricLabel"] {
            color: #94a3b8;
        }

        [data-testid="stMetricValue"] {
            color: #f8fafc;
        }

        /* Cards and containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #26364f;
            border-radius: 12px;
        }

        /* Inputs */
        .stTextInput input,
        .stNumberInput input,
        .stSelectbox div[data-baseweb="select"],
        .stTextArea textarea {
            background-color: #151f32;
            color: #e2e8f0;
            border-color: #334155;
            border-radius: 8px;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab"] {
            color: #94a3b8;
        }

        .stTabs [aria-selected="true"] {
            color: #60a5fa !important;
        }

        /* Dataframes */
        [data-testid="stDataFrame"] {
            border: 1px solid #26364f;
            border-radius: 10px;
            overflow: hidden;
        }

        /* Dividers */
        hr {
            border-color: #26364f;
        }

        /* Captions */
        .stCaption {
            color: #94a3b8;
        }

        /* Alerts */
        [data-testid="stAlert"] {
            border-radius: 10px;
        }
  
/* Primary buttons */
.stButton button[kind="primary"] {
    background: linear-gradient(135deg, #2563eb, #3b82f6) !important;
    border: 1px solid #60a5fa !important;
    color: #ffffff !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}

.stButton button[kind="primary"]:hover {
    background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
    border-color: #93c5fd !important;
    box-shadow: 0 4px 15px rgba(37, 99, 235, 0.25);
}

/* Secondary buttons */
.stButton button[kind="secondary"] {
    border-radius: 9px !important;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* ===== PREMIUM OVERVIEW DESIGN ===== */

.riskx-overview-hero {
    background: linear-gradient(115deg, #142642 0%, #101b30 55%, #122d49 100%);
    border: 1px solid #29476a;
    border-radius: 16px;
    padding: 30px 32px;
    margin: 12px 0 28px 0;
}

.riskx-eyebrow {
    color: #60a5fa;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 2px;
    margin-bottom: 13px;
}

.riskx-overview-title {
    color: #f8fafc;
    font-size: 34px;
    font-weight: 750;
    letter-spacing: -1.2px;
    margin: 0;
}

.riskx-overview-subtitle {
    color: #a9bad0;
    font-size: 14px;
    margin-top: 10px;
    line-height: 1.7;
}

.riskx-kpi {
    background: #131f32;
    border: 1px solid #263b55;
    border-radius: 13px;
    padding: 19px;
    min-height: 132px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.riskx-kpi:hover {
    border-color: #4b83c4;
    transform: translateY(-2px);
}

.riskx-kpi-label {
    color: #9aacc3;
    font-size: 12px;
    font-weight: 600;
}

.riskx-kpi-value {
    color: #f8fafc;
    font-size: 29px;
    font-weight: 750;
    margin-top: 13px;
    letter-spacing: -0.7px;
}

.riskx-kpi-foot {
    color: #7188a5;
    font-size: 11px;
    margin-top: 7px;
}

.riskx-section-title {
    color: #e8eff9;
    font-size: 19px;
    font-weight: 700;
    margin: 25px 0 15px 0;
}

.riskx-risk-card {
    background: #131f32;
    border: 1px solid #263b55;
    border-radius: 12px;
    padding: 17px;
}

.riskx-risk-label {
    font-size: 12px;
    color: #a5b5c9;
    font-weight: 600;
}

.riskx-risk-value {
    font-size: 25px;
    color: #f8fafc;
    font-weight: 750;
    margin: 8px 0;
}

.riskx-risk-track {
    background: #26364b;
    height: 5px;
    border-radius: 10px;
    overflow: hidden;
    margin-top: 12px;
}

.riskx-risk-fill {
    height: 5px;
    border-radius: 10px;
}

.riskx-muted {
    color: #91a3ba;
    font-size: 12px;
    line-height: 1.7;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}


        </style>
        """,
        unsafe_allow_html=True,
    )
