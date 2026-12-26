
"""Risk Assessment page for MSME-RiskX."""

import json
import urllib.request
import urllib.error

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.helpers import (
    RISK_LABELS,
    RISK_COLORS,
    make_results_frame,
    style_chart,
    render_risk_cards,
)


# --------------------------------------------------
# API prediction
# --------------------------------------------------

def predict_using_api(X):
    """Send authenticated prediction data to the deployed FastAPI backend."""

    api_base_url = st.session_state.get(
        "riskx_api_base_url",
        "https://msme-riskx-api.onrender.com",
    )

    token = st.session_state.get("riskx_token")

    if not token:
        raise RuntimeError(
            "Authentication token missing. Please log in again."
        )

    api_url = f"{api_base_url.rstrip('/')}/predict"

    records = X.astype(float).to_dict(orient="records")
    payload = json.dumps({"records": records}).encode("utf-8")

    request = urllib.request.Request(
        api_url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))

        if not result.get("success"):
            raise ValueError("The API prediction was unsuccessful.")

        probabilities = [
            item["bankruptcy_probability"]
            for item in result["predictions"]
        ]

        if len(probabilities) != len(X):
            raise ValueError(
                "API returned an unexpected number of predictions."
            )

        return np.array(probabilities, dtype=float)

    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8")

        if error.code == 401:
            raise RuntimeError(
                "Your session has expired. Please log out and log in again."
            ) from error

        raise RuntimeError(
            f"API error ({error.code}): {detail}"
        ) from error

    except urllib.error.URLError as error:
        raise RuntimeError(
            "Cannot connect to the deployed FastAPI backend. "
            "Please check whether the Render service is live."
        ) from error


# --------------------------------------------------
# Risk Assessment page
# --------------------------------------------------

def render_page(model, expected_features, results):

    st.markdown("### Company data")

    st.caption(
        "Upload a prepared CSV containing all required model input features."
    )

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
            '<div class="riskx-panel riskx-input-requirements">'
            '<strong>INPUT REQUIREMENTS</strong><br><br>'
            '<span class="riskx-muted">• CSV file format<br>'
            '• All required model features<br>'
            '• Numeric, finite values<br>'
            '• Same preprocessing as training</span></div>',
            unsafe_allow_html=True,
        )

    if uploaded_file is None:

        st.info(
            "Upload a prepared feature CSV to begin the risk assessment."
        )

        st.markdown("### Assessment workflow")

        w1, w2, w3 = st.columns(3)

        with w1:
            st.markdown(
                '<div class="riskx-panel">'
                '<span class="riskx-eyebrow">01 · INPUT</span>'
                '<h4>Upload data</h4>'
                '<span class="riskx-muted">Provide company feature data.</span>'
                '</div>',
                unsafe_allow_html=True,
            )

        with w2:
            st.markdown(
                '<div class="riskx-panel">'
                '<span class="riskx-eyebrow">02 · ANALYSIS</span>'
                '<h4>Validate and predict</h4>'
                '<span class="riskx-muted">Check the schema and calculate probabilities.</span>'
                '</div>',
                unsafe_allow_html=True,
            )

        with w3:
            st.markdown(
                '<div class="riskx-panel">'
                '<span class="riskx-eyebrow">03 · RESULTS</span>'
                '<h4>Explore results</h4>'
                '<span class="riskx-muted">Review indicators and export records.</span>'
                '</div>',
                unsafe_allow_html=True,
            )

        return

    # --------------------------------------------------
    # Read and validate uploaded data
    # --------------------------------------------------

    try:
        data = pd.read_csv(uploaded_file)

    except Exception as error:
        st.error(f"Unable to read CSV: {error}")
        return

    if data.empty:
        st.error("The uploaded CSV contains no records.")
        return

    missing_features = [
        feature
        for feature in expected_features
        if feature not in data.columns
    ]

    if missing_features:
        st.error(
            f"Missing {len(missing_features)} required model features."
        )

        with st.expander("View missing features"):
            st.write(missing_features)

        return

    X = data[expected_features].copy()

    for column in X.columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    if X.isnull().any().any():
        invalid_columns = X.columns[
            X.isnull().any()
        ].tolist()

        st.error(
            "Missing or non-numeric values were detected. "
            "Clean the input using the same preprocessing as training."
        )

        st.write("Affected features:", invalid_columns)
        return

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        st.error("The uploaded data contains infinite values.")
        return

    st.markdown(
        '<div class="riskx-upload-spacer"></div>',
        unsafe_allow_html=True,
    )

    st.success(
        f"Data validated: {len(X):,} records and "
        f"{len(expected_features)} required features."
    )

    with st.expander("Preview uploaded data"):
        st.dataframe(
            data.head(10),
            width="stretch",
            hide_index=True,
        )

    # --------------------------------------------------
    # Detect changed uploads
    # --------------------------------------------------

    upload_signature = (
        uploaded_file.name,
        uploaded_file.size,
        tuple(data.columns),
        len(data),
        hash(uploaded_file.getvalue()),
    )

    if (
        st.session_state.get("riskx_upload_signature")
        != upload_signature
    ):
        st.session_state.pop("riskx_results", None)
        st.session_state.pop("riskx_input_data", None)
        st.session_state["riskx_upload_signature"] = upload_signature

    # --------------------------------------------------
    # Run prediction
    # --------------------------------------------------

    if st.button(
        "Run Credit Risk Analysis →",
        type="primary",
        width="stretch",
    ):

        try:
            with st.spinner("Running credit risk analysis..."):
                probabilities = predict_using_api(X)

            if not np.isfinite(probabilities).all():
                raise ValueError(
                    "The API returned non-finite probabilities."
                )

            probabilities = np.clip(
                probabilities,
                0.0,
                1.0,
            )

            st.session_state["riskx_results"] = make_results_frame(
                data,
                probabilities,
            )

            st.session_state["riskx_input_data"] = X.copy()

            st.success("Credit risk analysis completed successfully.")

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    results = st.session_state.get("riskx_results")

    if results is None:
        return

    probabilities = results["Predicted Bankruptcy Probability"]
    categories = results["Illustrative Risk Category"]

    low_count = int((categories == "Low").sum())
    medium_count = int((categories == "Medium").sum())
    high_count = int((categories == "High").sum())

    st.divider()

    st.markdown("### Risk Classification")

    render_risk_cards(
        low_count,
        medium_count,
        high_count,
    )

    st.markdown("### Risk Overview")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Companies Analyzed", f"{len(results):,}")
    m2.metric("Average Probability", f"{probabilities.mean():.2%}")
    m3.metric("Highest Probability", f"{probabilities.max():.2%}")
    m4.metric("High-Risk Records", f"{high_count:,}")

    left, right = st.columns(2)

    with left:

        st.markdown("#### Risk Category Distribution")

        counts = categories.value_counts().reindex(
            RISK_LABELS,
            fill_value=0,
        )

        fig = px.bar(
            x=counts.index,
            y=counts.values,
            color=counts.index,
            color_discrete_map=RISK_COLORS,
            labels={
                "x": "Risk Category",
                "y": "Companies",
            },
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig),
            width="stretch",
            key="assessment_categories",
        )

    with right:

        st.markdown("#### Probability Distribution")

        fig = px.histogram(
            results,
            x="Predicted Bankruptcy Probability (%)",
            nbins=25,
        )

        fig.update_traces(
            marker_color="#3B82F6",
            marker_line_color="#93C5FD",
            marker_line_width=0.5,
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch",
            key="assessment_histogram",
        )

    st.divider()

    st.markdown("### Company-Level Predictions")

    display_results = results.copy()

    display_results[
        "Predicted Bankruptcy Probability (%)"
    ] = display_results[
        "Predicted Bankruptcy Probability (%)"
    ].round(2)

    st.dataframe(
        display_results,
        width="stretch",
        height=380,
        hide_index=True,
    )

    st.download_button(
        "Download Prediction Results (CSV)",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="msme_riskx_predictions.csv",
        mime="text/csv",
        width="stretch",
    )

    st.caption(
        "Risk bands are illustrative project thresholds, "
        "not universal lending standards."
    )
