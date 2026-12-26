
"""MSME-RiskX — Explainable AI and Model Insights Workspace."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BLUE = "#3B82F6"
RED = "#EF4444"
GREEN = "#22C55E"
AMBER = "#F59E0B"

PROBABILITY_COLUMNS = {
    "Predicted Bankruptcy Probability",
    "Predicted Bankruptcy Probability (%)",
    "Illustrative Risk Category",
}

EXCLUDED_FEATURES = PROBABILITY_COLUMNS | {
    "Company",
    "Company Name",
    "company_name",
    "Name",
}


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def get_feature_names(expected_features):
    """Normalize the expected feature list."""

    if expected_features is None:
        return []

    if hasattr(expected_features, "columns"):
        return list(expected_features.columns)

    try:
        return list(expected_features)
    except TypeError:
        return []


def get_model_name(model):
    if model is None:
        return "Model unavailable"

    return (
        f"{model.__class__.__module__}."
        f"{model.__class__.__name__}"
    )


def prepare_feature_data(results, expected_features):
    """Extract the actual model input features from available results."""

    if results is None or not isinstance(results, pd.DataFrame):
        return None, []

    feature_names = get_feature_names(expected_features)

    if not feature_names:
        return None, []

    missing = [
        feature for feature in feature_names
        if feature not in results.columns
    ]

    if missing:
        return None, missing

    X = results[feature_names].copy()

    # SHAP requires numerical feature inputs.
    for column in X.columns:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)

    # Preserve only records with complete model inputs.
    X = X.dropna()

    if X.empty:
        return None, []

    return X, []


def prediction_function(model, feature_names):
    """Create a prediction function for SHAP."""

    if model is None or not hasattr(model, "predict_proba"):
        raise ValueError(
            "The supplied model does not expose predict_proba()."
        )

    def predict(data):
        if isinstance(data, pd.DataFrame):
            frame = data.copy()
        else:
            frame = pd.DataFrame(
                data,
                columns=feature_names,
            )

        frame = frame[feature_names]

        predictions = np.asarray(model.predict_proba(frame))

        if predictions.ndim != 2 or predictions.shape[1] < 2:
            raise ValueError(
                "Expected binary-class predict_proba output."
            )

        # Explain the probability of the positive class.
        return predictions[:, 1]

    return predict


def extract_shap_values(explanation):
    """Normalize SHAP output across common versions."""

    values = np.asarray(explanation.values)

    # Some SHAP versions return:
    # samples × features × classes
    if values.ndim == 3:
        values = values[:, :, 1]

    # One sample may be returned as a 1D array.
    if values.ndim == 1:
        values = values.reshape(1, -1)

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output dimensions: {values.shape}"
        )

    return values


def section_heading(number, title, description):
    st.markdown(
        f"""
        <div style="
            margin-top:30px;
            margin-bottom:15px;
            padding-bottom:12px;
            border-bottom:1px solid #26364D;">
            <div style="
                color:#60A5FA;
                font-size:10px;
                font-weight:800;
                letter-spacing:2px;">
                {number} / MODEL INTELLIGENCE
            </div>
            <div style="
                color:#F8FAFC;
                font-size:25px;
                font-weight:750;
                margin-top:7px;">
                {title}
            </div>
            <div style="
                color:#94A3B8;
                font-size:13px;
                margin-top:5px;">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------------

def render_page(model, expected_features, results):

    # -----------------------------------------------------
    # HEADER
    # -----------------------------------------------------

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
                MSME-RISKX / EXPLAINABLE AI LAB
            </div>
            <div style="
                color:#F8FAFC;
                font-size:30px;
                font-weight:800;
                margin-top:8px;">
                Model Intelligence Center
            </div>
            <div style="
                color:#A8BAD2;
                font-size:14px;
                margin-top:8px;">
                Investigate model behavior, feature contributions,
                probability estimates and research limitations.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------
    # 01 — MODEL PROFILE
    # -----------------------------------------------------

    section_heading(
        "01",
        "Model profile",
        "Inspect the model artifact currently supplied by the application.",
    )

    model_col1, model_col2, model_col3 = st.columns(3)

    with model_col1:
        st.metric(
            "Active model",
            "M3",
            "Finance-Enhanced XGBoost",
        )

    with model_col2:
        st.metric(
            "Expected features",
            f"{len(get_feature_names(expected_features)):,}",
            "Model input feature count",
        )

    with model_col3:
        st.metric(
            "Artifact type",
            "Isotonic calibrated",
            "As documented by the project",
        )

    with st.expander("Inspect loaded model information"):
        st.write("**Python model class**")
        st.code(get_model_name(model))

        st.write("**Prediction interface**")
        st.write(
            "Available"
            if hasattr(model, "predict_proba")
            else "predict_proba() unavailable"
        )

        st.write("**Expected feature names**")
        st.write(get_feature_names(expected_features))

    # -----------------------------------------------------
    # 02 — MODEL OUTPUT EXPLANATION
    # -----------------------------------------------------

    section_heading(
        "02",
        "Understanding model output",
        "Understand what the model probability represents.",
    )

    st.markdown(
        """
        <div style="
            background:#14243A;
            border:1px solid #29476B;
            border-radius:13px;
            padding:20px;">
            <div style="color:#60A5FA;font-weight:750;font-size:16px;">
                M3 — Finance-Enhanced XGBoost
            </div>
            <p style="color:#CBD5E1;margin-top:12px;">
                The model estimates a bankruptcy probability from
                the supplied company features.
            </p>
            <div style="border-top:1px solid #334155;margin:15px 0;"></div>
            <div style="color:#60A5FA;font-weight:700;">
                Calibration
            </div>
            <p style="color:#CBD5E1;margin-top:8px;">
                The project uses an isotonic-calibrated artifact.
                Calibration can improve probability agreement on
                suitable validation data, but does not guarantee
                performance on a different population.
            </p>
            <div style="border-top:1px solid #334155;margin:15px 0;"></div>
            <div style="color:#FBBF24;font-weight:700;">
                Important distinction
            </div>
            <p style="color:#CBD5E1;margin-top:8px;">
                A model-estimated probability is not a confirmed
                bankruptcy outcome or a lending decision.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------
    # 03 — MODEL PERFORMANCE
    # -----------------------------------------------------

    section_heading(
        "03",
        "Research performance",
        "Previously reported M3 evaluation metrics. These are not recalculated here.",
    )

    performance = pd.DataFrame(
        {
            "Evaluation metric": [
                "ROC-AUC",
                "PR-AUC",
                "Precision",
                "Recall",
                "F1 Score",
                "Brier Score",
                "Log Loss",
            ],
            "Reported value": [
                "0.8832",
                "0.3073",
                "0.1736",
                "0.7576",
                "0.2825",
                "0.0924",
                "0.4518",
            ],
            "Interpretation": [
                "Discrimination across classification thresholds",
                "Precision-recall performance",
                "Fraction of positive predictions that were correct",
                "Fraction of actual positive cases detected",
                "Harmonic mean of precision and recall",
                "Probability prediction error",
                "Probabilistic prediction loss",
            ],
        }
    )

    st.dataframe(
        performance,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "These are previously reported project metrics, not live "
        "measurements. Confirm the evaluation dataset and saved "
        "experiment before presenting them as final results."
    )

    # -----------------------------------------------------
    # 04 — SHAP DATA AVAILABILITY
    # -----------------------------------------------------

    section_heading(
        "04",
        "SHAP explainability workspace",
        "Calculate feature contributions using the supplied model and available feature records.",
    )

    X, missing_features = prepare_feature_data(
        results,
        expected_features,
    )

    if X is None:
        st.warning(
            "SHAP cannot run yet because the results DataFrame does "
            "not contain all expected model input features, or there "
            "are no complete numerical feature records."
        )

        if missing_features:
            st.write("**Missing feature columns:**")
            st.write(missing_features)

        st.info(
            "The next integration step is to provide the exact "
            "preprocessed feature matrix used for prediction. "
            "Do not substitute probability columns or unrelated "
            "company fields."
        )

    elif model is None or not hasattr(model, "predict_proba"):
        st.warning(
            "The loaded model does not expose predict_proba(). "
            "SHAP prediction explanations cannot be generated "
            "with the current model interface."
        )

    else:
        st.success(
            f"Feature data available: {len(X)} complete records "
            f"and {len(X.columns)} expected features."
        )

        st.caption(
            "SHAP explanations are conditional on the supplied "
            "feature matrix and model interface. Ensure the matrix "
            "uses the same preprocessing and feature order as "
            "the model's training and inference pipeline."
        )

        # Small sample keeps the first explanation run manageable.
        sample_size = min(5, len(X))

        st.write(
            f"Explanation sample: up to {sample_size} records."
        )

        run_shap = st.button(
            "Generate SHAP explanations",
            type="primary",
            use_container_width=True,
            key="generate_shap_insights",
        )

        if run_shap:
            try:
                import shap

                feature_names = list(X.columns)

                background = X.sample(
                    n=min(20, len(X)),
                    random_state=42,
                )

                explanation_data = X.sample(
                    n=sample_size,
                    random_state=21,
                )

                predict_fn = prediction_function(
                    model,
                    feature_names,
                )

                with st.spinner(
                    "Calculating SHAP contributions. "
                    "This may take a little time..."
                ):
                    explainer = shap.Explainer(
                        predict_fn,
                        background,
                        algorithm="permutation",
                    )

                    explanation = explainer(
                        explanation_data,
                        max_evals=2 * len(feature_names) + 1,
                    )

                shap_values = extract_shap_values(
                    explanation
                )

                if shap_values.shape[1] != len(feature_names):
                    raise ValueError(
                        "SHAP feature dimensions do not match "
                        "the expected model features."
                    )

                st.session_state["riskx_shap_values"] = shap_values
                st.session_state["riskx_shap_features"] = feature_names
                st.session_state["riskx_shap_data"] = explanation_data

                st.success(
                    "SHAP explanations generated successfully."
                )

            except ImportError:
                st.error(
                    "SHAP is not installed in your active environment. "
                    "Install it using: pip install shap"
                )

            except Exception as error:
                st.error(
                    "SHAP could not generate an explanation with "
                    "the current model and feature matrix."
                )
                st.code(str(error))

                st.info(
                    "This can happen when the saved model wrapper, "
                    "preprocessing, or feature schema is incompatible "
                    "with the supplied explanation data."
                )

    # -----------------------------------------------------
    # 05 — GLOBAL FEATURE IMPORTANCE
    # -----------------------------------------------------

    if "riskx_shap_values" in st.session_state:

        shap_values = st.session_state["riskx_shap_values"]
        feature_names = st.session_state["riskx_shap_features"]
        explanation_data = st.session_state["riskx_shap_data"]

        section_heading(
            "05",
            "Global feature contribution",
            "Rank features by mean absolute SHAP contribution.",
        )

        importance = pd.DataFrame(
            {
                "Feature": feature_names,
                "Mean absolute SHAP": np.abs(
                    shap_values
                ).mean(axis=0),
            }
        ).sort_values(
            "Mean absolute SHAP",
            ascending=True,
        )

        top_features = importance.tail(15)

        fig = px.bar(
            top_features,
            x="Mean absolute SHAP",
            y="Feature",
            orientation="h",
            color="Mean absolute SHAP",
            color_continuous_scale="Blues",
        )

        fig.update_layout(
            coloraxis_showscale=False,
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="model_insights_global_shap",
        )

        st.caption(
            "Mean absolute SHAP measures the average magnitude "
            "of feature contributions for the explained sample. "
            "It does not show direction or causation."
        )

        # -------------------------------------------------
        # 06 — INDIVIDUAL COMPANY EXPLANATION
        # -------------------------------------------------

        section_heading(
            "06",
            "Individual prediction investigation",
            "Inspect which features pushed a selected prediction higher or lower.",
        )

        selected_record = st.selectbox(
            "Select explained record",
            options=list(range(len(explanation_data))),
            format_func=lambda value: f"Explanation record {value + 1}",
            key="shap_record_selection",
        )

        local_values = shap_values[selected_record]

        local_frame = pd.DataFrame(
            {
                "Feature": feature_names,
                "SHAP contribution": local_values,
                "Feature value": explanation_data.iloc[
                    selected_record
                ].values,
            }
        )

        local_frame["Absolute contribution"] = (
            local_frame["SHAP contribution"].abs()
        )

        local_frame = local_frame.nlargest(
            15,
            "Absolute contribution",
        ).sort_values(
            "SHAP contribution",
            ascending=True,
        )

        fig = px.bar(
            local_frame,
            x="SHAP contribution",
            y="Feature",
            orientation="h",
            color="SHAP contribution",
            color_continuous_scale="RdBu_r",
            hover_data=["Feature value"],
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="#94A3B8",
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="model_insights_local_shap",
        )

        st.caption(
            "Positive SHAP contributions push the explained "
            "positive-class probability higher; negative values "
            "push it lower, relative to the explainer's baseline."
        )

 
        st.dataframe(
            local_frame.sort_values(
                "Absolute contribution",
                ascending=False,
            )[
                [
                    "Feature",
                    "Feature value",
                    "SHAP contribution",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    # -----------------------------------------------------
    # 07 — RISK BANDS
    # -----------------------------------------------------

    section_heading(
        "07",
        "Risk interpretation bands",
        "Understand the display categories used in this project.",
    )

    bands = pd.DataFrame(
        {
            "Displayed category": [
                "Low",
                "Medium",
                "High",
            ],
            "Probability band": [
                "0%–5%",
                ">5%–20%",
                ">20%",
            ],
            "Interpretation": [
                "Lower model-estimated probability",
                "Intermediate model-estimated probability",
                "Higher model-estimated probability",
            ],
        }
    )

    st.dataframe(
        bands,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "These are project-defined display bands, not universal "
        "credit-risk thresholds."
    )

    # -----------------------------------------------------
    # 08 — RESEARCH LIMITATIONS
    # -----------------------------------------------------

    section_heading(
        "08",
        "Research limitations and validation",
        "Checks that should accompany responsible model interpretation.",
    )

    limitations = [
        "Document the dataset origin and the population represented.",
        "Verify that inference preprocessing matches training preprocessing.",
        "Report validation metrics and calibration evidence.",
        "Check performance across relevant subgroups where data permits.",
        "Evaluate distribution shift before using the model on a new population.",
        "Do not treat model outputs as confirmed bankruptcy or lending decisions.",
    ]

    for item in limitations:
        st.markdown(f"- {item}")

    st.markdown(
        """
        <div style="
            background:#332A18;
            border:1px solid #75602A;
            border-radius:12px;
            padding:16px;
            margin-top:18px;">
            <div style="color:#FBBF24;font-weight:750;">
                Research prototype — not a lending decision system
            </div>
            <div style="color:#E2D8BD;font-size:13px;margin-top:7px;">
                Model explanations describe the behavior of the
                supplied model. They do not establish causal
                relationships or guarantee future outcomes.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
