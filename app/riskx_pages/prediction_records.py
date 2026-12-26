
"""MSME-RiskX — Risk Command Wall with risk-coloured selection."""

import html
import pandas as pd
import streamlit as st

PROBABILITY_COL = "Predicted Bankruptcy Probability (%)"
CATEGORY_COL = "Illustrative Risk Category"

COMPANY_CANDIDATES = [
    "Company Name", "Company", "company_name",
    "company", "Business Name", "business_name", "Name"
]

IDENTIFIER_CANDIDATES = [
    "Company ID", "Company_ID", "company_id", "ID", "id"
]

DATE_CANDIDATES = [
    "Assessment Date", "Prediction Date",
    "Created At", "Timestamp", "Date", "date"
]

RISK_CONFIG = {
    "Low": {
        "color": "#34d399",
        "icon": "🟢",
        "description": "0–5% probability",
    },
    "Medium": {
        "color": "#fbbf24",
        "icon": "🟡",
        "description": "Above 5–20%",
    },
    "High": {
        "color": "#fb7185",
        "icon": "🔴",
        "description": "Above 20%",
    },
    "Unclassified": {
        "color": "#94a3b8",
        "icon": "⚪",
        "description": "Not classified",
    },
}


def find_column(frame, candidates):
    lookup = {str(col).lower(): col for col in frame.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def safe_value(value):
    try:
        if pd.isna(value):
            return "Not available"
    except (TypeError, ValueError):
        pass

    if isinstance(value, float):
        return f"{value:,.3f}".rstrip("0").rstrip(".")

    return str(value)


def get_company_name(row, company_col, index):
    if company_col:
        value = safe_value(row[company_col])
        if value != "Not available":
            return value

    return f"Company Record {index + 1}"


def get_risk_category(row):
    if CATEGORY_COL in row.index:
        category = str(row[CATEGORY_COL]).strip().lower()

        if "high" in category:
            return "High"
        if "medium" in category:
            return "Medium"
        if "low" in category:
            return "Low"

    probability = row[PROBABILITY_COL]

    if pd.isna(probability):
        return "Unclassified"

    if probability <= 5:
        return "Low"
    elif probability <= 20:
        return "Medium"

    return "High"


def get_feature_groups(frame, selected, excluded):
    financial_keywords = [
        "financial", "revenue", "profit", "income",
        "debt", "asset", "liability", "cash",
        "equity", "expense", "margin", "capital", "ratio"
    ]

    financial = []
    other = []

    for column in frame.columns:
        if column in excluded:
            continue

        if any(
            keyword in str(column).lower()
            for keyword in [
                "probability", "risk category", "prediction",
                "bankruptcy", "target", "label", "class"
            ]
        ):
            continue

        try:
            if pd.isna(selected[column]):
                continue
        except (TypeError, ValueError):
            pass

        if any(
            keyword in str(column).lower()
            for keyword in financial_keywords
        ):
            financial.append(column)
        else:
            other.append(column)

    return financial, other


def render_page(model, expected_features, results):

    st.markdown(
        """
        <style>
        .command-title {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.8px;
            margin-bottom: 3px;
        }

        .command-subtitle {
            color: #94a3b8;
            font-size: 0.88rem;
            margin-bottom: 20px;
        }

        .risk-zone-heading {
            font-size: 1.05rem;
            font-weight: 750;
            margin-bottom: 2px;
        }

        .risk-zone-caption {
            color: #94a3b8;
            font-size: 0.75rem;
            margin-bottom: 10px;
        }

        .dossier-panel {
            background: linear-gradient(145deg, #172235, #101827);
            border: 1px solid var(--selected-risk);
            border-left: 5px solid var(--selected-risk);
            border-radius: 15px;
            padding: 20px;
            margin: 10px 0 15px 0;
        }

        .dossier-small-label {
            color: #94a3b8;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .dossier-company-name {
            color: #f8fafc;
            font-size: 1.5rem;
            font-weight: 750;
            margin: 8px 0;
            overflow-wrap: anywhere;
        }

        .dossier-detail {
            background: #111c2d;
            border: 1px solid #29374c;
            border-radius: 10px;
            padding: 12px;
            margin-bottom: 8px;
        }

        .dossier-detail-label {
            color: #94a3b8;
            font-size: 0.75rem;
        }

        .dossier-detail-value {
            color: #f1f5f9;
            font-size: 0.95rem;
            font-weight: 650;
            margin-top: 5px;
            overflow-wrap: anywhere;
        }

        /* Selected company button uses its risk colour. */
        div[data-testid="stButton"] button[kind="primary"] {
            background: var(--selected-risk) !important;
            border: 1px solid var(--selected-risk) !important;
            color: #101827 !important;
            font-weight: 750 !important;
        }

        div[data-testid="stButton"] button[kind="primary"]:hover {
            filter: brightness(1.12);
        }

        div[data-testid="stButton"] button[kind="secondary"] {
            border-color: #35445a;
            background: #111c2d;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="command-title">Risk Command Wall</div>'
        '<div class="command-subtitle">'
        'Explore company records by model-estimated risk level.'
        '</div>',
        unsafe_allow_html=True,
    )

    # ---------------- DATA VALIDATION ----------------

    if results is None:
        st.info("No prediction records available. Start with Risk Assessment.")
        return

    if not isinstance(results, pd.DataFrame) or results.empty:
        st.info("There are no prediction records to display.")
        return

    if PROBABILITY_COL not in results.columns:
        st.error(f"Required column missing: {PROBABILITY_COL}")
        return

    frame = results.copy().reset_index(drop=True)

    frame[PROBABILITY_COL] = pd.to_numeric(
        frame[PROBABILITY_COL], errors="coerce"
    )

    company_col = find_column(frame, COMPANY_CANDIDATES)
    identifier_col = find_column(frame, IDENTIFIER_CANDIDATES)
    date_col = find_column(frame, DATE_CANDIDATES)

    frame["_risk_zone"] = frame.apply(get_risk_category, axis=1)

    # ---------------- SEARCH ----------------

    search = st.text_input(
        "⌕ Search companies",
        placeholder="Enter company name or ID...",
        key="command_wall_search",
    )

    filtered_indices = []

    for index, row in frame.iterrows():
        company = get_company_name(row, company_col, index)

        identifier = (
            safe_value(row[identifier_col])
            if identifier_col else ""
        )

        searchable_text = f"{company} {identifier}".lower()

        if search.strip().lower() in searchable_text:
            filtered_indices.append(index)

    filtered = frame.loc[filtered_indices]

    if filtered.empty:
        st.warning("No companies match your search.")
        return

    # ---------------- RISK SUMMARY ----------------

    counts = {
        "Low": int((filtered["_risk_zone"] == "Low").sum()),
        "Medium": int((filtered["_risk_zone"] == "Medium").sum()),
        "High": int((filtered["_risk_zone"] == "High").sum()),
        "Unclassified": int(
            (filtered["_risk_zone"] == "Unclassified").sum()
        ),
    }

    st.markdown("#### Portfolio risk distribution")

    summary_cols = st.columns(4)

    for col, risk_name in zip(
        summary_cols,
        ["Low", "Medium", "High", "Unclassified"],
    ):
        config = RISK_CONFIG[risk_name]

        with col:
            st.markdown(
                f"""
                <div class="dossier-detail">
                    <div class="dossier-detail-label">
                        {risk_name.upper()} RISK
                    </div>
                    <div style="
                        color:{config['color']};
                        font-size:1.65rem;
                        font-weight:800;
                    ">{counts[risk_name]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        f"Displaying {len(filtered):,} matching companies "
        f"out of {len(frame):,} records."
    )

    # ---------------- SELECTED COMPANY STATE ----------------

    selected_index = st.session_state.get(
        "command_wall_selected"
    )

    if selected_index not in filtered_indices:
        selected_index = filtered_indices[0]
        st.session_state["command_wall_selected"] = selected_index

    selected = frame.iloc[selected_index]
    selected_category = selected["_risk_zone"]

    selected_config = RISK_CONFIG[selected_category]
    selected_color = selected_config["color"]

    # Apply the selected company's risk colour to the selected button.
    st.markdown(
        f"""
        <style>
        :root {{
            --selected-risk: {selected_color};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- COMMAND WALL ----------------

    st.divider()
    st.markdown("#### Company risk zones")
    st.caption("Select any company to open its investigation dossier.")

    risk_columns = st.columns(3, gap="medium")

    for column, risk_name in zip(
        risk_columns, ["Low", "Medium", "High"]
    ):
        config = RISK_CONFIG[risk_name]

        zone_records = filtered[
            filtered["_risk_zone"] == risk_name
        ]

        with column:
            st.markdown(
                f"""
                <div class="risk-zone-heading"
                    style="color:{config['color']}">
                    {config['icon']} {risk_name.upper()} RISK
                </div>
                <div class="risk-zone-caption">
                    {counts[risk_name]} companies ·
                    {config['description']}
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.container(height=430, border=True):

                if zone_records.empty:
                    st.caption("No companies in this zone.")

                for index, row in zone_records.iterrows():
                    company = get_company_name(
                        row, company_col, index
                    )

                    probability = row[PROBABILITY_COL]

                    probability_text = (
                        f"{probability:.2f}%"
                        if pd.notna(probability)
                        else "N/A"
                    )

                    is_selected = index == selected_index

                    button_label = (
                        f"{'✓ ' if is_selected else ''}"
                        f"{company}\n"
                        f"{probability_text} bankruptcy probability"
                    )

                    st.button(
                        button_label,
                        key=f"command_company_{index}",
                        width="stretch",
                        type=(
                            "primary"
                            if is_selected
                            else "secondary"
                        ),
                        on_click=lambda selected=index: (
                            st.session_state.update(
                                {"command_wall_selected": selected}
                            )
                        ),
                    )

    # ---------------- SELECTED DOSSIER ----------------

    selected_index = st.session_state.get(
        "command_wall_selected"
    )

    if selected_index not in filtered_indices:
        selected_index = filtered_indices[0]
        st.session_state["command_wall_selected"] = selected_index

    selected = frame.iloc[selected_index]

    company_name = get_company_name(
        selected, company_col, selected_index
    )

    probability = selected[PROBABILITY_COL]
    category = selected["_risk_zone"]

    config = RISK_CONFIG[category]
    color = config["color"]

    st.divider()
    st.markdown("### Company investigation dossier")

    st.markdown(
        f"""
        <div class="dossier-panel"
             style="--selected-risk:{color}">
            <div class="dossier-small-label">
                Selected company
            </div>
            <div class="dossier-company-name">
                {html.escape(company_name)}
            </div>
            <span style="
                color:{color};
                font-weight:800;
                font-size:0.8rem;
            ">
                {config['icon']} {category.upper()} RISK
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_left, metric_right = st.columns(2)

    with metric_left:
        st.metric(
            "Bankruptcy probability",
            (
                f"{probability:.2f}%"
                if pd.notna(probability)
                else "Not available"
            ),
        )

    with metric_right:
        st.metric("Risk classification", category)

    if pd.notna(probability):
        st.progress(
            max(0.0, min(float(probability), 100.0)) / 100
        )

    # ---------------- DOSSIER TABS ----------------

    overview_tab, financial_tab, inputs_tab = st.tabs(
        ["Company Overview", "Financial Profile", "Model Inputs"]
    )

    excluded_columns = {
        PROBABILITY_COL,
        CATEGORY_COL,
        "_risk_zone",
        company_col,
        identifier_col,
        date_col,
    }

    financial_columns, other_columns = get_feature_groups(
        frame, selected, excluded_columns
    )

    with overview_tab:
        st.markdown("#### Company information")

        metadata = []

        if identifier_col:
            metadata.append(
                (str(identifier_col), safe_value(selected[identifier_col]))
            )

        if date_col:
            metadata.append(
                (str(date_col), safe_value(selected[date_col]))
            )

        if metadata:
            cols = st.columns(2)

            for position, (label, value) in enumerate(metadata):
                with cols[position % 2]:
                    st.markdown(
                        f"""
                        <div class="dossier-detail">
                            <div class="dossier-detail-label">
                                {html.escape(label)}
                            </div>
                            <div class="dossier-detail-value">
                                {html.escape(value)}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.caption(
                "No company identifier or assessment date "
                "was supplied with this record."
            )

        st.markdown("#### Risk interpretation")

        if category == "High":
            st.warning(
                "This record falls in the high-risk band. "
                "Further financial review may be appropriate."
            )
        elif category == "Medium":
            st.info(
                "This record falls in the medium-risk band. "
                "Review its financial indicators before drawing conclusions."
            )
        elif category == "Low":
            st.success(
                "This record falls in the low-risk band. "
                "The model estimates a relatively lower probability."
            )
        else:
            st.info("Risk classification is unavailable.")

    with financial_tab:
        st.markdown("#### Available financial indicators")

        if financial_columns:
            for start in range(0, min(len(financial_columns), 12), 3):
                group = financial_columns[start:start + 3]
                cols = st.columns(len(group))

                for position, column_name in enumerate(group):
                    with cols[position]:
                        st.markdown(
                            f"""
                            <div class="dossier-detail">
                                <div class="dossier-detail-label">
                                    {html.escape(str(column_name))}
                                </div>
                                <div class="dossier-detail-value">
                                    {html.escape(safe_value(selected[column_name]))}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
        else:
            st.info(
                "No identifiable financial indicator columns "
                "were supplied in this prediction record."
            )

    with inputs_tab:
        st.markdown("#### Model input profile")

        st.caption(
            "These are values supplied with the selected prediction. "
            "They are not explanations of the model's decision."
        )

        if other_columns:
            for start in range(0, len(other_columns), 3):
                group = other_columns[start:start + 3]
                cols = st.columns(len(group))

                for position, column_name in enumerate(group):
                    with cols[position]:
                        st.markdown(
                            f"""
                            <div class="dossier-detail">
                                <div class="dossier-detail-label">
                                    {html.escape(str(column_name))}
                                </div>
                                <div class="dossier-detail-value">
                                    {html.escape(safe_value(selected[column_name]))}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
        else:
            st.info("No additional model input fields are available.")

    # ---------------- EXPORT ----------------

    st.divider()

    export_frame = pd.DataFrame([selected]).drop(
        columns=["_risk_zone"]
    )

    st.download_button(
        "Download selected company record",
        data=export_frame.to_csv(index=False).encode("utf-8"),
        file_name=f"company_record_{selected_index + 1}.csv",
        mime="text/csv",
    )

    st.caption(
        "Prediction records are currently held in the Streamlit session. "
        "Persistent history will be added during the PostgreSQL phase."
    )
