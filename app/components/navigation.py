
"""Sidebar navigation for the MSME-RiskX workspace."""

import streamlit as st


NAV_SECTIONS = {
    "WORKSPACE": [
        ("Overview", "⌂"),
        ("Risk Assessment", "◈"),
        ("Company Analysis", "▦"),
        ("Risk Analytics", "◷"),
        ("Prediction Records", "▤"),
    ],
    "INTELLIGENCE": [
        ("Model Insights", "✧"),
        ("About the Model", "ⓘ"),
    ],
}


def render_navigation():
    """Render sidebar navigation and return the selected page."""

    all_pages = [
        page
        for section in NAV_SECTIONS.values()
        for page, _ in section
    ]

    if st.session_state.get("riskx_page") not in all_pages:
        st.session_state["riskx_page"] = "Overview"

    with st.sidebar:

        # Brand
        st.markdown(
            '<div class="riskx-brand">◈ MSME-RiskX</div>',
            unsafe_allow_html=True,
        )

        st.caption("AI-POWERED CREDIT RISK INTELLIGENCE")

        st.divider()

        # Navigation sections
        for section_name, items in NAV_SECTIONS.items():

            st.markdown(f"#### {section_name}")

            for page, icon in items:

                is_active = (
                    st.session_state["riskx_page"] == page
                )

                st.button(
                    f"{icon}   {page}",
                    key=f"nav_{page.lower().replace(' ', '_')}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    on_click=lambda target=page: (
                        st.session_state.update(
                            {"riskx_page": target}
                        )
                    ),
                )

        st.divider()

        # Project information
        st.markdown("#### PROJECT INFORMATION")

        st.caption("MSME-RiskX")
        st.caption("Finance-Aware Credit Risk Analytics")

        st.markdown(
            """
            <div style="
                background:#151f32;
                border:1px solid #26364f;
                padding:12px;
                border-radius:10px;
                margin-top:8px;
            ">
                <div style="color:#60a5fa;font-size:12px;">
                    RESEARCH PROTOTYPE
                </div>
                <div style="color:#94a3b8;font-size:11px;margin-top:5px;">
                    Model-based bankruptcy risk assessment
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["riskx_page"]
