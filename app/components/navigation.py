"""Sidebar navigation for MSME-RiskX."""
import streamlit as st

NAV_ITEMS = [
    "Overview",
    "Risk Assessment",
    "Company Analysis",
    "Risk Analytics",
    "Prediction Records",
    "Model Insights",
    "About the Model",
]

def render_navigation():
    if "riskx_page" not in st.session_state:
        st.session_state["riskx_page"] = "Overview"

    with st.sidebar:
        st.markdown('<div class="riskx-brand">◈ AI MSME Credit Risk Assistant</div>', unsafe_allow_html=True)
        st.caption("FINANCIAL RISK INTELLIGENCE")
        st.divider()
        st.markdown("#### NAVIGATION")
        for nav_item in NAV_ITEMS:
            is_active = st.session_state["riskx_page"] == nav_item
            st.button(
                nav_item,
                key=f"nav_{nav_item.lower().replace(' ', '_')}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=lambda target=nav_item: st.session_state.update({"riskx_page": target}),
            )
        st.divider()
        st.markdown("#### PROJECT")
        st.caption("MSME-RiskX · Finance-Aware Credit Risk Analytics")
        st.caption("Research decision-support prototype for batch bankruptcy-probability assessment.")

    return st.session_state["riskx_page"]
