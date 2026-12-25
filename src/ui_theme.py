
"""
Shared Dark Navy & Cyan Streamlit Theme Utilities
for FloodShield 360°.
"""

from __future__ import annotations

from html import escape
from textwrap import dedent

import streamlit as st


# ==========================================
# CUSTOM CSS THEME
# ==========================================

CUSTOM_CSS = """
<style>

/* Main application */
.stApp {
    background: linear-gradient(
        180deg,
        #071324 0%,
        #0a192f 60%,
        #0d2137 100%
    );
    color: #f8fafc;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #06101f,
        #0a192b
    ) !important;
    border-right: 1px solid rgba(34, 211, 238, 0.3);
}

/* Sidebar navigation */
section[data-testid="stSidebar"]
[data-testid="stSidebarNav"] {
    padding: 12px 10px;
}

section[data-testid="stSidebar"]
[data-testid="stSidebarNav"] a {
    border-radius: 11px;
    padding: 10px 13px;
    margin: 5px 0;
    border: 1px solid transparent;
    transition: all 0.2s ease;
}

section[data-testid="stSidebar"]
[data-testid="stSidebarNav"] a:hover {
    background: rgba(34, 211, 238, 0.12);
    border-color: rgba(34, 211, 238, 0.45);
    transform: translateX(4px);
}

section[data-testid="stSidebar"]
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: linear-gradient(90deg, #0e7490, #164e63);
    border: 1px solid #22d3ee;
    box-shadow: 0 4px 15px rgba(34, 211, 238, 0.16);
}

section[data-testid="stSidebar"]
[data-testid="stSidebarNav"] span {
    color: #e2e8f0;
    font-weight: 500;
}

/* Sidebar branding */
.fs-sidebar-brand {
    background: linear-gradient(135deg, #102b46, #082f49);
    border: 1px solid rgba(34, 211, 238, 0.45);
    border-radius: 16px;
    padding: 19px 12px;
    margin: 12px 0 18px 0;
    text-align: center;
    box-shadow: 0 6px 22px rgba(0, 0, 0, 0.3);
}

.fs-sidebar-logo {
    color: #22d3ee;
    font-size: 1.22rem;
    font-weight: 800;
    letter-spacing: 0.4px;
}

.fs-sidebar-tagline {
    color: #cbd5e1;
    font-size: 0.78rem;
    line-height: 1.7;
    margin-top: 9px;
}

.fs-sidebar-status {
    display: inline-block;
    margin-top: 13px;
    padding: 6px 12px;
    border-radius: 20px;
    background: rgba(34, 211, 238, 0.12);
    border: 1px solid rgba(34, 211, 238, 0.35);
    color: #67e8f9;
    font-size: 0.7rem;
    font-weight: 700;
}

/* Sidebar buttons */
section[data-testid="stSidebar"] .stButton button {
    width: 100%;
    background: linear-gradient(90deg, #0891b2, #0e7490);
    color: white;
    border: 1px solid #22d3ee;
    border-radius: 9px;
    font-weight: 600;
    transition: all 0.2s ease;
}

section[data-testid="stSidebar"] .stButton button:hover {
    background: #155e75;
    border-color: #67e8f9;
}

/* Headings */
h1, h2, h3, h4 {
    color: #f8fafc !important;
    letter-spacing: -0.01em;
}

/* Metric and feature cards */
.fs-card {
    background: rgba(17, 34, 64, 0.88);
    border: 1px solid rgba(34, 211, 238, 0.28);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
}

.fs-card-title {
    color: #22d3ee;
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 6px;
}

.fs-card-value {
    color: #f8fafc;
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1.15;
}

.fs-card-sub {
    color: #94a3b8;
    font-size: 0.82rem;
    margin-top: 6px;
}

/* Hero banner */
.fs-hero {
    background: linear-gradient(
        135deg,
        rgba(8, 47, 73, 0.92),
        rgba(15, 23, 42, 0.95)
    );
    border: 1px solid rgba(34, 211, 238, 0.45);
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 20px;
    box-shadow: 0 10px 30px rgba(6, 182, 212, 0.14);
}

.fs-hero h1 {
    margin: 0;
    font-size: 2.35rem;
    color: #22d3ee !important;
}

.fs-tagline {
    font-size: 1.15rem;
    font-weight: 500;
    color: #e2e8f0;
    margin: 6px 0 10px 0;
}

.fs-subtitle {
    color: #cbd5e1;
    font-size: 0.96rem;
    margin: 0;
}

/* Notices */
.fs-notice {
    background: rgba(245, 158, 11, 0.12);
    border-left: 4px solid #f59e0b;
    border-radius: 8px;
    padding: 10px 14px;
    color: #fde68a;
    font-size: 0.88rem;
    margin-bottom: 14px;
}

.fs-synthetic {
    background: rgba(56, 189, 248, 0.12);
    border-left: 4px solid #38bdf8;
    border-radius: 8px;
    padding: 10px 14px;
    color: #bae6fd;
    font-size: 0.88rem;
    margin-bottom: 14px;
}

/* Risk badge */
.fs-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.85rem;
    color: #ffffff;
}

/* Buttons */
.stButton > button {
    border-radius: 9px;
    transition: all 0.2s ease;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #cbd5e1;
}

.stTabs [aria-selected="true"] {
    color: #22d3ee !important;
}

/* Dividers */
hr {
    border-color: rgba(34, 211, 238, 0.2);
}

</style>
"""


# ==========================================
# APPLY THEME
# ==========================================

def apply_theme(
    page_title: str,
    page_icon: str = "🌊"
) -> None:
    """Configure Streamlit page and apply custom theme."""

    st.set_page_config(
        page_title=f"{page_title} | FloodShield 360°",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        CUSTOM_CSS,
        unsafe_allow_html=True
    )


# ==========================================
# SIDEBAR BRANDING AND QUICK NAVIGATION
# ==========================================

def render_sidebar_brand(
    is_synthetic: bool = False
) -> None:
    """Display FloodShield branding and quick navigation."""

    pages = {
        "🌧️ Rainfall Prediction":
            "pages/1_Rainfall_Prediction.py",

        "🚨 Flood Classification":
            "pages/2_Flood_Classification.py",

        "🔬 Clustering":
            "pages/3_Vulnerability_Clustering.py",

        "🧠 Explainable AI":
            "pages/4_Explainable_AI.py",

        "🎛️ What-If Simulator":
            "pages/5_What_If_Simulator.py",

        "🗺️ Geographic Map":
            "pages/6_Geographic_Risk_Map.py",

        "🛟 Community Preparedness":
            "pages/7_Community_Preparedness.py",

        "📊 Model Performance":
            "pages/8_Model_Performance.py",
    }

    with st.sidebar:

        # Branding card
        brand_html = dedent("""
            <div class="fs-sidebar-brand">
                <div class="fs-sidebar-logo">
                    🛡️ FLOODSHIELD 360°
                </div>
                <div class="fs-sidebar-tagline">
                    Predict Earlier.<br>
                    Prepare Smarter.<br>
                    Protect Lives.
                </div>
                <div class="fs-sidebar-status">
                    ✦ AI FLOOD INTELLIGENCE
                </div>
            </div>
        """)

        st.markdown(
            brand_html,
            unsafe_allow_html=True
        )

        st.divider()

        st.caption("FLOODSHIELD 360°")
        st.caption("AI-Powered Flood Analysis Platform")


# ==========================================
# METRIC CARD
# ==========================================

def metric_card(
    title: str,
    value: str,
    subtitle: str = ""
) -> None:
    """Display a styled metric card without exposing HTML source."""

    safe_title = escape(str(title))
    safe_value = escape(str(value))
    safe_subtitle = escape(str(subtitle))

    subtitle_html = ""

    if safe_subtitle:
        subtitle_html = (
            f'<div class="fs-card-sub">{safe_subtitle}</div>'
        )

    card_html = (
        '<div class="fs-card">'
        f'<div class="fs-card-title">{safe_title}</div>'
        f'<div class="fs-card-value">{safe_value}</div>'
        f'{subtitle_html}'
        '</div>'
    )

    st.markdown(
        card_html,
        unsafe_allow_html=True
    )
