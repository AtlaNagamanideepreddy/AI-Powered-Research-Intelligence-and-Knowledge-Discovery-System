# Global Streamlit CSS styles for the dark-navy glassmorphic Research AI UI and readable typography.

from __future__ import annotations

import streamlit as st

APP_CSS = """
<style>
    /* Deep navy gradient app canvas & website-grade typography */
    .stApp {
        background: radial-gradient(circle at 80% 10%, rgba(79, 70, 229, 0.22), transparent 45%),
                    radial-gradient(circle at 20% 80%, rgba(6, 182, 212, 0.14), transparent 45%),
                    linear-gradient(160deg, #070B1E 0%, #0D1330 55%, #090E26 100%) !important;
        color: #F8FAFC !important;
        font-size: 16px !important;
        line-height: 1.6 !important;
    }

    html, body, [class*="css"] {
        font-size: 16px !important;
        line-height: 1.6 !important;
        color: #F8FAFC;
    }

    .stMarkdown p, .stMarkdown li, .stText, .stAlert p {
        font-size: 16px !important;
        line-height: 1.6 !important;
        color: #E2E8F0;
    }

    /* Headings hierarchy */
    h1 {
        font-size: 2.15rem !important;
        font-weight: 700 !important;
        line-height: 1.22 !important;
        color: #FFFFFF !important;
        margin-bottom: 0.4rem !important;
    }

    h2 {
        font-size: 1.5rem !important;
        font-weight: 600 !important;
        line-height: 1.3 !important;
        color: #F8FAFC !important;
    }

    h3 {
        font-size: 1.2rem !important;
        font-weight: 600 !important;
        line-height: 1.35 !important;
        color: #F1F5F9 !important;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1028 0%, #090D22 100%) !important;
        border-right: 1px solid rgba(129, 140, 248, 0.18) !important;
    }

    section[data-testid="stSidebar"] .stRadio label {
        padding: 6px 10px !important;
        border-radius: 10px !important;
        margin-bottom: 2px !important;
        transition: background 0.15s ease !important;
    }

    section[data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(99, 102, 241, 0.16) !important;
    }

    section[data-testid="stSidebar"] .stRadio label p {
        font-size: 1.02rem !important;
        font-weight: 500 !important;
        color: #E2E8F0 !important;
    }

    /* Captions & labels */
    .stCaption, [data-testid="stCaptionContainer"] p {
        font-size: 0.92rem !important;
        color: #94A3B8 !important;
        line-height: 1.45 !important;
    }

    label, .stCheckbox label p, .stSelectbox label p, .stTextInput label p {
        font-size: 0.98rem !important;
        font-weight: 500 !important;
        color: #E2E8F0 !important;
    }

    /* Glassmorphic bordered containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(17, 24, 56, 0.72) !important;
        border: 1px solid rgba(129, 140, 248, 0.22) !important;
        border-radius: 14px !important;
        backdrop-filter: blur(10px);
    }

    /* Buttons */
    .stButton button, .stDownloadButton button, .stLinkButton a {
        font-size: 0.96rem !important;
        font-weight: 600 !important;
        padding: 0.5rem 1rem !important;
        border-radius: 10px !important;
        border: 1px solid rgba(129, 140, 248, 0.3) !important;
        transition: all 0.15s ease !important;
    }

    .stButton button[kind="primary"] {
        background: linear-gradient(90deg, #6366F1 0%, #8B5CF6 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.35) !important;
    }

    .stButton button[kind="primary"]:hover {
        filter: brightness(1.1) !important;
        transform: translateY(-1px);
    }

    /* Inputs */
    .stTextInput input, .stTextArea textarea, .stNumberInput input, [data-baseweb="select"] > div {
        background: rgba(15, 22, 50, 0.88) !important;
        border: 1px solid rgba(129, 140, 248, 0.28) !important;
        border-radius: 10px !important;
        color: #F8FAFC !important;
        font-size: 0.98rem !important;
    }

    /* Metrics */
    [data-testid="stMetric"] {
        background: rgba(19, 27, 62, 0.78);
        border: 1px solid rgba(129, 140, 248, 0.22);
        border-radius: 14px;
        padding: 14px 18px;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.85rem !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
    }

    [data-testid="stMetricLabel"] p {
        font-size: 0.95rem !important;
        color: #94A3B8 !important;
    }

    /* Custom template components */
    .hero-banner {
        background: linear-gradient(125deg, rgba(30, 41, 92, 0.85) 0%, rgba(49, 46, 129, 0.72) 50%, rgba(15, 23, 62, 0.9) 100%);
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 18px;
        box-shadow: 0 12px 32px rgba(5, 8, 24, 0.45);
    }

    .hero-pill {
        display: inline-block;
        background: rgba(99, 102, 241, 0.22);
        border: 1px solid rgba(129, 140, 248, 0.45);
        color: #C7D2FE;
        font-size: 0.88rem;
        font-weight: 600;
        padding: 4px 14px;
        border-radius: 999px;
        margin-bottom: 12px;
    }

    .hero-title {
        font-size: 2.25rem;
        font-weight: 800;
        line-height: 1.2;
        color: #FFFFFF;
        margin-bottom: 10px;
    }

    .hero-gradient {
        background: linear-gradient(90deg, #60A5FA 0%, #A78BFA 50%, #22D3EE 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        color: #CBD5E1;
        max-width: 780px;
        margin-bottom: 10px;
    }

    .sidebar-brand {
        text-align: center;
        padding: 10px 8px 16px 8px;
        border-bottom: 1px solid rgba(129, 140, 248, 0.18);
        margin-bottom: 12px;
    }

    .sidebar-brand-title {
        font-size: 1.35rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38BDF8 0%, #A78BFA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2px;
    }

    .sidebar-brand-sub {
        font-size: 0.85rem;
        color: #94A3B8;
    }

    .sidebar-promo {
        background: linear-gradient(145deg, rgba(49, 46, 129, 0.55), rgba(15, 23, 62, 0.85));
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 14px;
        padding: 14px;
        text-align: center;
        margin-top: 12px;
    }

    .sidebar-promo-badge {
        display: inline-block;
        background: linear-gradient(90deg, #6366F1 0%, #8B5CF6 100%);
        color: #FFFFFF;
        font-size: 0.82rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 999px;
        margin-top: 6px;
    }
</style>
"""


def apply_app_styles() -> None:
    """Inject global dark-navy glassmorphic CSS and readable typography into Streamlit."""
    st.markdown(APP_CSS, unsafe_allow_html=True)
