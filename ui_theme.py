"""
AeroTwin Professional UI Design System
Modern aerospace engineering dashboard theme.
"""

import streamlit as st


def apply_aerotwin_theme():

    st.markdown("""
    <style>

    /* ==================================
       GLOBAL DESIGN SYSTEM
    ================================== */

    :root {
        --background: #080F1C;
        --surface: #111D30;
        --surface-light: #17263B;
        --border: #263A52;
        --primary: #22D3EE;
        --secondary: #38BDF8;
        --text: #F1F5F9;
        --muted: #94A3B8;
    }

    .stApp {
        background: var(--background);
        color: var(--text);
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stHeader"] {
        background: rgba(8, 15, 28, 0.95);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* ==================================
       SIDEBAR DESIGN
    ================================== */

    section[data-testid="stSidebar"] {
        background: #0D1929;
        border-right: 1px solid var(--border);
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: var(--text);
        font-weight: 700;
    }

    section[data-testid="stSidebar"] p {
        color: var(--muted);
    }

    section[data-testid="stSidebar"] .stSlider {
        padding-top: 8px;
        padding-bottom: 12px;
    }

    /* ==================================
       MAIN HEADINGS
    ================================== */

    h1 {
        color: var(--text) !important;
        font-weight: 800 !important;
        letter-spacing: -1.2px;
    }

    h2, h3 {
        color: #E2E8F0 !important;
        font-weight: 700 !important;
        letter-spacing: -0.4px;
    }

    p {
        color: #CBD5E1;
    }

    /* ==================================
       DASHBOARD HERO
    ================================== */

    .aerotwin-hero {
        background:
            linear-gradient(
                120deg,
                #10243B 0%,
                #142F49 55%,
                #0D3B4B 100%
            );

        border: 1px solid #28516A;
        border-radius: 18px;

        padding: 32px 36px;
        margin-bottom: 28px;

        position: relative;
        overflow: hidden;
    }

    .aerotwin-badge {
        display: inline-block;
        background: rgba(34, 211, 238, 0.12);
        border: 1px solid rgba(34, 211, 238, 0.35);

        color: #67E8F9;
        padding: 6px 13px;
        border-radius: 30px;

        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin-bottom: 16px;
    }

    .aerotwin-title {
        font-size: 36px;
        font-weight: 800;
        color: #F8FAFC;

        letter-spacing: -1.5px;
        margin-bottom: 8px;
    }

    .aerotwin-subtitle {
        color: #B6C9DC;
        font-size: 15px;
        line-height: 1.7;
        max-width: 850px;
    }

    .aerotwin-footer {
        color: #64748B;
        font-size: 12px;
        margin-top: 18px;
    }

    /* ==================================
       METRIC CARDS
    ================================== */

    [data-testid="stMetric"] {
        background: var(--surface);

        border: 1px solid var(--border);
        border-radius: 14px;

        padding: 19px 20px;
        transition: 0.2s ease;
    }

    [data-testid="stMetric"]:hover {
        border-color: var(--primary);
        transform: translateY(-2px);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-size: 13px;
    }

    [data-testid="stMetricValue"] {
        color: #67E8F9 !important;
        font-size: 27px;
        font-weight: 750;
    }

    /* ==================================
       BUTTON DESIGN
    ================================== */

    .stButton button,
    .stDownloadButton button {
        border-radius: 9px;
        border: 1px solid #28516A;

        background: #12324A;
        color: #67E8F9;

        font-weight: 650;
        transition: 0.2s ease;
    }

    .stButton button:hover,
    .stDownloadButton button:hover {
        background: #16465D;
        border-color: var(--primary);
        color: white;
    }

    /* ==================================
       INPUT CONTROLS
    ================================== */

    .stSlider label,
    .stSelectbox label,
    .stNumberInput label {
        color: #CBD5E1 !important;
        font-weight: 600;
    }

    input, textarea {
        background: var(--surface) !important;
        color: white !important;
    }

    /* ==================================
       EXPANDERS AND CONTAINERS
    ================================== */

    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }

    hr {
        border-color: var(--border);
        margin-top: 25px;
        margin-bottom: 25px;
    }

    /* ==================================
       ALERTS
    ================================== */

    [data-testid="stAlert"] {
        border-radius: 11px;
        border: 1px solid var(--border);
    }

    /* ==================================
       CHARTS
    ================================== */

    [data-testid="stPlotlyChart"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;

        padding: 10px;
    }

    /* ==================================
       RESPONSIVE DESIGN
    ================================== */

    @media (max-width: 768px) {

        .block-container {
            padding: 1rem;
        }

        .aerotwin-hero {
            padding: 22px;
        }

        .aerotwin-title {
            font-size: 27px;
        }

        [data-testid="stMetricValue"] {
            font-size: 21px;
        }
    }

    </style>
    """, unsafe_allow_html=True)


def render_aerotwin_header():

    st.markdown("""
    <div class="aerotwin-hero">

        <div class="aerotwin-badge">
            SCIENTIFIC MACHINE LEARNING
        </div>

        <div class="aerotwin-title">
            AeroTwin
        </div>

        <div class="aerotwin-subtitle">
            Physics-Informed Neural Network based
            Thermal Digital Twin for Aerospace Engineering.
            Explore intelligent thermal prediction,
            3D blade visualization and physics-based analysis.
        </div>

        <div class="aerotwin-footer">
            AEROSPACE ENGINEERING  |  PINN TECHNOLOGY  |
            THERMAL SIMULATION
        </div>

    </div>
    """, unsafe_allow_html=True)