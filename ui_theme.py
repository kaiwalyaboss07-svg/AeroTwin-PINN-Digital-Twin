import streamlit as st


def apply_aerotwin_theme():

    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #07111f, #10243b);
        color: #e8f0fc;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background: #101f32;
        border-right: 1px solid #294766;
    }

    h1, h2, h3 {
        color: #f1f6ff !important;
        font-weight: 750 !important;
    }

    div[data-testid="stMetric"] {
        background: #172b43;
        border: 1px solid #294766;
        padding: 20px;
        border-radius: 14px;
    }

    div[data-testid="stMetricValue"] {
        color: #38bdf8 !important;
    }

    .stButton > button {
        background: linear-gradient(100deg, #0879c9, #06a6b7);
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: 700;
    }

    .stDownloadButton > button {
        background: #173650;
        color: white;
        border: 1px solid #2585b5;
        border-radius: 9px;
    }

    div[data-testid="stPlotlyChart"] {
        background: #101f32;
        border: 1px solid #294766;
        border-radius: 14px;
        padding: 12px;
    }

    div[data-testid="stExpander"] {
        background: #12243a;
        border: 1px solid #294766;
        border-radius: 12px;
    }

    hr {
        border-color: #294766;
    }

    </style>
    """, unsafe_allow_html=True)


def render_aerotwin_header():

    import textwrap

    header_html = textwrap.dedent("""
    <div style="
        background: linear-gradient(120deg, #103b60, #087f9c);
        padding: 55px 25px;
        border-radius: 18px;
        text-align: center;
        margin-bottom: 30px;
        border: 1px solid #2585b5;
    ">

        <div style="
            color: #67e8f9;
            font-size: 13px;
            font-weight: bold;
            letter-spacing: 3px;
            margin-bottom: 20px;
        ">
            SCIENTIFIC MACHINE LEARNING
        </div>

        <h1 style="
            color: white;
            font-size: 50px;
            font-weight: 800;
            margin: 20px 0;
        ">
            ✈ AeroTwin
        </h1>

        <h2 style="color: #e0f2fe;">
            3D Thermal Digital Twin
        </h2>

        <p style="
            color: #dbeafe;
            font-size: 16px;
            line-height: 1.8;
        ">
            Physics-Informed Neural Network Based Thermal Simulation
            <br>
            Intelligent Thermal Prediction | 3D Blade Visualization
        </p>

        <div style="
            color: #67e8f9;
            font-size: 12px;
            font-weight: bold;
            letter-spacing: 2px;
            margin-top: 25px;
        ">
            AEROSPACE ENGINEERING | PINN TECHNOLOGY | THERMAL SIMULATION
        </div>

    </div>
    """)

    st.markdown(header_html, unsafe_allow_html=True)


def apply_professional_theme():
    apply_aerotwin_theme()


def render_professional_footer():

    st.markdown("""
    <div style="
        text-align:center;
        padding:25px;
        margin-top:40px;
        border-top:1px solid #294766;
        color:#829bb8;
    ">
        <strong style="color:#38bdf8;">✈ AeroTwin</strong>
        <br><br>
        PHYSICS-INFORMED NEURAL NETWORK |
        THERMAL DIGITAL TWIN
        <br><br>
        © 2026 AeroTwin Research Project
    </div>
    """, unsafe_allow_html=True)