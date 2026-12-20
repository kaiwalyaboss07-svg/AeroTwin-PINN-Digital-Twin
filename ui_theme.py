import streamlit as st


def apply_professional_theme():

    st.markdown("""
    <style>

    /* Main application */
    .stApp {
        background: linear-gradient(
            135deg,
            #07111f 0%,
            #0b1729 55%,
            #101f35 100%
        );
        color: #e8f0fc;
    }

    /* Main content area */
    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #101f32,
            #0b1423
        );
        border-right: 1px solid #243b55;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #ffffff;
        font-weight: 700;
    }

    /* Main headings */
    h1 {
        color: #f1f6ff !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    h2 {
        color: #e5efff !important;
        font-weight: 750 !important;
    }

    h3 {
        color: #c8dcf5 !important;
        font-weight: 650 !important;
    }

    /* Paragraphs */
    p, label {
        color: #b8c8dc;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(
            145deg,
            #172b43,
            #102137
        );
        border: 1px solid #294766;
        padding: 22px;
        border-radius: 15px;
        box-shadow: 0 5px 18px rgba(0,0,0,0.20);
        transition: all 0.25s ease;
    }

    div[data-testid="stMetric"]:hover {
        border-color: #38bdf8;
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(14,165,233,0.12);
    }

    div[data-testid="stMetricLabel"] {
        color: #a9bfd9 !important;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(
            100deg,
            #0879c9,
            #06a6b7
        );
        color: white;
        border: none;
        border-radius: 9px;
        padding: 10px 22px;
        font-weight: 700;
        transition: all 0.25s ease;
    }

    .stButton > button:hover {
        background: linear-gradient(
            100deg,
            #0695ed,
            #10c4ce
        );
        color: white;
        transform: translateY(-2px);
        box-shadow: 0 5px 16px rgba(0,160,220,0.25);
    }

    /* Download buttons */
    .stDownloadButton > button {
        background: #173650;
        color: #e5f5ff;
        border: 1px solid #2585b5;
        border-radius: 9px;
        font-weight: 650;
    }

    /* Input fields */
    .stSelectbox div[data-baseweb="select"],
    .stTextInput input,
    .stNumberInput input {
        background-color: #14263b;
        border-radius: 8px;
        border-color: #34516d;
        color: white;
    }

    /* Sliders */
    .stSlider {
        padding-top: 8px;
        padding-bottom: 8px;
    }

    /* Expanders */
    div[data-testid="stExpander"] {
        background: #12243a;
        border: 1px solid #294766;
        border-radius: 12px;
        overflow: hidden;
    }

    /* Dataframes */
    div[data-testid="stDataFrame"] {
        border: 1px solid #294766;
        border-radius: 12px;
        overflow: hidden;
    }

    /* Plotly charts */
    div[data-testid="stPlotlyChart"] {
        background: #101f32;
        border: 1px solid #263f5b;
        border-radius: 14px;
        padding: 12px;
        margin-top: 12px;
        margin-bottom: 18px;
    }

    /* Information boxes */
    div[data-testid="stAlert"] {
        border-radius: 10px;
        border: 1px solid #34516d;
    }

    /* Section separators */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(
            90deg,
            transparent,
            #315574,
            transparent
        );
        margin-top: 35px;
        margin-bottom: 35px;
    }

    /* Links */
    a {
        color: #38bdf8 !important;
    }

    /* Professional footer */
    .aerotwin-footer {
        text-align: center;
        padding: 25px 15px;
        margin-top: 45px;
        border-top: 1px solid #294766;
        color: #829bb8;
        font-size: 13px;
        letter-spacing: 1px;
    }

    .aerotwin-footer strong {
        color: #38bdf8;
    }

    /* Smooth scrolling */
    html {
        scroll-behavior: smooth;
    }

    /* Responsive layout */
    @media (max-width: 768px) {

        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

        h1 {
            font-size: 27px !important;
        }

        h2 {
            font-size: 22px !important;
        }

        div[data-testid="stMetric"] {
            padding: 12px;
        }
    }

    </style>
    """, unsafe_allow_html=True)


def render_professional_footer():

    st.markdown("""
    <div class="aerotwin-footer">
        <strong>✈ AeroTwin</strong>
        <br><br>
        PHYSICS-INFORMED NEURAL NETWORK |
        THERMAL DIGITAL TWIN
        <br><br>
        Aerospace Engineering · Scientific Machine Learning
        <br><br>
        © 2026 AeroTwin Research Project
    </div>
    """, unsafe_allow_html=True)
    def apply_aerotwin_theme():
    apply_professional_theme()


def render_aerotwin_header():
    st.markdown("""
    <div style="
        background: linear-gradient(120deg,#103b60,#087f9c);
        padding: 35px;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 25px;
        border: 1px solid #2585b5;
    ">
        <div style="
            color:#67e8f9;
            font-size:13px;
            font-weight:bold;
            letter-spacing:3px;
        ">
            SCIENTIFIC MACHINE LEARNING
        </div>

        <h1 style="color:white;font-size:48px;">
            ✈ AeroTwin
        </h1>

        <h3 style="color:#e0f2fe;">
            3D Thermal Digital Twin
        </h3>

        <p style="color:#dbeafe;">
            Physics-Informed Neural Network Based Thermal Simulation
            <br>
            Intelligent Thermal Prediction | 3D Blade Visualization
        </p>
    </div>
    """, unsafe_allow_html=True)