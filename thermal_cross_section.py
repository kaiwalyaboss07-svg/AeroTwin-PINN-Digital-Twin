import streamlit as st
import numpy as np
import pandas as pd
import torch
import plotly.graph_objects as go


def predict_temperature(model, device, x, y, time_value):

    points = np.column_stack([
        x,
        y,
        np.full(len(x), time_value)
    ]).astype(np.float32)

    inputs = torch.tensor(
        points,
        dtype=torch.float32,
        device=device
    )

    model.eval()

    with torch.no_grad():
        predictions = model(inputs)

    return predictions.detach().cpu().numpy().reshape(-1)


def generate_cross_sections(
    model,
    device,
    resolution=100,
    time_value=0.5,
    fixed_x=0.5,
    fixed_y=0.5
):

    axis = np.linspace(0.0, 1.0, resolution)

    # Chordwise section: vary X, keep Y fixed.
    chord_x = axis
    chord_y = np.full(resolution, fixed_y)

    chord_temperature = predict_temperature(
        model,
        device,
        chord_x,
        chord_y,
        time_value
    )

    # Spanwise section: vary Y, keep X fixed.
    span_x = np.full(resolution, fixed_x)
    span_y = axis

    span_temperature = predict_temperature(
        model,
        device,
        span_x,
        span_y,
        time_value
    )

    chord_data = pd.DataFrame({
        "Chord Coordinate X": chord_x,
        "Fixed Span Coordinate Y": chord_y,
        "Normalized Temperature": chord_temperature
    })

    span_data = pd.DataFrame({
        "Fixed Chord Coordinate X": span_x,
        "Span Coordinate Y": span_y,
        "Normalized Temperature": span_temperature
    })

    return chord_data, span_data


def render_thermal_cross_section(model, device):

    st.divider()
    st.header("Thermal Cross-Section Analysis")

    st.write(
        "Explore how the predicted normalized temperature changes "
        "along selected chordwise and spanwise sections."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        fixed_x = st.slider(
            "Fixed chord coordinate X",
            0.0, 1.0, 0.5, 0.01,
            key="cross_section_x"
        )

    with col2:
        fixed_y = st.slider(
            "Fixed span coordinate Y",
            0.0, 1.0, 0.5, 0.01,
            key="cross_section_y"
        )

    with col3:
        time_value = st.slider(
            "Simulation time",
            0.0, 1.0, 0.5, 0.05,
            key="cross_section_time"
        )

    resolution = st.slider(
        "Cross-section resolution",
        20, 200, 100, 10,
        key="cross_section_resolution"
    )

    if st.button(
        "Generate Cross-Sections",
        type="primary",
        key="generate_cross_sections"
    ):

        with st.spinner("Calculating temperature profiles..."):

            chord_data, span_data = generate_cross_sections(
                model,
                device,
                resolution,
                time_value,
                fixed_x,
                fixed_y
            )

            st.session_state["chord_section_data"] = chord_data
            st.session_state["span_section_data"] = span_data

    if (
        "chord_section_data" not in st.session_state
        or "span_section_data" not in st.session_state
    ):
        st.info("Select the coordinates and generate cross-sections.")
        return

    chord_data = st.session_state["chord_section_data"]
    span_data = st.session_state["span_section_data"]

    st.subheader("1. Chordwise Temperature Distribution")

    chord_fig = go.Figure()

    chord_fig.add_trace(
        go.Scatter(
            x=chord_data["Chord Coordinate X"],
            y=chord_data["Normalized Temperature"],
            mode="lines",
            name="Chordwise temperature",
            line=dict(width=3)
        )
    )

    chord_fig.update_layout(
        xaxis_title="Chord coordinate X",
        yaxis_title="Normalized temperature",
        template="plotly_dark",
        height=400
    )

    st.plotly_chart(chord_fig, use_container_width=True)

    st.subheader("2. Spanwise Temperature Distribution")

    span_fig = go.Figure()

    span_fig.add_trace(
        go.Scatter(
            x=span_data["Span Coordinate Y"],
            y=span_data["Normalized Temperature"],
            mode="lines",
            name="Spanwise temperature",
            line=dict(width=3)
        )
    )

    span_fig.update_layout(
        xaxis_title="Span coordinate Y",
        yaxis_title="Normalized temperature",
        template="plotly_dark",
        height=400
    )

    st.plotly_chart(span_fig, use_container_width=True)

    st.subheader("3. Section Statistics")

    col1, col2 = st.columns(2)

    col1.metric(
        "Chordwise Maximum",
        f"{chord_data['Normalized Temperature'].max():.5f}"
    )

    col2.metric(
        "Spanwise Maximum",
        f"{span_data['Normalized Temperature'].max():.5f}"
    )

    col1.metric(
        "Chordwise Average",
        f"{chord_data['Normalized Temperature'].mean():.5f}"
    )

    col2.metric(
        "Spanwise Average",
        f"{span_data['Normalized Temperature'].mean():.5f}"
    )

    st.subheader("4. Export Cross-Section Data")

    combined_data = pd.concat(
        [
            chord_data.assign(Section="Chordwise"),
            span_data.assign(Section="Spanwise")
        ],
        ignore_index=True
    )

    st.download_button(
        "Download Cross-Section CSV",
        data=combined_data.to_csv(index=False).encode("utf-8"),
        file_name="aerotwin_cross_section_analysis.csv",
        mime="text/csv"
    )

    st.caption(
        "Results are based on synthetic normalized PINN predictions, "
        "not measured turbine temperatures."
    )