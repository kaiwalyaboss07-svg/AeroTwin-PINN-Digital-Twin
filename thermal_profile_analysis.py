import streamlit as st
import numpy as np
import pandas as pd
import torch
import plotly.express as px


def generate_thermal_profile(model, device, resolution=25, time_value=0.5):
    """Generate a 2D thermal profile from the trained PINN model."""

    x_values = np.linspace(0, 1, resolution)
    y_values = np.linspace(0, 1, resolution)

    records = []
    model.eval()

    points = [
        [float(x), float(y), float(time_value)]
        for y in y_values
        for x in x_values
    ]

    tensor = torch.tensor(
        points, dtype=torch.float32, device=device
    )

    with torch.no_grad():
        predictions = model(tensor).detach().cpu().numpy().reshape(-1)

    index = 0
    for y in y_values:
        for x in x_values:
            records.append({
                "X": float(x),
                "Y": float(y),
                "Time": float(time_value),
                "Temperature": float(predictions[index])
            })
            index += 1

    return pd.DataFrame(records)


def calculate_profile_statistics(data):
    temperatures = data["Temperature"].to_numpy()

    return {
        "Maximum": float(np.max(temperatures)),
        "Minimum": float(np.min(temperatures)),
        "Mean": float(np.mean(temperatures)),
        "Standard Deviation": float(np.std(temperatures)),
        "Range": float(np.max(temperatures) - np.min(temperatures))
    }


def render_thermal_profile_analysis(model, device):
    st.divider()
    st.header("Thermal Profile Analysis")

    st.write(
        "Explore the predicted temperature distribution across the "
        "normalized turbine blade domain at a selected simulation time."
    )

    col1, col2 = st.columns(2)

    with col1:
        resolution = st.slider(
            "Grid Resolution",
            min_value=10,
            max_value=60,
            value=25,
            step=5
        )

    with col2:
        time_value = st.slider(
            "Simulation Time",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05
        )

    with st.spinner("Calculating thermal profile..."):
        data = generate_thermal_profile(
            model,
            device,
            resolution,
            time_value
        )

    stats = calculate_profile_statistics(data)

    st.subheader("Thermal Statistics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Maximum", f"{stats['Maximum']:.4f}")
    c2.metric("Minimum", f"{stats['Minimum']:.4f}")
    c3.metric("Average", f"{stats['Mean']:.4f}")
    c4.metric("Temperature Range", f"{stats['Range']:.4f}")

    st.subheader("2D Temperature Distribution")

    heatmap = px.density_heatmap(
        data,
        x="X",
        y="Y",
        z="Temperature",
        nbinsx=resolution,
        nbinsy=resolution,
        histfunc="avg",
        color_continuous_scale="Turbo",
        title=f"Predicted Thermal Field at t = {time_value:.2f}"
    )

    heatmap.update_layout(
        xaxis_title="Normalized X Coordinate",
        yaxis_title="Normalized Y Coordinate",
        template="plotly_dark"
    )

    st.plotly_chart(heatmap, use_container_width=True)

    st.subheader("Temperature Distribution")

    histogram = px.histogram(
        data,
        x="Temperature",
        nbins=25,
        title="Predicted Temperature Frequency"
    )

    histogram.update_layout(template="plotly_dark")
    st.plotly_chart(histogram, use_container_width=True)

    st.subheader("Detailed Thermal Data")

    st.dataframe(data, use_container_width=True)

    csv_data = data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Thermal Profile CSV",
        data=csv_data,
        file_name="aerotwin_thermal_profile.csv",
        mime="text/csv"
    )