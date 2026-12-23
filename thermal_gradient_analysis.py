import streamlit as st
import numpy as np
import pandas as pd
import torch
import plotly.graph_objects as go


def calculate_temperature_field(model, device, resolution=50, time_value=0.5):

    model.eval()

    x = np.linspace(0, 1, resolution)
    y = np.linspace(0, 1, resolution)

    xx, yy = np.meshgrid(x, y)

    points = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        np.full(xx.size, time_value)
    ]).astype(np.float32)

    tensor = torch.tensor(
        points,
        dtype=torch.float32,
        device=device
    )

    with torch.no_grad():
        predictions = model(tensor).cpu().numpy().reshape(
            resolution, resolution
        )

    return x, y, predictions


def calculate_gradient(temperature, x, y):

    dy, dx = np.gradient(
        temperature,
        y[1] - y[0],
        x[1] - x[0]
    )

    magnitude = np.sqrt(dx ** 2 + dy ** 2)

    return dx, dy, magnitude


def render_thermal_gradient_analysis(model, device):

    st.divider()
    st.header("Thermal Gradient Analysis")

    st.write(
        "Analyze the spatial rate of temperature change across "
        "the synthetic PINN thermal field."
    )

    col1, col2 = st.columns(2)

    with col1:
        resolution = st.slider(
            "Grid resolution",
            min_value=20,
            max_value=100,
            value=50,
            step=10,
            key="gradient_resolution"
        )

    with col2:
        time_value = st.slider(
            "Simulation time",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            key="gradient_time"
        )

    with st.spinner("Calculating thermal gradients..."):

        x, y, temperature = calculate_temperature_field(
            model,
            device,
            resolution,
            time_value
        )

        dx, dy, magnitude = calculate_gradient(
            temperature,
            x,
            y
        )

    max_gradient = float(np.max(magnitude))
    mean_gradient = float(np.mean(magnitude))
    min_gradient = float(np.min(magnitude))

    max_location = np.unravel_index(
        np.argmax(magnitude),
        magnitude.shape
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Maximum Gradient", f"{max_gradient:.5f}")
    c2.metric("Average Gradient", f"{mean_gradient:.5f}")
    c3.metric("Minimum Gradient", f"{min_gradient:.5f}")

    st.subheader("Temperature Gradient Heatmap")

    fig = go.Figure(
        data=go.Heatmap(
            x=x,
            y=y,
            z=magnitude,
            colorscale="Turbo",
            colorbar=dict(title="Gradient magnitude")
        )
    )

    fig.update_layout(
        title="Spatial Temperature Gradient Distribution",
        xaxis_title="Normalized chord coordinate",
        yaxis_title="Normalized span coordinate",
        template="plotly_dark",
        height=550
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Gradient Direction")

    direction_fig = go.Figure(
        data=go.Heatmap(
            x=x,
            y=y,
            z=temperature,
            colorscale="Turbo",
            colorbar=dict(title="Normalized T")
        )
    )

    direction_fig.add_trace(
        go.Scatter(
            x=xx_values(x, max(1, resolution // 10)),
            y=yy_values(y, max(1, resolution // 10)),
            mode="markers",
            marker=dict(size=3, color="white"),
            name="Grid sample points"
        )
    )

    direction_fig.update_layout(
        title="Temperature Field Sampling",
        xaxis_title="Chord coordinate",
        yaxis_title="Span coordinate",
        template="plotly_dark",
        height=450
    )

    st.plotly_chart(direction_fig, use_container_width=True)

    st.info(
        f"Maximum gradient occurs near "
        f"x = {x[max_location[1]]:.3f}, "
        f"y = {y[max_location[0]]:.3f}."
    )

    records = pd.DataFrame({
        "X": np.tile(x, resolution),
        "Y": np.repeat(y, resolution),
        "Temperature": temperature.ravel(),
        "Gradient X": dx.ravel(),
        "Gradient Y": dy.ravel(),
        "Gradient Magnitude": magnitude.ravel()
    })

    st.subheader("Gradient Data")

    st.dataframe(records.head(20), use_container_width=True)

    st.download_button(
        "Download Gradient Analysis CSV",
        data=records.to_csv(index=False).encode("utf-8"),
        file_name="aerotwin_thermal_gradient.csv",
        mime="text/csv"
    )


def xx_values(x, step):
    return np.tile(x[::step], len(x[::step]))


def yy_values(y, step):
    return np.repeat(y[::step], len(y[::step]))