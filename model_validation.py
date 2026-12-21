"""
AeroTwin - Advanced PINN Model Validation
Scientific comparison of PINN predictions against
the synthetic analytical heat-equation reference.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch

from data import analytical_temperature


def generate_validation_data(model, device, resolution=60, time_value=0.5):

    axis = np.linspace(0.0, 1.0, resolution)

    xx, yy = np.meshgrid(axis, axis)

    points = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        np.full(xx.size, time_value)
    ]).astype(np.float32)

    tensor_points = torch.tensor(
        points,
        dtype=torch.float32,
        device=device
    )

    model.eval()

    with torch.no_grad():
        predictions = model(tensor_points).cpu().numpy().reshape(-1)

    reference = analytical_temperature(points).reshape(-1)

    return points, predictions, reference


def calculate_validation_metrics(predictions, reference):

    errors = predictions - reference

    mae = float(np.mean(np.abs(errors)))

    rmse = float(np.sqrt(np.mean(errors ** 2)))

    max_error = float(np.max(np.abs(errors)))

    mean_error = float(np.mean(errors))

    reference_range = float(
        np.max(reference) - np.min(reference)
    )

    if reference_range > 1e-12:
        nrmse = rmse / reference_range
    else:
        nrmse = float("nan")

    return {
        "MAE": mae,
        "RMSE": rmse,
        "Maximum Absolute Error": max_error,
        "Mean Error": mean_error,
        "Normalized RMSE": nrmse
    }


def render_model_validation(model, device):

    st.divider()

    st.header("9. PINN Model Validation Centre")

    st.write(
        "Evaluate the prediction performance of the "
        "Physics-Informed Neural Network against the "
        "synthetic analytical reference solution."
    )

    col1, col2 = st.columns(2)

    with col1:
        resolution = st.select_slider(
            "Validation grid resolution",
            options=[20, 30, 40, 50, 60, 80, 100],
            value=60,
            key="validation_resolution"
        )

    with col2:
        time_value = st.slider(
            "Validation simulation time",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.05,
            key="validation_time"
        )

    with st.spinner("Evaluating PINN predictions..."):

        points, predictions, reference = generate_validation_data(
            model,
            device,
            resolution,
            time_value
        )

    metrics = calculate_validation_metrics(
        predictions,
        reference
    )

    # Performance metrics

    st.subheader("Validation Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE", f"{metrics['MAE']:.6f}")

    c2.metric("RMSE", f"{metrics['RMSE']:.6f}")

    c3.metric(
        "Maximum Error",
        f"{metrics['Maximum Absolute Error']:.6f}"
    )

    c4.metric(
        "Normalized RMSE",
        f"{metrics['Normalized RMSE']:.4%}"
    )

    # Prediction comparison

    st.subheader("Prediction vs Analytical Reference")

    scatter = go.Figure()

    scatter.add_trace(
        go.Scatter(
            x=reference,
            y=predictions,
            mode="markers",
            marker=dict(
                color=points[:, 0],
                colorscale="Turbo",
                size=5,
                opacity=0.65,
                colorbar=dict(title="X coordinate")
            ),
            name="PINN predictions"
        )
    )

    lower = min(predictions.min(), reference.min())
    upper = max(predictions.max(), reference.max())

    scatter.add_trace(
        go.Scatter(
            x=[lower, upper],
            y=[lower, upper],
            mode="lines",
            line=dict(
                color="red",
                dash="dash"
            ),
            name="Perfect prediction"
        )
    )

    scatter.update_layout(
        title="PINN Prediction Accuracy",
        xaxis_title="Analytical Reference",
        yaxis_title="PINN Prediction",
        template="plotly_dark",
        height=480
    )

    st.plotly_chart(scatter, use_container_width=True)

    # Error distribution

    st.subheader("Prediction Error Distribution")

    errors = predictions - reference

    histogram = go.Figure()

    histogram.add_trace(
        go.Histogram(
            x=errors,
            nbinsx=40,
            marker_color="#22D3EE",
            name="Prediction errors"
        )
    )

    histogram.update_layout(
        title="Distribution of PINN Prediction Errors",
        xaxis_title="Prediction Error",
        yaxis_title="Frequency",
        template="plotly_dark",
        height=400
    )

    st.plotly_chart(histogram, use_container_width=True)

    # Spatial error analysis

    st.subheader("Spatial Prediction Error")

    error_grid = np.abs(errors).reshape(
        resolution,
        resolution
    )

    axis = np.linspace(0, 1, resolution)

    error_map = go.Figure(
        go.Heatmap(
            x=axis,
            y=axis,
            z=error_grid,
            colorscale="Viridis",
            colorbar=dict(title="Absolute Error")
        )
    )

    error_map.update_layout(
        title="Spatial Absolute Error Distribution",
        xaxis_title="Chord Coordinate",
        yaxis_title="Span Coordinate",
        template="plotly_dark",
        height=450
    )

    st.plotly_chart(error_map, use_container_width=True)

    # Validation table

    st.subheader("Detailed Validation Results")

    validation_df = pd.DataFrame({
        "X Coordinate": points[:, 0],
        "Y Coordinate": points[:, 1],
        "Simulation Time": points[:, 2],
        "PINN Prediction": predictions,
        "Analytical Reference": reference,
        "Absolute Error": np.abs(errors)
    })

    st.dataframe(
        validation_df.head(100),
        use_container_width=True,
        hide_index=True
    )

    # Report export

    st.subheader("Export Validation Report")

    report = pd.DataFrame([
        {"Metric": key, "Value": value}
        for key, value in metrics.items()
    ])

    csv_report = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Validation Metrics CSV",
        data=csv_report,
        file_name="aerotwin_model_validation.csv",
        mime="text/csv"
    )

    st.success("PINN validation analysis completed.")

    st.caption(
        "Validation uses a synthetic analytical heat-equation "
        "reference. Results do not represent measured turbine "
        "performance or experimentally established accuracy."
    )