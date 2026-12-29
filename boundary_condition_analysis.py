"""Visual checks of AeroTwin PINN initial and boundary conditions."""
from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

def render_boundary_condition_analysis(model, device: str) -> None:
    st.caption("Checks the PINN against AeroTwin's synthetic initial condition and zero-temperature boundary conditions.")
    resolution = st.slider("Analysis resolution", 20, 120, 60, 10, key="bc_analysis_resolution")
    axis = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size, dtype=np.float32)]).astype(np.float32)
    target = (np.sin(np.pi * points[:, 0]) * np.sin(np.pi * points[:, 1])).reshape(resolution, resolution)
    with torch.no_grad():
        predicted = model(torch.tensor(points, dtype=torch.float32, device=device)).detach().cpu().numpy().reshape(resolution, resolution)
    error = predicted - target
    initial_rmse = float(np.sqrt(np.mean(error ** 2)))
    initial_mae = float(np.mean(np.abs(error)))

    edges = {
        "x = 0": np.column_stack([np.zeros_like(axis), axis, np.zeros_like(axis)]),
        "x = 1": np.column_stack([np.ones_like(axis), axis, np.zeros_like(axis)]),
        "y = 0": np.column_stack([axis, np.zeros_like(axis), np.zeros_like(axis)]),
        "y = 1": np.column_stack([axis, np.ones_like(axis), np.zeros_like(axis)]),
    }
    boundary_predictions = {}
    for name, edge_points in edges.items():
        with torch.no_grad():
            boundary_predictions[name] = model(torch.tensor(edge_points, dtype=torch.float32, device=device)).detach().cpu().numpy().reshape(-1)
    boundary_values = np.concatenate(list(boundary_predictions.values()))
    boundary_rmse = float(np.sqrt(np.mean(boundary_values ** 2)))
    boundary_max = float(np.max(np.abs(boundary_values)))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Initial RMSE", f"{initial_rmse:.6f}")
    c2.metric("Initial MAE", f"{initial_mae:.6f}")
    c3.metric("Boundary RMSE", f"{boundary_rmse:.6f}")
    c4.metric("Max boundary |T|", f"{boundary_max:.6f}")

    fig = go.Figure(go.Heatmap(x=axis, y=axis, z=predicted, colorscale="Inferno", colorbar={"title": "Normalized T"}))
    fig.update_layout(title="PINN prediction at initial time (t = 0)", xaxis_title="Normalized chord x", yaxis_title="Normalized span y", height=420)
    st.plotly_chart(fig, use_container_width=True)

    err_fig = go.Figure(go.Heatmap(x=axis, y=axis, z=np.abs(error), colorscale="Viridis", colorbar={"title": "Absolute error"}))
    err_fig.update_layout(title="Absolute error vs synthetic initial condition", xaxis_title="Normalized chord x", yaxis_title="Normalized span y", height=380)
    st.plotly_chart(err_fig, use_container_width=True)

    boundary_fig = go.Figure()
    for name, values in boundary_predictions.items():
        boundary_fig.add_trace(go.Scatter(x=axis, y=values, mode="lines", name=name))
    boundary_fig.add_hline(y=0, line_dash="dash", annotation_text="Expected boundary T = 0")
    boundary_fig.update_layout(title="Predicted temperature along the four boundaries", xaxis_title="Normalized edge coordinate", yaxis_title="Predicted normalized temperature", height=420)
    st.plotly_chart(boundary_fig, use_container_width=True)
    st.info("Lower error values indicate better agreement with the synthetic conditions. These are model checks, not real turbine measurements.")
