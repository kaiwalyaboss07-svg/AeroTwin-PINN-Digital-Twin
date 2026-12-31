"""Analyze how evenly temperature is distributed across the blade domain."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch


def render_thermal_uniformity_analysis(model, device: str) -> None:
    st.caption(
        "Measures how evenly the PINN-predicted normalized temperature is "
        "distributed over the 2D blade domain at a selected simulation time."
    )

    c1, c2 = st.columns(2)
    with c1:
        time_value = st.slider(
            "Simulation time", 0.0, 1.0, 0.50, 0.02,
            key="uniformity_time"
        )
    with c2:
        resolution = st.slider(
            "Grid resolution", 20, 120, 60, 10,
            key="uniformity_resolution"
        )

    axis = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        np.full(xx.size, time_value, dtype=np.float32),
    ]).astype(np.float32)

    with torch.no_grad():
        temperature = model(
            torch.tensor(points, dtype=torch.float32, device=device)
        ).detach().cpu().numpy().reshape(resolution, resolution)

    values = temperature.reshape(-1)
    mean_t = float(np.mean(values))
    std_t = float(np.std(values))
    min_t = float(np.min(values))
    max_t = float(np.max(values))
    median_t = float(np.median(values))
    p10 = float(np.percentile(values, 10))
    p90 = float(np.percentile(values, 90))
    cv = float(std_t / abs(mean_t) * 100.0) if abs(mean_t) > 1e-12 else float("nan")
    spread = p90 - p10

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean temperature", f"{mean_t:.5f}")
    m2.metric("Temperature standard deviation", f"{std_t:.5f}")
    m3.metric("P90 − P10 spread", f"{spread:.5f}")
    m4.metric("Coefficient of variation", f"{cv:.2f}%" if np.isfinite(cv) else "N/A")

    st.subheader("Temperature distribution map")
    heatmap = go.Figure(go.Heatmap(
        x=axis,
        y=axis,
        z=temperature,
        colorscale="Inferno",
        colorbar={"title": "Normalized T"},
    ))
    heatmap.update_layout(
        title=f"Predicted temperature field at t = {time_value:.2f}",
        xaxis_title="Normalized chord x",
        yaxis_title="Normalized span y",
        height=430,
    )
    st.plotly_chart(heatmap, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Temperature frequency distribution")
        histogram = go.Figure(go.Histogram(
            x=values,
            nbinsx=30,
            name="Temperature values",
        ))
        histogram.update_layout(
            xaxis_title="Normalized temperature",
            yaxis_title="Number of grid points",
            height=360,
        )
        st.plotly_chart(histogram, use_container_width=True)

    with right:
        st.subheader("Temperature statistics")
        stats = pd.DataFrame({
            "Metric": [
                "Minimum", "10th percentile", "Median", "Mean",
                "90th percentile", "Maximum", "Standard deviation",
            ],
            "Value": [min_t, p10, median_t, mean_t, p90, max_t, std_t],
        })
        st.dataframe(stats, use_container_width=True, hide_index=True)

    st.info(
        "A smaller standard deviation and P90–P10 spread indicate a more "
        "uniform predicted temperature field. These are descriptive statistics "
        "of synthetic normalized PINN predictions, not physical temperature "
        "measurements or a real turbine safety assessment."
    )

    export = pd.DataFrame({
        "X": xx.ravel(),
        "Y": yy.ravel(),
        "Time": np.full(xx.size, time_value),
        "Normalized_Temperature": values,
    })
    st.download_button(
        "Download temperature distribution (CSV)",
        data=export.to_csv(index=False).encode("utf-8"),
        file_name="aerotwin_thermal_uniformity.csv",
        mime="text/csv",
    )
