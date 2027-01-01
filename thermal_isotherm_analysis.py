"""Contour and threshold analysis of AeroTwin's predicted temperature field."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

def render_thermal_isotherm_analysis(model, device: str) -> None:
    st.caption("An isotherm joins points with the same predicted temperature. Explore temperature levels in the synthetic 2D PINN field.")
    c1, c2 = st.columns(2)
    with c1:
        time_value = st.slider("Simulation time", 0.0, 1.0, 0.50, 0.02, key="isotherm_time")
    with c2:
        resolution = st.slider("Grid resolution", 25, 125, 75, 10, key="isotherm_resolution")

    axis = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, time_value, dtype=np.float32)]).astype(np.float32)
    with torch.no_grad():
        field = model(torch.tensor(points, dtype=torch.float32, device=device)).detach().cpu().numpy().reshape(resolution, resolution)

    t_min, t_max = float(np.min(field)), float(np.max(field))
    t_mean = float(np.mean(field))
    if t_max <= t_min:
        st.warning("The predicted field is constant at this time, so no contour line can be drawn.")
        st.metric("Predicted normalized temperature", f"{t_mean:.5f}")
        return

    threshold = st.slider("Temperature threshold", min_value=t_min, max_value=t_max,
                          value=float(np.clip(t_mean, t_min, t_max)), key="isotherm_threshold")
    mask = field >= threshold
    count = int(np.count_nonzero(mask))
    percentage = 100.0 * count / field.size

    a, b, c = st.columns(3)
    a.metric("Minimum predicted T", f"{t_min:.5f}")
    b.metric("Maximum predicted T", f"{t_max:.5f}")
    c.metric("Grid points at/above threshold", f"{percentage:.2f}%")

    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=axis, y=axis, z=field, colorscale="Inferno",
                             colorbar={"title": "Normalized T"}))
    fig.add_trace(go.Contour(
        x=axis, y=axis, z=field,
        contours={"start": threshold, "end": threshold,
                  "size": max((t_max - t_min) / 100.0, 1e-6),
                  "coloring": "none", "showlabels": True},
        line={"width": 3, "color": "cyan"}, showscale=False, name="Isotherm"
    ))
    fig.update_layout(title=f"Isotherm at T = {threshold:.4f}, t = {time_value:.2f}",
                      xaxis_title="Normalized chord x", yaxis_title="Normalized span y",
                      height=470)
    st.plotly_chart(fig, use_container_width=True)

    mask_fig = go.Figure(go.Heatmap(
        x=axis, y=axis, z=mask.astype(int),
        zmin=0, zmax=1,
        colorscale=[[0, "#1e293b"], [1, "#f97316"]],
        showscale=False
    ))
    mask_fig.update_layout(title="Region at or above selected threshold",
                           xaxis_title="Normalized chord x",
                           yaxis_title="Normalized span y", height=380)
    st.plotly_chart(mask_fig, use_container_width=True)

    summary = pd.DataFrame([{
        "Simulation_Time": time_value,
        "Threshold": threshold,
        "Minimum_T": t_min,
        "Mean_T": t_mean,
        "Maximum_T": t_max,
        "Grid_Points_At_Or_Above_Threshold": count,
        "Total_Grid_Points": int(field.size),
        "Grid_Percentage_At_Or_Above_Threshold": percentage,
    }])
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.download_button("Download isotherm summary (CSV)",
                       summary.to_csv(index=False).encode("utf-8"),
                       "aerotwin_isotherm_analysis.csv", "text/csv")
    st.info("The percentage represents a fraction of the 2D computational grid, not measured physical blade area. Temperatures are synthetic and normalized.")
