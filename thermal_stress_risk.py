"""Qualitative thermal-gradient risk screening for the AeroTwin prototype."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch


def render_thermal_stress_risk(model, device: str) -> None:
    st.title("Thermal Stress Risk Screening")
    st.caption(
        "Qualitative screening based on spatial temperature gradients in the PINN field. "
        "This is not a physical stress or fatigue calculation."
    )

    left, right = st.columns(2)
    with left:
        resolution = st.slider("Grid resolution", 25, 100, 60, 5, key="stress_grid_resolution")
    with right:
        time_value = st.slider("Simulation time", 0.0, 1.0, 0.25, 0.02, key="stress_time_value")

    axis = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, time_value, dtype=np.float32)))
    with torch.no_grad():
        temperature = model(torch.as_tensor(points, dtype=torch.float32, device=device))
        field = temperature.detach().cpu().numpy().reshape(resolution, resolution)

    # Relative gradient magnitude is used because the project field is normalized
    # and does not contain calibrated physical temperatures or material properties.
    dy, dx = np.gradient(field, axis[1] - axis[0], axis[1] - axis[0])
    gradient = np.sqrt(dx ** 2 + dy ** 2)
    peak = float(np.max(gradient))
    relative_gradient = gradient / peak if peak > 1e-12 else np.zeros_like(gradient)

    st.subheader("Relative thermal-gradient screening")
    st.write(
        "Higher values indicate locations where the predicted temperature changes more sharply "
        "across the blade surface. These locations may deserve closer engineering review."
    )
    threshold = st.slider(
        "High-risk screening threshold", 0.10, 1.00, 0.70, 0.05,
        help="A user-defined threshold on the relative gradient scale (0 to 1).",
    )
    medium_threshold = threshold * 0.5
    high_mask = relative_gradient >= threshold
    medium_mask = (relative_gradient >= medium_threshold) & ~high_mask
    low_mask = relative_gradient < medium_threshold

    high_pct = float(np.mean(high_mask) * 100.0)
    medium_pct = float(np.mean(medium_mask) * 100.0)
    low_pct = float(np.mean(low_mask) * 100.0)
    peak_index = np.unravel_index(int(np.argmax(relative_gradient)), relative_gradient.shape)
    peak_x = float(axis[peak_index[1]])
    peak_y = float(axis[peak_index[0]])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("High screening area", f"{high_pct:.1f}%")
    c2.metric("Medium screening area", f"{medium_pct:.1f}%")
    c3.metric("Low screening area", f"{low_pct:.1f}%")
    c4.metric("Peak gradient location", f"({peak_x:.2f}, {peak_y:.2f})")

    risk_map = np.zeros_like(relative_gradient, dtype=np.int8)
    risk_map[medium_mask] = 1
    risk_map[high_mask] = 2
    fig = go.Figure(go.Heatmap(
        x=axis, y=axis, z=risk_map,
        zmin=0, zmax=2,
        colorscale=[[0.0, "#16a34a"], [0.49, "#16a34a"],
                    [0.50, "#f59e0b"], [0.74, "#f59e0b"],
                    [0.75, "#dc2626"], [1.0, "#dc2626"]],
        colorbar={"title": "Screening level", "tickvals": [0, 1, 2],
                  "ticktext": ["Low", "Medium", "High"]},
    ))
    fig.add_trace(go.Scatter(
        x=[peak_x], y=[peak_y], mode="markers",
        marker={"symbol": "x", "size": 14, "color": "white", "line": {"width": 2}},
        name="Peak gradient",
    ))
    fig.update_layout(
        title=f"Thermal-gradient screening map at t={time_value:.2f}",
        xaxis_title="Normalized chord coordinate x",
        yaxis_title="Normalized span coordinate y",
        height=480, template="plotly_dark",
    )
    st.plotly_chart(fig, use_container_width=True)

    summary = pd.DataFrame({
        "Screening level": ["Low", "Medium", "High"],
        "Area (%)": [low_pct, medium_pct, high_pct],
        "Grid points": [int(np.sum(low_mask)), int(np.sum(medium_mask)), int(np.sum(high_mask))],
    })
    st.subheader("Screening summary")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    export = pd.DataFrame({
        "x": xx.ravel(), "y": yy.ravel(),
        "time": np.full(xx.size, time_value),
        "predicted_normalized_temperature": field.ravel(),
        "relative_gradient": relative_gradient.ravel(),
        "screening_level": np.select([high_mask.ravel(), medium_mask.ravel()], ["High", "Medium"], default="Low"),
    })
    st.download_button(
        "Download screening data (CSV)",
        data=export.to_csv(index=False).encode("utf-8"),
        file_name="aerotwin_thermal_stress_risk_screening.csv",
        mime="text/csv",
    )
    st.warning(
        "Research-only indicator: the model uses normalized synthetic temperature data. "
        "Actual thermal stress requires calibrated temperature units, blade geometry, material "
        "properties, constraints, and a validated thermo-mechanical model."
    )
