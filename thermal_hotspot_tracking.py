"""Track the hottest predicted grid point over simulation time."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

def render_thermal_hotspot_tracking(model, device: str) -> None:
    st.caption("Tracks the location and value of the maximum PINN-predicted normalized temperature over time.")
    c1, c2 = st.columns(2)
    with c1:
        grid_size = st.slider("Spatial grid resolution", 20, 100, 50, 10, key="hotspot_grid")
    with c2:
        time_steps = st.slider("Number of time steps", 5, 51, 21, 2, key="hotspot_times")

    axis = np.linspace(0.0, 1.0, grid_size, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    xy = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    records = []

    for t in np.linspace(0.0, 1.0, time_steps, dtype=np.float32):
        points = np.column_stack([xy, np.full(len(xy), t, dtype=np.float32)])
        with torch.no_grad():
            values = model(torch.tensor(points, dtype=torch.float32, device=device)).detach().cpu().numpy().reshape(-1)
        idx = int(np.argmax(values))
        records.append({
            "Time": float(t),
            "Hotspot_X": float(xy[idx, 0]),
            "Hotspot_Y": float(xy[idx, 1]),
            "Maximum_Normalized_Temperature": float(values[idx]),
            "Mean_Normalized_Temperature": float(np.mean(values)),
        })

    df = pd.DataFrame(records)
    start, end = df.iloc[0], df.iloc[-1]
    movement = float(np.hypot(end["Hotspot_X"] - start["Hotspot_X"], end["Hotspot_Y"] - start["Hotspot_Y"]))
    a, b, c = st.columns(3)
    a.metric("Peak predicted temperature", f"{df['Maximum_Normalized_Temperature'].max():.5f}")
    b.metric("Final hotspot position", f"({end['Hotspot_X']:.2f}, {end['Hotspot_Y']:.2f})")
    c.metric("Hotspot displacement", f"{movement:.4f}")

    path = go.Figure(go.Scatter(
        x=df["Hotspot_X"], y=df["Hotspot_Y"],
        mode="lines+markers", marker=dict(size=9, color=df["Time"], colorscale="Viridis", colorbar={"title": "Time"}),
        name="Hotspot path"
    ))
    path.update_layout(title="Hotspot location over time", xaxis_title="Normalized chord x",
                       yaxis_title="Normalized span y", xaxis=dict(range=[0, 1]),
                       yaxis=dict(range=[0, 1], scaleanchor="x", scaleratio=1), height=450)
    st.plotly_chart(path, use_container_width=True)

    temp = go.Figure(go.Scatter(
        x=df["Time"], y=df["Maximum_Normalized_Temperature"],
        mode="lines+markers", name="Maximum temperature"
    ))
    temp.update_layout(title="Maximum predicted temperature over time",
                       xaxis_title="Normalized time", yaxis_title="Normalized temperature", height=350)
    st.plotly_chart(temp, use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download hotspot tracking CSV", df.to_csv(index=False).encode("utf-8"),
                       "aerotwin_hotspot_tracking.csv", "text/csv")
    st.info("The hotspot is the grid point with the highest predicted normalized temperature at each time. This uses synthetic model predictions, not real turbine sensor data.")
