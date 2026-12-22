"""AeroTwin 3D thermal digital-twin prototype dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from data import analytical_temperature
from pinn import PINN, heat_equation_residual
from train import train
from turbine_geometry import build_blade_surface, map_temperature_to_blade
from thermal_monitoring import render_thermal_monitoring
from thermal_anomaly import render_thermal_anomaly_detection
from ui_theme import apply_aerotwin_theme, render_aerotwin_header
from model_validation import render_model_validation
from thermal_profile_analysis import render_thermal_profile_analysis

def render_professional_footer():
    st.markdown("""
    <div style="
        margin-top: 50px;
        padding: 30px;
        text-align: center;
        background: linear-gradient(135deg, #10243a, #075985);
        border-radius: 15px;
        border: 1px solid #164e63;
    ">
        <h3 style="color: #ffffff; margin-bottom: 10px;">
            ✈ AeroTwin
        </h3>
        <p style="color: #bae6fd; font-size: 14px;">
            Physics-Informed Neural Network Based Thermal Digital Twin
        </p>
        <p style="color: #67e8f9; font-size: 12px;">
            AEROSPACE ENGINEERING |
            PINN TECHNOLOGY |
            THERMAL SIMULATION
        </p>
        <p style="color: #94a3b8; font-size: 11px;">
            © 2026 AeroTwin. Research Prototype.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.set_page_config(
    page_title="AeroTwin | 3D Thermal Digital Twin",
    page_icon="✈️",
    layout="wide",
)
apply_aerotwin_theme()
render_aerotwin_header()

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "aerotwin_pinn.pt"
METRICS_PATH = ARTIFACTS / "metrics.json"
HISTORY_PATH = ARTIFACTS / "training_history.json"


st.caption(
    "Physics-Informed Neural Network prototype • 2-D transient heat equation "
    "mapped onto an illustrative 3-D blade geometry"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

with st.sidebar:
    st.header("Model controls")
    epochs = st.slider("Training epochs", 200, 3000, 1000, 100)
    collocation = st.slider("Physics collocation points per epoch", 128, 1600, 512, 64)
    st.write(f"Compute device: **{device.upper()}**")
    st.info(
        "Training uses synthetic normalized 2-D heat-equation data. "
        "The 3-D blade is a parametric visualization, not real turbine CAD."
    )
    train_clicked = st.button("Train / retrain PINN", type="primary", width="stretch")

if train_clicked:
    with st.spinner("Training PINN and estimating thermal diffusivity..."):
        _, result = train(epochs=epochs, n_collocation=collocation)
    st.success(f"Training finished. Estimated alpha: {result['estimated_alpha']:.5f}")
    st.rerun()

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.warning("No trained Version 2 model was found. Train the model from the sidebar first.")
    st.stop()

try:
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
except TypeError:
    checkpoint = torch.load(MODEL_PATH, map_location=device)

if checkpoint.get("model_version") != 2:
    st.error(
        "This dashboard requires the Version 2 checkpoint. Run training once "
        "with this package to create a compatible model."
    )
    st.stop()

model = PINN(
    hidden_dim=checkpoint.get("hidden_dim", 64),
    hidden_layers=checkpoint.get("hidden_layers", 4),
).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
history = json.loads(HISTORY_PATH.read_text(encoding="utf-8")) if HISTORY_PATH.exists() else []

# Header KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Estimated diffusivity α", f"{model.alpha.item():.5f}")
k2.metric("Holdout RMSE", f"{metrics.get('holdout_rmse', float('nan')):.5f}")
k3.metric("PDE residual RMSE", f"{metrics.get('pde_residual_rmse', float('nan')):.5f}")
k4.metric("Compute device", str(metrics.get("device_used", device)).upper())

st.divider()
st.header("1. 3D blade thermal visualization")

with st.expander("Blade geometry settings", expanded=True):
    g1, g2, g3 = st.columns(3)
    with g1:
        root_chord = st.slider("Root chord (illustrative metres)", 0.10, 0.30, 0.18, 0.01)
        span_m = st.slider("Blade span (illustrative metres)", 0.25, 0.80, 0.50, 0.05)
    with g2:
        taper = st.slider("Tip / root chord ratio", 0.30, 0.90, 0.55, 0.05)
        sweep = st.slider("Sweep (illustrative metres)", 0.00, 0.10, 0.035, 0.005)
    with g3:
        root_twist = st.slider("Root twist (degrees)", 0.0, 50.0, 32.0, 1.0)
        tip_twist = st.slider("Tip twist (degrees)", -5.0, 25.0, 4.0, 1.0)

tcol, rcol = st.columns([1, 2])
with tcol:
    time_value = st.slider("Normalized simulation time", 0.0, 1.0, 0.20, 0.02)
    resolution = st.slider("Geometry resolution", 25, 100, 60, 5)
    show_lower = st.checkbox("Show lower blade surface", value=True)
    st.caption("Temperature is dimensionless and mapped from normalized chord/span coordinates.")
with rcol:
    st.markdown(
        "**How to read this view:** color represents the PINN-predicted normalized "
        "temperature. Rotate, zoom and hover over the 3-D surface to inspect it."
    )

geometry = build_blade_surface(
    chord_points=resolution,
    span_points=max(20, int(resolution * 0.65)),
    root_chord_m=root_chord,
    tip_chord_ratio=taper,
    span_m=span_m,
    root_twist_deg=root_twist,
    tip_twist_deg=tip_twist,
    sweep_m=sweep,
)
temperature = map_temperature_to_blade(model, geometry, time_value, device)

fig3d = go.Figure()
fig3d.add_trace(go.Surface(
    x=geometry["x_upper"],
    y=geometry["y_upper"],
    z=geometry["z_upper"],
    surfacecolor=temperature,
    colorscale="Inferno",
    colorbar={"title": "Normalized T"},
    name="Upper surface",
    customdata=temperature,
    hovertemplate=(
        "x=%{x:.3f} m<br>span=%{y:.3f} m<br>z=%{z:.3f} m"
        "<br>Normalized T=%{surfacecolor:.4f}<extra>Upper skin</extra>"
    ),
))
if show_lower:
    fig3d.add_trace(go.Surface(
        x=geometry["x_lower"],
        y=geometry["y_lower"],
        z=geometry["z_lower"],
        surfacecolor=temperature,
        colorscale="Inferno",
        showscale=False,
        opacity=0.92,
        name="Lower surface",
        hovertemplate=(
            "x=%{x:.3f} m<br>span=%{y:.3f} m<br>z=%{z:.3f} m"
            "<br>Normalized T=%{surfacecolor:.4f}<extra>Lower skin</extra>"
        ),
    ))
fig3d.update_layout(
    title=f"PINN temperature mapped onto parametric blade | t = {time_value:.2f}",
    scene={
        "xaxis_title": "Chordwise x (m)",
        "yaxis_title": "Spanwise y (m)",
        "zaxis_title": "Thickness z (m)",
        "aspectmode": "data",
        "camera": {"eye": {"x": 1.7, "y": 1.6, "z": 1.25}},
    },
    height=700,
    margin={"l": 0, "r": 0, "t": 55, "b": 0},
)
st.plotly_chart(fig3d, width="stretch")

# Geometry and field summary
s1, s2, s3 = st.columns(3)
s1.metric("Maximum mapped normalized T", f"{float(np.max(temperature)):.4f}")
s2.metric("Minimum mapped normalized T", f"{float(np.min(temperature)):.4f}")
s3.metric("Blade span", f"{span_m:.2f} m")
st.caption(
    "Geometry note: this is an illustrative tapered/twisted NACA-0012-inspired "
    "blade surface. It is not an actual turbine blade CAD model."
)

st.divider()
st.header("2. 2D PINN field and point prediction")
c1, c2 = st.columns([1, 2])
with c1:
    px = st.slider("Chord coordinate x", 0.0, 1.0, 0.50, 0.01)
    py = st.slider("Span coordinate y", 0.0, 1.0, 0.50, 0.01)
    pt = st.slider("Point prediction time", 0.0, 1.0, float(time_value), 0.01)
    point = np.array([[px, py, pt]], dtype=np.float32)
    with torch.no_grad():
        pred = model(torch.tensor(point, dtype=torch.float32, device=device)).item()
    exact = float(analytical_temperature(point)[0, 0])
    st.metric("PINN predicted normalized T", f"{pred:.5f}")
    st.metric("Synthetic analytical T", f"{exact:.5f}")
    st.metric("Absolute difference", f"{abs(pred-exact):.5f}")

with c2:
    axis = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack([
        xx.ravel(), yy.ravel(), np.full(xx.size, time_value, dtype=np.float32)
    ])
    with torch.no_grad():
        field = model(torch.tensor(points, dtype=torch.float32, device=device)).cpu().numpy()
    field = field.reshape(resolution, resolution)
    exact_field = analytical_temperature(points).reshape(resolution, resolution)
    field_fig = go.Figure(go.Heatmap(
        x=axis, y=axis, z=field, colorscale="Inferno",
        colorbar={"title": "Normalized T"},
    ))
    field_fig.update_layout(
        title=f"Underlying 2-D PINN field at t={time_value:.2f}",
        xaxis_title="Normalized chord x",
        yaxis_title="Normalized span y",
        height=450,
        yaxis={"scaleanchor": "x", "scaleratio": 1},
    )
    st.plotly_chart(field_fig, width="stretch")

st.divider()
st.header("3. Scientific validation")
error_field = np.abs(field - exact_field)
v1, v2 = st.columns(2)
with v1:
    st.plotly_chart(go.Figure(go.Heatmap(
        x=axis, y=axis, z=field, colorscale="Inferno",
        colorbar={"title": "T"},
    )).update_layout(
        title="PINN prediction", xaxis_title="x", yaxis_title="y", height=380
    ), width="stretch")
with v2:
    st.plotly_chart(go.Figure(go.Heatmap(
        x=axis, y=axis, z=error_field, colorscale="Viridis",
        colorbar={"title": "Absolute error"},
    )).update_layout(
        title="Absolute error vs synthetic solution",
        xaxis_title="x", yaxis_title="y", height=380
    ), width="stretch")

st.header("4. Physics audit")
audit_points = torch.rand(500, 3, dtype=torch.float32, device=device)
residual = heat_equation_residual(model, audit_points)
pde_rmse = torch.sqrt(torch.mean(residual.detach() ** 2)).item()

boundary_axis = torch.rand(300, 1, device=device)
boundary_time = torch.rand(300, 1, device=device)
boundary_points = torch.cat([
    torch.cat([torch.zeros_like(boundary_axis), boundary_axis, boundary_time], 1),
    torch.cat([torch.ones_like(boundary_axis), boundary_axis, boundary_time], 1),
    torch.cat([boundary_axis, torch.zeros_like(boundary_axis), boundary_time], 1),
    torch.cat([boundary_axis, torch.ones_like(boundary_axis), boundary_time], 1),
], 0)
initial_points = torch.cat([
    torch.rand(400, 2, device=device), torch.zeros(400, 1, device=device)
], 1)
with torch.no_grad():
    boundary_rmse = torch.sqrt(torch.mean(model(boundary_points) ** 2)).item()
    initial_target = torch.sin(torch.pi * initial_points[:, 0:1]) * torch.sin(
        torch.pi * initial_points[:, 1:2]
    )
    initial_rmse = torch.sqrt(
        torch.mean((model(initial_points) - initial_target) ** 2)
    ).item()

a1, a2, a3 = st.columns(3)
a1.metric("PDE residual RMSE", f"{pde_rmse:.6f}")
a2.metric("Boundary RMSE", f"{boundary_rmse:.8f}")
a3.metric("Initial-condition RMSE", f"{initial_rmse:.8f}")
st.caption("Lower residual/error values generally indicate better equation consistency.")

st.header("5. Training metrics")
st.dataframe(pd.DataFrame([metrics]), width="stretch", hide_index=True)

if history:
    hist = pd.DataFrame(history)
    st.header("6. Training convergence")
    loss_chart = go.Figure()
    for key, label in [
        ("total_loss", "Total loss"),
        ("pde_loss", "PDE loss"),
        ("data_loss", "Data loss"),
    ]:
        if key in hist:
            loss_chart.add_trace(go.Scatter(
                x=hist["epoch"], y=hist[key], mode="lines", name=label
            ))
    loss_chart.update_layout(
        xaxis_title="Epoch", yaxis_title="Loss",
        yaxis_type="log", height=380,
    )
    st.plotly_chart(loss_chart, width="stretch")

    alpha_chart = go.Figure(go.Scatter(
        x=hist["epoch"], y=hist["alpha"],
        mode="lines+markers", name="Estimated alpha",
    ))
    alpha_chart.add_hline(
        y=0.12, line_dash="dash",
        annotation_text="Synthetic reference alpha",
    )
    alpha_chart.update_layout(
        xaxis_title="Epoch", yaxis_title="Estimated diffusivity alpha",
        height=330,
    )
    st.plotly_chart(alpha_chart, width="stretch")

st.warning(
    "Research limitation: this 3-D view maps the existing synthetic 2-D heat-equation "
    "PINN field onto an illustrative parametric blade. It is not a 3-D CFD or conjugate "
    "heat-transfer simulation, does not use measured turbine sensor data or actual CAD, "
    "and is not validated for aerospace design or operational decisions. A real turbine "
    "digital twin requires geometry, material properties, boundary conditions, measured "
    "data and validation against trusted CFD/experimental results."
)

st.download_button(
    "Download current evaluation metrics (JSON)",
    data=json.dumps(metrics, indent=2),
    file_name="aerotwin_metrics.json",
    mime="application/json",
)
render_thermal_monitoring(model, device)
render_thermal_anomaly_detection(model, device)

# ============================================================
# ADVANCED THERMAL ANALYTICS DATA PREPARATION
# ============================================================

# Reuse the existing PINN field calculated earlier
x = axis
y = axis
z = field

# Ensure temperature field has correct dimensions
z = np.asarray(z, dtype=np.float32).reshape(
    resolution,
    resolution
)

# Generate coordinate grids
xx, yy = np.meshgrid(x, y)

# Calculate thermal performance metrics
thermal_max = float(np.max(z))
thermal_min = float(np.min(z))
thermal_average = float(np.mean(z))
thermal_std = float(np.std(z))

# Identify maximum temperature location
thermal_hotspot_index = np.unravel_index(
    np.argmax(z),
    z.shape
)

thermal_hotspot_x = float(x[thermal_hotspot_index[1]])
thermal_hotspot_y = float(y[thermal_hotspot_index[0]])

# ============================================================
# ADVANCED THERMAL ANALYTICS MODULE
# ============================================================

st.divider()

st.header("🔥 Advanced Thermal Analytics")

st.caption(
    "Real-time analysis of PINN predicted temperature fields, "
    "thermal hotspots and spatial temperature variations."
)

# ------------------------------------------------------------
# 1. THERMAL STATISTICS
# ------------------------------------------------------------

st.subheader("Thermal Performance Overview")

max_temp = float(np.max(z))
min_temp = float(np.min(z))
avg_temp = float(np.mean(z))
std_temp = float(np.std(z))

hot_y_idx, hot_x_idx = np.unravel_index(
    np.argmax(z), z.shape
)

hotspot_x = float(x[hot_x_idx])
hotspot_y = float(y[hot_y_idx])

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Maximum Temperature",
    f"{max_temp:.5f}"
)

m2.metric(
    "Minimum Temperature",
    f"{min_temp:.5f}"
)

m3.metric(
    "Average Temperature",
    f"{avg_temp:.5f}"
)

m4.metric(
    "Temperature Variation",
    f"{std_temp:.5f}"
)

# ------------------------------------------------------------
# 2. HOTSPOT DETECTION
# ------------------------------------------------------------

st.divider()

st.subheader("📍 Automatic Hotspot Detection")

threshold = st.slider(
    "Thermal Warning Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.75,
    step=0.05,
    help="User-defined threshold in normalized temperature units."
)

hotspot_mask = z >= threshold

hotspot_count = int(np.sum(hotspot_mask))

total_points = int(z.size)

hotspot_percentage = (
    hotspot_count / total_points
) * 100

h1, h2, h3 = st.columns(3)

h1.metric(
    "Hotspot Coordinates",
    f"({hotspot_x:.2f}, {hotspot_y:.2f})"
)

h2.metric(
    "High Temperature Points",
    hotspot_count
)

h3.metric(
    "Affected Area",
    f"{hotspot_percentage:.2f}%"
)

if max_temp >= threshold:

    st.error(
        "Thermal Alert: Predicted temperature exceeds "
        "the configured warning threshold."
    )

else:

    st.success(
        "Thermal Status: Maximum predicted temperature "
        "is below the configured threshold."
    )

# ------------------------------------------------------------
# 3. HOTSPOT VISUALIZATION
# ------------------------------------------------------------

st.subheader("Thermal Hotspot Distribution")

hotspot_fig = go.Figure()

hotspot_fig.add_trace(
    go.Heatmap(
        x=x,
        y=y,
        z=z,
        colorscale="Inferno",
        colorbar=dict(title="Normalized T")
    )
)

hotspot_fig.add_trace(
    go.Scatter(
        x=[hotspot_x],
        y=[hotspot_y],
        mode="markers",
        marker=dict(
            symbol="x",
            size=16,
            color="cyan",
            line=dict(width=3)
        ),
        name="Maximum Temperature Location"
    )
)

hotspot_fig.update_layout(
    title="Automatic Thermal Hotspot Mapping",
    xaxis_title="X Coordinate",
    yaxis_title="Y Coordinate",
    height=480,
    template="plotly_dark",
    margin=dict(l=20, r=20, t=60, b=20)
)

st.plotly_chart(
    hotspot_fig,
    use_container_width=True
)

# ------------------------------------------------------------
# 4. TEMPERATURE CROSS-SECTION ANALYSIS
# ------------------------------------------------------------

st.divider()

st.subheader("📈 Temperature Cross-Section Analysis")

section_y = st.slider(
    "Select Y Coordinate",
    min_value=0.0,
    max_value=1.0,
    value=0.50,
    step=0.01,
    key="thermal_section_y"
)

section_idx = int(
    np.argmin(np.abs(y - section_y))
)

section_values = z[section_idx, :]

cross_section_fig = go.Figure()

cross_section_fig.add_trace(
    go.Scatter(
        x=x,
        y=section_values,
        mode="lines+markers",
        name="Temperature Profile",
        line=dict(
            width=3,
            color="#22D3EE"
        ),
        marker=dict(size=5)
    )
)

cross_section_fig.add_hline(
    y=threshold,
    line_dash="dash",
    line_color="red",
    annotation_text="Warning Threshold"
)

cross_section_fig.update_layout(
    title=f"Temperature Profile at Y = {section_y:.2f}",
    xaxis_title="X Coordinate",
    yaxis_title="Normalized Temperature",
    template="plotly_dark",
    height=400
)

st.plotly_chart(
    cross_section_fig,
    use_container_width=True
)

# ------------------------------------------------------------
# 5. TIME-BASED THERMAL COMPARISON
# ------------------------------------------------------------

st.divider()

st.subheader("⏱️ Thermal Evolution Comparison")

comparison_time = st.slider(
    "Select Reference Time",
    min_value=0.0,
    max_value=1.0,
    value=round(max(0.0, time_value - 0.20), 2),
    step=0.02,
    key="comparison_time"
)

comparison_grid = np.column_stack([
    xx.ravel(),
    yy.ravel(),
    np.full(xx.size, comparison_time)
]).astype(np.float32)

with torch.no_grad():

    comparison_z = model(
        torch.tensor(
            comparison_grid,
            device=device
        )
    ).cpu().numpy().reshape(
        resolution,
        resolution
    )

temperature_difference = z - comparison_z

difference_fig = go.Figure(
    data=[
        go.Heatmap(
            x=x,
            y=y,
            z=temperature_difference,
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(
                title="Temperature Difference"
            )
        )
    ]
)

difference_fig.update_layout(
    title=(
        f"Thermal Difference: "
        f"t={time_value:.2f} vs t={comparison_time:.2f}"
    ),
    xaxis_title="X Coordinate",
    yaxis_title="Y Coordinate",
    template="plotly_dark",
    height=450
)

st.plotly_chart(
    difference_fig,
    use_container_width=True
)

# ------------------------------------------------------------
# 6. THERMAL DATA EXPORT
# ------------------------------------------------------------

st.divider()

st.subheader("📥 Thermal Data Export")

thermal_dataframe = pd.DataFrame({
    "X_Coordinate": xx.ravel(),
    "Y_Coordinate": yy.ravel(),
    "Time": np.full(xx.size, time_value),
    "Normalized_Temperature": z.ravel()
})

st.dataframe(
    thermal_dataframe.head(10),
    use_container_width=True,
    hide_index=True
)

csv_data = thermal_dataframe.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Complete Thermal Dataset",
    data=csv_data,
    file_name="aerotwin_thermal_analysis.csv",
    mime="text/csv",
    use_container_width=True
)

# ------------------------------------------------------------
# 7. THERMAL ANALYSIS SUMMARY
# ------------------------------------------------------------

st.divider()

st.subheader("📋 Thermal Analysis Report")

report_data = {
    "Parameter": [
        "Simulation Time",
        "Maximum Temperature",
        "Minimum Temperature",
        "Average Temperature",
        "Temperature Standard Deviation",
        "Hotspot X Coordinate",
        "Hotspot Y Coordinate",
        "Warning Threshold",
        "High Temperature Points",
        "Affected Area Percentage"
    ],

    "Value": [
        f"{time_value:.3f}",
        f"{max_temp:.6f}",
        f"{min_temp:.6f}",
        f"{avg_temp:.6f}",
        f"{std_temp:.6f}",
        f"{hotspot_x:.3f}",
        f"{hotspot_y:.3f}",
        f"{threshold:.3f}",
        str(hotspot_count),
        f"{hotspot_percentage:.2f}%"
    ]
}

report_dataframe = pd.DataFrame(report_data)

st.dataframe(
    report_dataframe,
    use_container_width=True,
    hide_index=True
)

st.success(
    "Advanced thermal analysis completed successfully."
)

# ============================================================
# END OF ADVANCED THERMAL ANALYTICS MODULE
# ============================================================
render_professional_footer()
render_model_validation(model, device)
render_thermal_profile_analysis(model, device)