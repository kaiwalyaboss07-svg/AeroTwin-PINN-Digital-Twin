"""AeroTwin dashboard with separate workspaces for every analysis module."""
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
from ui_theme import apply_aerotwin_theme
from model_validation import render_model_validation
from thermal_profile_analysis import render_thermal_profile_analysis
from blade_visualization import create_advanced_blade_figure
from thermal_gradient_analysis import render_thermal_gradient_analysis
from simulation_report import render_simulation_report
from thermal_sensitivity import render_thermal_sensitivity
from thermal_cross_section import render_thermal_cross_section
from inference_performance import render_inference_performance
from training_experiment_history import record_training_experiment, render_training_experiment_history
from boundary_condition_analysis import render_boundary_condition_analysis
from thermal_hotspot_tracking import render_thermal_hotspot_tracking
from thermal_uniformity_analysis import render_thermal_uniformity_analysis
from thermal_isotherm_analysis import render_thermal_isotherm_analysis


st.set_page_config(page_title="AeroTwin | 3D Thermal Digital Twin", page_icon="✈️", layout="wide")
apply_aerotwin_theme()
ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "aerotwin_pinn.pt"
METRICS_PATH = ARTIFACTS / "metrics.json"
HISTORY_PATH = ARTIFACTS / "training_history.json"
device = "cuda" if torch.cuda.is_available() else "cpu"

with st.sidebar:
    st.markdown("## ✈️ AeroTwin")
    st.caption("Physics-informed thermal digital twin")
    page = st.radio("NAVIGATION", [
        "3D Digital Twin", "2D PINN Field & Prediction", "Scientific Validation",
        "Physics Audit", "Training Analytics", "Advanced Thermal Analytics",
        "Thermal Monitoring", "Anomaly Detection", "Model Validation",
        "Thermal Profile Analysis", "Model Training", "Training Experiment History", "Boundary Condition Analysis", "Hotspot Tracking", "Thermal Uniformity Analysis", "Thermal Isotherm Analysis"
    ], index=0)
    st.divider()
    st.caption(f"Compute device: **{device.upper()}**")
    st.caption("Synthetic normalized heat-equation model • Illustrative blade geometry")

if page == "Model Training":
    st.title("Model Training")
    epochs = st.slider("Training epochs", 200, 3000, 1000, 100)
    collocation = st.slider("Physics collocation points per epoch", 128, 1600, 512, 64)
    if st.button("Train / retrain PINN", type="primary", use_container_width=True):
        with st.spinner("Training PINN and estimating thermal diffusivity..."):
            _, result = train(epochs=epochs, n_collocation=collocation)
            record_training_experiment(
                epochs=epochs,
                collocation_points=collocation,
                result=result,
                metrics_path=METRICS_PATH,
            )
        st.success(f"Training finished. Estimated alpha: {result['estimated_alpha']:.5f}")
        st.rerun()
    st.stop()

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.title("AeroTwin")
    st.warning("No trained Version 2 model was found. Open Model Training from the sidebar.")
    st.stop()
try:
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
except TypeError:
    checkpoint = torch.load(MODEL_PATH, map_location=device)
if checkpoint.get("model_version") != 2:
    st.error("This dashboard requires a Version 2 checkpoint. Retrain the model.")
    st.stop()
model = PINN(hidden_dim=checkpoint.get("hidden_dim", 64), hidden_layers=checkpoint.get("hidden_layers", 4)).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
history = json.loads(HISTORY_PATH.read_text(encoding="utf-8")) if HISTORY_PATH.exists() else []

if page == "3D Digital Twin":
    st.title("AeroTwin | 3D Thermal Digital Twin")
    st.caption(
        "Interactive blade visualization • Drag to rotate, "
        "scroll to zoom, hover to inspect."
    )

    with st.expander("Blade geometry settings", expanded=True):
        g1, g2, g3 = st.columns(3)

        with g1:
            root_chord = st.slider(
                "Root chord (illustrative metres)", 0.10, 0.30, 0.18, 0.01
            )
            span_m = st.slider(
                "Blade span (illustrative metres)", 0.25, 0.80, 0.50, 0.05
            )

        with g2:
            taper = st.slider("Tip / root chord ratio", 0.30, 0.90, 0.55, 0.05)
            sweep = st.slider("Sweep (illustrative metres)", 0.00, 0.10, 0.035, 0.005)

        with g3:
            root_twist = st.slider("Root twist (degrees)", 0.0, 50.0, 32.0, 1.0)
            tip_twist = st.slider("Tip twist (degrees)", -5.0, 25.0, 4.0, 1.0)

    tcol, rcol = st.columns([1, 2])

    with tcol:
        time_value = st.slider(
            "Normalized simulation time", 0.0, 1.0, 0.20, 0.02
        )
        resolution = st.slider("Geometry resolution", 25, 100, 60, 5)

        show_lower = st.checkbox(
            "Show lower blade surface", value=True
        )

        show_wireframe = st.checkbox(
            "Show blade wireframe", value=False
        )

        st.caption(
            "Temperature is dimensionless and mapped from "
            "normalized chord/span coordinates."
        )

    with rcol:
        st.markdown(
            "**How to read this view:** color represents the PINN-predicted "
            "normalized temperature. Rotate, zoom and hover over the "
            "3-D surface to inspect it."
        )

    geometry = build_blade_surface(
        chord_points=max(70, resolution),
        span_points=max(45, int(resolution * 0.75)),
        root_chord_m=root_chord,
        tip_chord_ratio=taper,
        span_m=span_m,
        root_twist_deg=root_twist,
        tip_twist_deg=tip_twist,
        sweep_m=sweep,
    )

    temperature = map_temperature_to_blade(
        model, geometry, time_value, device
    )

    fig3d = create_advanced_blade_figure(
        geometry=geometry,
        temperature=temperature,
        show_lower=show_lower,
        show_wireframe=show_wireframe,
        thickness_exaggeration=2.5,
        height=820,
    )

    st.plotly_chart(
        fig3d,
        use_container_width=True,
        config={
            "displaylogo": False,
            "scrollZoom": True,
        },
    )

    # Geometry and field summary
    s1, s2, s3 = st.columns(3)

    s1.metric(
        "Maximum mapped normalized T",
        f"{float(np.max(temperature)):.4f}"
    )
    s2.metric(
        "Minimum mapped normalized T",
        f"{float(np.min(temperature)):.4f}"
    )
    s3.metric("Blade span", f"{span_m:.2f} m")

    st.caption(
        "Geometry note: this is an illustrative tapered/twisted "
        "NACA-0012-inspired blade surface. It is not an actual "
        "turbine blade CAD model."
    )

elif page == "2D PINN Field & Prediction":
    st.title("2D PINN Field and Point Prediction")
    st.divider()
    st.header("2. 2D PINN field and point prediction")

    c1, c2 = st.columns([1, 2])

    with c1:
        px = st.slider("Chord coordinate x", 0.0, 1.0, 0.50, 0.01)
        py = st.slider("Span coordinate y", 0.0, 1.0, 0.50, 0.01)
        pt = st.slider(
    "Point prediction time",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.01
    )

        point = np.array([[px, py, pt]], dtype=np.float32)

        with torch.no_grad():
            pred = model(
                torch.tensor(point, dtype=torch.float32, device=device)
            ).item()

        exact = float(analytical_temperature(point)[0, 0])

        st.metric("PINN predicted normalized T", f"{pred:.5f}")
        st.metric("Synthetic analytical T", f"{exact:.5f}")
        st.metric("Absolute difference", f"{abs(pred-exact):.5f}")

    with c2:
        resolution = 100
        axis = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
       
        xx, yy = np.meshgrid(axis, axis)

        points = np.column_stack([
            xx.ravel(),
            yy.ravel(),
            np.full(xx.size, pt, dtype=np.float32)
        ])

        with torch.no_grad():
            field = model(
                torch.tensor(points, dtype=torch.float32, device=device)
            ).cpu().numpy()

        field = field.reshape(resolution, resolution)
        exact_field = analytical_temperature(points).reshape(
            resolution, resolution
        )

        field_fig = go.Figure(go.Heatmap(
            x=axis,
            y=axis,
            z=field,
            colorscale="Inferno",
            colorbar={"title": "Normalized T"},
        ))

        field_fig.update_layout(
            title=f"Underlying 2-D PINN field at t={pt:.2f}",
            xaxis_title="Normalized chord x",
            yaxis_title="Normalized span y",
            height=450,
            yaxis={"scaleanchor": "x", "scaleratio": 1},
        )

        st.plotly_chart(field_fig, width="stretch")
    st.title("Scientific Validation")
    resolution = st.slider("Validation grid resolution", 25, 100, 60, 5)
    time_value = st.slider("Simulation time", 0.0, 1.0, 0.20, 0.02)
    axis = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, time_value, dtype=np.float32)])
    with torch.no_grad():
        field = model(torch.tensor(points, dtype=torch.float32, device=device)).cpu().numpy().reshape(resolution, resolution)
    exact_field = analytical_temperature(points).reshape(resolution, resolution)
    error_field = np.abs(field - exact_field)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(go.Figure(go.Heatmap(x=axis, y=axis, z=field, colorscale="Turbo")).update_layout(title="PINN prediction", template="plotly_dark", height=420), use_container_width=True)
    with c2:
        st.plotly_chart(go.Figure(go.Heatmap(x=axis, y=axis, z=error_field, colorscale="Viridis")).update_layout(title="Absolute error vs synthetic solution", template="plotly_dark", height=420), use_container_width=True)
    st.metric("Mean absolute error", f"{float(np.mean(error_field)):.6f}")
    st.metric("Root mean square error", f"{float(np.sqrt(np.mean(error_field ** 2))):.6f}")
elif page == "Physics Audit":
    st.title("Physics Audit")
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

elif page == "Training Analytics":
    st.title("Training Analytics")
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

    st.download_button(
        "Download current evaluation metrics (JSON)",
        data=json.dumps(metrics, indent=2),
        file_name="aerotwin_metrics.json",
        mime="application/json",
    )

elif page == "Advanced Thermal Analytics":
    st.title("Advanced Thermal Analytics")
    resolution = st.slider("Analysis grid resolution", 25, 100, 60, 5)
    time_value = st.slider("Analysis simulation time", 0.0, 1.0, 0.20, 0.02)
    axis = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, time_value, dtype=np.float32)])
    with torch.no_grad():
        field = model(torch.tensor(points, dtype=torch.float32, device=device)).cpu().numpy().reshape(resolution, resolution)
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
elif page == "Thermal Monitoring":
    st.title("Thermal Monitoring")
    render_thermal_monitoring(model, device)
elif page == "Anomaly Detection":
    st.title("Thermal Anomaly Detection")
    render_thermal_anomaly_detection(model, device)
elif page == "Model Validation":
    st.title("Model Validation")
    render_model_validation(model, device)
elif page == "Thermal Profile Analysis":
    st.title("Thermal Profile Analysis")
    render_thermal_profile_analysis(model, device)
    render_simulation_report(model, device)

    render_thermal_gradient_analysis(model, device)
    render_thermal_sensitivity(model, device)
    render_thermal_cross_section(model, device)
    render_inference_performance(model, device)
    

elif page == "Training Experiment History":
    st.title("Training Experiment History")
    render_training_experiment_history()

elif page == "Boundary Condition Analysis":
    st.title("Boundary Condition Analysis")
    render_boundary_condition_analysis(model, device)

elif page == "Hotspot Tracking":
    st.title("Thermal Hotspot Tracking")
    render_thermal_hotspot_tracking(model, device)

elif page == "Thermal Uniformity Analysis":
    st.title("Thermal Uniformity Analysis")
    render_thermal_uniformity_analysis(model, device)

elif page == "Thermal Isotherm Analysis":
    st.title("Thermal Isotherm Analysis")
    render_thermal_isotherm_analysis(model, device)


st.divider()
st.caption("AeroTwin is a research prototype: synthetic 2-D PINN predictions mapped onto illustrative NACA-0012-inspired blade geometry. Not 3-D CFD, measured turbine data, or validated for operational decisions.")

st.markdown(
    """
    <div style="margin-top:28px;padding:18px;text-align:center;
                border-top:1px solid rgba(100,180,220,.25);">
      <strong style="color:#7dd3fc;">✈ AeroTwin</strong>
      <div style="font-size:12px;color:#94a3b8;">
        Physics-Informed Neural Network Based Thermal Digital Twin · Research Prototype · © 2026
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
