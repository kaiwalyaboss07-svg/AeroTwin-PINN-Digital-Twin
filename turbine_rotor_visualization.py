"""Performance-optimized rotating turbine rotor visualization."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

from turbine_geometry import build_blade_surface, map_temperature_to_blade


def _rotor_coordinates(geometry: dict, angle: float, hub_radius: float, thickness_scale: float):
    ca, sa = np.cos(angle), np.sin(angle)

    def transform(x_key: str, y_key: str, z_key: str):
        x = np.asarray(geometry[x_key], dtype=np.float32)
        radial = hub_radius + np.asarray(geometry[y_key], dtype=np.float32)
        thickness = np.asarray(geometry[z_key], dtype=np.float32) * thickness_scale
        return x, radial * ca - thickness * sa, radial * sa + thickness * ca

    return (
        transform("x_upper", "y_upper", "z_upper"),
        transform("x_lower", "y_lower", "z_lower"),
    )


def _cylinder_x(radius: float, x_start: float, x_end: float, count: int = 28):
    theta = np.linspace(0.0, 2.0 * np.pi, count, dtype=np.float32)
    x = np.linspace(x_start, x_end, 7, dtype=np.float32)
    tt, xx = np.meshgrid(theta, x)
    return xx, radius * np.cos(tt), radius * np.sin(tt)


def _camera_orbit_frames(frame_count: int, eye_x: float, orbit_radius: float, eye_z: float):
    """Create lightweight camera-only frames; geometry is never re-uploaded."""
    frames = []
    for i in range(frame_count):
        angle = 2.0 * np.pi * i / frame_count
        camera = dict(
            eye=dict(
                x=eye_x,
                y=orbit_radius * np.cos(angle),
                z=eye_z + orbit_radius * np.sin(angle),
            ),
            up=dict(x=0, y=0, z=1),
            projection=dict(type="perspective"),
        )
        frames.append(go.Frame(
            name=str(i),
            layout={"scene": {"camera": camera}},
        ))
    return frames


def render_turbine_rotor(model, device: str) -> None:
    st.markdown("### Turbine rotor assembly")
    st.caption(
        "Optimized multi-blade rotor visualization. Rotation uses lightweight "
        "camera frames so the 3D surfaces are not recalculated on every frame."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        blade_count = st.select_slider(
            "Number of rotor blades", options=[5, 6, 7, 8],
            value=6, key="rotor_blade_count"
        )
    with c2:
        time_value = st.slider(
            "Thermal simulation time", 0.0, 1.0, 0.20, 0.02,
            key="rotor_thermal_time"
        )
    with c3:
        rotation_speed = st.slider(
            "Rotation speed", 30, 360, 120, 10,
            key="rotor_rpm"
        )

    with st.expander("Rotor geometry settings", expanded=False):
        g1, g2 = st.columns(2)
        with g1:
            hub_radius = st.slider(
                "Hub radius (illustrative m)", 0.08, 0.20, 0.12, 0.01,
                key="rotor_hub_radius"
            )
        with g2:
            blade_span = st.slider(
                "Blade radial span (illustrative m)", 0.25, 0.65, 0.42, 0.01,
                key="rotor_blade_span"
            )

    # Lower mesh resolution substantially reduces browser GPU and memory load.
    geometry = build_blade_surface(
        chord_points=44,
        span_points=30,
        root_chord_m=0.16,
        tip_chord_ratio=0.48,
        span_m=blade_span,
        root_twist_deg=28.0,
        tip_twist_deg=5.0,
        sweep_m=0.025,
    )

    # One batched PINN inference for the whole blade temperature field.
    temperature = map_temperature_to_blade(model, geometry, time_value, device)
    t_min = float(np.min(temperature))
    t_max = float(np.max(temperature))
    cmax = t_max if t_max > t_min else t_min + 1e-8

    traces = []
    thickness_scale = 2.0

    for blade_index in range(blade_count):
        angle = 2.0 * np.pi * blade_index / blade_count
        upper, lower = _rotor_coordinates(geometry, angle, hub_radius, thickness_scale)

        traces.append(go.Surface(
            x=upper[0], y=upper[1], z=upper[2],
            surfacecolor=temperature,
            colorscale="Turbo", cmin=t_min, cmax=cmax,
            showscale=(blade_index == 0),
            colorbar=dict(
                title=dict(text="Normalized<br>temperature"),
                thickness=14, len=0.62, x=1.02,
            ) if blade_index == 0 else None,
            name=f"Blade {blade_index + 1}",
            lighting=dict(ambient=0.62, diffuse=0.82, specular=0.12, roughness=0.82),
            hovertemplate="Normalized T: %{surfacecolor:.4f}<extra>Blade</extra>",
        ))
        traces.append(go.Surface(
            x=lower[0], y=lower[1], z=lower[2],
            surfacecolor=temperature,
            colorscale="Turbo", cmin=t_min, cmax=cmax,
            showscale=False,
            name=f"Blade {blade_index + 1} underside",
            lighting=dict(ambient=0.62, diffuse=0.82, specular=0.12, roughness=0.82),
            hovertemplate="Normalized T: %{surfacecolor:.4f}<extra>Blade underside</extra>",
        ))

    hx, hy, hz = _cylinder_x(hub_radius, -0.10, 0.10)
    traces.append(go.Surface(
        x=hx, y=hy, z=hz,
        colorscale=[[0, "#596575"], [0.5, "#c5ced8"], [1, "#596575"]],
        showscale=False, name="Rotor hub",
        lighting=dict(ambient=0.65, diffuse=0.8, specular=0.18, roughness=0.65),
        hovertemplate="Rotor hub<extra></extra>",
    ))
    sx, sy, sz = _cylinder_x(hub_radius * 0.42, -0.34, 0.34)
    traces.append(go.Surface(
        x=sx, y=sy, z=sz,
        colorscale=[[0, "#394554"], [0.5, "#aeb9c6"], [1, "#293442"]],
        showscale=False, name="Drive shaft",
        lighting=dict(ambient=0.65, diffuse=0.8, specular=0.18, roughness=0.65),
        hovertemplate="Drive shaft<extra></extra>",
    ))

    fig = go.Figure(data=traces)

    # Camera-only animation: avoids rebuilding and transferring every blade mesh
    # on each animation frame, which was the main source of lag.
    frame_count = 36
    fig.frames = _camera_orbit_frames(
        frame_count=frame_count,
        eye_x=1.55,
        orbit_radius=2.1,
        eye_z=1.15,
    )

    interval_ms = max(35, int(60000 / max(rotation_speed, 1) / frame_count))
    fig.update_layout(
        title="AeroTwin | Multi-blade turbine rotor",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=680,
        margin=dict(l=0, r=35, t=65, b=15),
        scene=dict(
            xaxis_title="Rotor axis X (m)",
            yaxis_title="Radial Y (m)",
            zaxis_title="Radial Z (m)",
            aspectmode="data",
            camera=dict(
                eye=dict(x=1.55, y=2.1, z=1.15),
                up=dict(x=0, y=0, z=1),
                projection=dict(type="perspective"),
            ),
            bgcolor="rgba(8,20,38,0.0)",
        ),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.02, y=1.02,
            buttons=[
                dict(
                    label="▶ Rotate",
                    method="animate",
                    args=[None, {
                        "frame": {"duration": interval_ms, "redraw": False},
                        "transition": {"duration": 0},
                        "fromcurrent": True,
                        "mode": "immediate",
                    }],
                ),
                dict(
                    label="Ⅱ Pause",
                    method="animate",
                    args=[[None], {
                        "frame": {"duration": 0, "redraw": False},
                        "transition": {"duration": 0},
                        "mode": "immediate",
                    }],
                ),
            ],
        )],
        sliders=[dict(
            active=0,
            x=0.20, y=1.02, len=0.75,
            currentvalue={"prefix": "Rotation frame: "},
            steps=[
                dict(
                    label=str(i + 1),
                    method="animate",
                    args=[[str(i)], {
                        "frame": {"duration": 0, "redraw": False},
                        "transition": {"duration": 0},
                        "mode": "immediate",
                    }],
                )
                for i in range(frame_count)
            ],
        )],
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displaylogo": False,
            "scrollZoom": True,
            "responsive": True,
        },
    )

    a, b, c = st.columns(3)
    a.metric("Rotor blades", blade_count)
    b.metric("Rotation setting", f"{rotation_speed} RPM")
    c.metric("Normalized temperature range", f"{t_min:.3f} – {t_max:.3f}")

    st.info(
        "For smoother playback, the rotor mesh is kept static and the camera "
        "orbits around the shaft. This creates a rotating-view effect rather "
        "than physically spinning the blade geometry. Temperature remains "
        "mapped from the synthetic 2D PINN field."
    )
