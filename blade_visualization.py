"""Advanced Plotly visualization for AeroTwin's illustrative turbine blade."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go


def create_advanced_blade_figure(
    geometry: dict,
    temperature: np.ndarray,
    show_lower: bool = True,
    show_wireframe: bool = False,
    thickness_exaggeration: float = 2.5,
    height: int = 820,
) -> go.Figure:
    """Create a detailed 3-D thermal blade view.

    Thickness exaggeration is visual only. The underlying geometry and PINN
    coordinates are not modified.
    """
    required = (
        "x_upper", "y_upper", "z_upper",
        "x_lower", "y_lower", "z_lower",
    )
    missing = [key for key in required if key not in geometry]
    if missing:
        raise KeyError(f"Blade geometry is missing required keys: {missing}")

    temperature = np.asarray(temperature, dtype=float)
    if temperature.shape != np.asarray(geometry["x_upper"]).shape:
        raise ValueError("Temperature array must match the blade surface grid.")

    scale = float(thickness_exaggeration)
    if scale <= 0:
        raise ValueError("Thickness exaggeration must be greater than zero.")

    zu = np.asarray(geometry["z_upper"], dtype=float) * scale
    zl = np.asarray(geometry["z_lower"], dtype=float) * scale
    x_min = float(min(np.nanmin(geometry["x_upper"]), np.nanmin(geometry["x_lower"])))
    x_max = float(max(np.nanmax(geometry["x_upper"]), np.nanmax(geometry["x_lower"])))
    y_min = float(min(np.nanmin(geometry["y_upper"]), np.nanmin(geometry["y_lower"])))
    y_max = float(max(np.nanmax(geometry["y_upper"]), np.nanmax(geometry["y_lower"])))
    z_min = float(min(np.nanmin(zu), np.nanmin(zl)))
    z_max = float(max(np.nanmax(zu), np.nanmax(zl)))
    t_min = float(np.nanmin(temperature))
    t_max = float(np.nanmax(temperature))
        
    lighting = dict(
        ambient=0.65,
        diffuse=0.85,
        specular=0.12,
        roughness=0.85,
        fresnel=0.05,
    )

          

    light_position = dict(x=120, y=180, z=250)
    fig = go.Figure()

    fig.add_trace(go.Surface(
        x=geometry["x_upper"],
        y=geometry["y_upper"],
        z=zu,
        surfacecolor=temperature,
        colorscale="Turbo",
        cmin=t_min,
        cmax=t_max if t_max > t_min else t_min + 1e-9,
        colorbar=dict(
            title=dict(text="Normalized<br>temperature"),
            thickness=17,
            len=0.72,
            x=1.02,
        ),
        name="Upper blade skin",
        lighting=lighting,
        lightposition=light_position,
        hovertemplate=(
            "Chordwise X: %{x:.4f} m<br>"
            "Spanwise Y: %{y:.4f} m<br>"
            "Displayed thickness Z: %{z:.4f} m<br>"
            "Normalized temperature: %{surfacecolor:.5f}"
            "<extra>Upper blade skin</extra>"
        ),
        contours=dict(
            z=dict(show=False),
        ),
    ))

    if show_lower:
        fig.add_trace(go.Surface(
            x=geometry["x_lower"],
            y=geometry["y_lower"],
            z=zl,
            surfacecolor=temperature,
            colorscale="Turbo",
            cmin=t_min,
            cmax=t_max if t_max > t_min else t_min + 1e-9,
            showscale=False,
            name="Lower blade skin",
            opacity=0.98,
            lighting=lighting,
            lightposition=light_position,
            hovertemplate=(
                "Chordwise X: %{x:.4f} m<br>"
                "Spanwise Y: %{y:.4f} m<br>"
                "Displayed thickness Z: %{z:.4f} m<br>"
                "Normalized temperature: %{surfacecolor:.5f}"
                "<extra>Lower blade skin</extra>"
            ),
        ))

    # Trace the leading and trailing edges to make the blade silhouette clearer.
    for edge_name, x_key, y_key, z_key in (
        ("Leading edge", "x_upper", "y_upper", "z_upper"),
        ("Trailing edge", "x_upper", "y_upper", "z_upper"),
    ):
        edge_index = 0 if edge_name == "Leading edge" else -1
        fig.add_trace(go.Scatter3d(
            x=np.asarray(geometry[x_key])[:, edge_index],
            y=np.asarray(geometry[y_key])[:, edge_index],
            z=np.asarray(geometry[z_key])[:, edge_index] * scale,
            mode="lines",
            name=edge_name,
            line=dict(color="#e7f4ff", width=5),
            hoverinfo="skip",
            showlegend=True,
        ))

    # Root and tip outlines help communicate the airfoil cross-section.
    for section_index, section_name in ((0, "Root profile"), (-1, "Tip profile")):
        x_line = np.concatenate([
            np.asarray(geometry["x_upper"])[section_index, :],
            np.asarray(geometry["x_lower"])[section_index, ::-1],
            np.asarray(geometry["x_upper"])[section_index, :1],
        ])
        y_line = np.concatenate([
            np.asarray(geometry["y_upper"])[section_index, :],
            np.asarray(geometry["y_lower"])[section_index, ::-1],
            np.asarray(geometry["y_upper"])[section_index, :1],
        ])
        z_line = np.concatenate([
            zu[section_index, :],
            zl[section_index, ::-1],
            zu[section_index, :1],
        ])
        fig.add_trace(go.Scatter3d(
            x=x_line,
            y=y_line,
            z=z_line,
            mode="lines",
            name=section_name,
            line=dict(color="#d7e9f7", width=3),
            hoverinfo="skip",
        ))

    if show_wireframe:
        fig.add_trace(go.Surface(
            x=geometry["x_upper"],
            y=geometry["y_upper"],
            z=zu,
            surfacecolor=np.zeros_like(temperature),
            colorscale=[[0, "#eaf6ff"], [1, "#eaf6ff"]],
            showscale=False,
            opacity=0.10,
            name="Surface mesh",
            hoverinfo="skip",
            contours=dict(
                x=dict(show=True, color="#d9efff", width=1, highlight=False),
                y=dict(show=True, color="#d9efff", width=1, highlight=False),
            ),
        ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(
            text="AeroTwin | 3D thermal blade inspection",
            x=0.04,
            xanchor="left",
            font=dict(size=20),
        ),
        scene=dict(
            xaxis=dict(
                title="Chordwise X (m)",
                range=[x_min - 0.04, x_max + 0.04],
                showbackground=False,
                gridcolor="rgba(150,180,205,0.20)",
                zerolinecolor="rgba(180,205,225,0.30)",
            ),
            yaxis=dict(
                title="Spanwise Y (m)",
                range=[y_min - 0.04, y_max + 0.04],
                showbackground=False,
                gridcolor="rgba(150,180,205,0.20)",
                zerolinecolor="rgba(180,205,225,0.30)",
            ),
            zaxis=dict(
                title=f"Displayed thickness Z (×{scale:g})",
                range=[z_min - 0.025, z_max + 0.025],
                showbackground=False,
                gridcolor="rgba(150,180,205,0.20)",
                zerolinecolor="rgba(180,205,225,0.30)",
            ),
            aspectmode="manual",
            aspectratio=dict(x=1.25, y=2.7, z=0.85),
            camera=dict(
                eye=dict(x=1.65, y=1.75, z=1.35),
                center=dict(x=0, y=0, z=0),
                up=dict(x=0, y=0, z=1),
                projection=dict(type="perspective"),
            ),
            bgcolor="rgba(8,20,38,0.0)",
        ),
        height=height,
        margin=dict(l=0, r=35, t=65, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.02,
            bgcolor="rgba(8,20,38,0.55)",
        ),
        uirevision="aerotwin-blade-camera",
    )
    return fig
