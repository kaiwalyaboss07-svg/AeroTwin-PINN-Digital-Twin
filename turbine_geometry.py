"""Parametric turbine-like blade geometry for AeroTwin visualization.

This is an illustrative, NACA-0012-inspired, tapered and twisted blade surface.
It is NOT a turbine CAD model and is NOT derived from an actual turbine drawing.
"""
from __future__ import annotations

import numpy as np


def naca0012_half_thickness(chord_fraction: np.ndarray) -> np.ndarray:
    """Return the standard NACA 0012 half-thickness ratio at chord positions."""
    x = np.clip(np.asarray(chord_fraction, dtype=float), 0.0, 1.0)
    return 5.0 * 0.12 * (
        0.2969 * np.sqrt(np.maximum(x, 1e-12))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )


def build_blade_surface(
    chord_points: int = 70,
    span_points: int = 45,
    root_chord_m: float = 0.18,
    tip_chord_ratio: float = 0.55,
    span_m: float = 0.50,
    root_twist_deg: float = 32.0,
    tip_twist_deg: float = 4.0,
    sweep_m: float = 0.035,
):
    """Build upper/lower 3-D blade skins and normalized PINN coordinates.

    Returns a dict containing x/y/z arrays for upper and lower skins, plus
    normalized chord/span coordinates for querying the existing 2-D PINN.
    """
    if chord_points < 12 or span_points < 8:
        raise ValueError("Use at least 12 chord points and 8 span points.")
    if root_chord_m <= 0 or span_m <= 0:
        raise ValueError("Root chord and span must be positive.")
    if not 0.1 <= tip_chord_ratio <= 1.0:
        raise ValueError("Tip chord ratio must be between 0.1 and 1.0.")

    chord = np.linspace(0.015, 0.985, chord_points, dtype=np.float32)
    span = np.linspace(0.0, 1.0, span_points, dtype=np.float32)
    cc, ss = np.meshgrid(chord, span)

    local_chord = root_chord_m * (1.0 - (1.0 - tip_chord_ratio) * ss)
    twist = np.deg2rad(root_twist_deg + (tip_twist_deg - root_twist_deg) * ss)

    # Chordwise coordinate centered around the quarter-chord reference.
    x_local = (cc - 0.25) * local_chord
    z_half = naca0012_half_thickness(cc) * local_chord
    y_global = ss * span_m
    sweep = sweep_m * ss

    def transform(z_local):
        # Rotate each airfoil section about the span axis (global y).
        x_rot = x_local * np.cos(twist) + z_local * np.sin(twist)
        z_rot = -x_local * np.sin(twist) + z_local * np.cos(twist)
        return x_rot + sweep, y_global, z_rot

    xu, yu, zu = transform(z_half)
    xl, yl, zl = transform(-z_half)

    return {
        "x_upper": xu, "y_upper": yu, "z_upper": zu,
        "x_lower": xl, "y_lower": yl, "z_lower": zl,
        "chord_normalized": cc,
        "span_normalized": ss,
        "chord_m": local_chord,
        "twist_deg": np.rad2deg(twist),
    }


def map_temperature_to_blade(model, geometry: dict, time_value: float, device: str):
    """Query the trained 2-D PINN at normalized chord/span coordinates."""
    import torch

    chord = geometry["chord_normalized"]
    span = geometry["span_normalized"]
    t = np.full_like(chord, float(time_value), dtype=np.float32)
    points = np.column_stack([chord.ravel(), span.ravel(), t.ravel()]).astype(np.float32)

    model.eval()
    with torch.no_grad():
        values = model(torch.tensor(points, dtype=torch.float32, device=device))
    return values.detach().cpu().numpy().reshape(chord.shape)
