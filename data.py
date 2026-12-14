"""Synthetic data and sampling utilities for AeroTwin's 2-D heat demo."""
from __future__ import annotations

import math
import numpy as np
import torch

TRUE_ALPHA = 0.12


def analytical_temperature(xyt, alpha: float = TRUE_ALPHA):
    """Exact synthetic solution: sin(pi*x)sin(pi*y)exp(-2*pi^2*alpha*t).

    Accepts a NumPy array shaped [N, 3]. Coordinates are normalized to [0, 1].
    """
    values = np.asarray(xyt, dtype=np.float32)
    x, y, t = values[:, 0:1], values[:, 1:2], values[:, 2:3]
    return (
        np.sin(math.pi * x) * np.sin(math.pi * y)
        * np.exp(-2.0 * math.pi**2 * alpha * t)
    ).astype(np.float32)


def make_training_data(n_sensors: int = 500, noise: float = 0.002,
                       seed: int = 42, device: str = "cpu"):
    """Create reproducible synthetic sensor observations."""
    if n_sensors < 10:
        raise ValueError("n_sensors must be at least 10.")
    rng = np.random.default_rng(seed)
    xyt = rng.uniform(0.0, 1.0, size=(n_sensors, 3)).astype(np.float32)
    temperature = analytical_temperature(xyt)
    if noise > 0:
        temperature += rng.normal(0.0, noise, size=temperature.shape).astype(np.float32)
    return (
        torch.tensor(xyt, dtype=torch.float32, device=device),
        torch.tensor(temperature, dtype=torch.float32, device=device),
    )


def sample_collocation(n_points: int = 512, device: str = "cpu"):
    """Uniform interior samples used to enforce the PDE."""
    return torch.rand(n_points, 3, dtype=torch.float32, device=device)


def sample_boundary(n_points: int = 400, device: str = "cpu"):
    """Sample all four spatial boundaries at random times."""
    n = max(1, n_points // 4)
    y1, t1 = torch.rand(n, 1, device=device), torch.rand(n, 1, device=device)
    y2, t2 = torch.rand(n, 1, device=device), torch.rand(n, 1, device=device)
    x3, t3 = torch.rand(n, 1, device=device), torch.rand(n, 1, device=device)
    x4, t4 = torch.rand(n, 1, device=device), torch.rand(n, 1, device=device)
    return torch.cat([
        torch.cat([torch.zeros_like(y1), y1, t1], dim=1),
        torch.cat([torch.ones_like(y2), y2, t2], dim=1),
        torch.cat([x3, torch.zeros_like(x3), t3], dim=1),
        torch.cat([x4, torch.ones_like(x4), t4], dim=1),
    ], dim=0)


def sample_initial(n_points: int = 400, device: str = "cpu"):
    """Sample the t=0 initial plane."""
    xy = torch.rand(n_points, 2, dtype=torch.float32, device=device)
    t = torch.zeros(n_points, 1, dtype=torch.float32, device=device)
    return torch.cat([xy, t], dim=1)
