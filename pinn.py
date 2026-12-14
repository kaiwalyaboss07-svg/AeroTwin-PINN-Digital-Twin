"""AeroTwin PINN: 2-D transient heat-equation model.

Model equation:
    T_t = alpha * (T_xx + T_yy)

The output transform enforces the demo's exact conditions:
    T(0,y,t) = T(1,y,t) = T(x,0,t) = T(x,1,t) = 0
    T(x,y,0) = sin(pi*x) * sin(pi*y)

Coordinates and temperature are dimensionless/normalized. This is a
synthetic plate demonstration, not a validated turbine CFD model.
"""
from __future__ import annotations

import math
import torch
from torch import nn


class PINN(nn.Module):
    """Fully connected PINN with hard spatial-boundary and initial constraints."""

    def __init__(self, hidden_dim: int = 64, hidden_layers: int = 4,
                 initial_alpha: float = 0.08):
        super().__init__()
        if hidden_dim < 4:
            raise ValueError("hidden_dim must be >= 4.")
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be >= 1.")
        if initial_alpha <= 0:
            raise ValueError("initial_alpha must be positive.")

        layers: list[nn.Module] = [nn.Linear(3, hidden_dim), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.network = nn.Sequential(*layers)

        # Exponential parameterization ensures alpha stays positive.
        self.log_alpha = nn.Parameter(torch.tensor(float(initial_alpha)).log())
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)

    @property
    def alpha(self) -> torch.Tensor:
        return torch.exp(self.log_alpha)

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        if xyt.ndim != 2 or xyt.shape[1] != 3:
            raise ValueError("Input must have shape [N, 3] with columns x, y, t.")
        x, y, t = xyt[:, 0:1], xyt[:, 1:2], xyt[:, 2:3]
        boundary_factor = torch.sin(math.pi * x) * torch.sin(math.pi * y)
        raw_correction = self.network(xyt)
        # Exactly satisfies the zero spatial boundary and prescribed t=0 field.
        return boundary_factor * (1.0 + t * raw_correction)


def heat_equation_residual(model: PINN, xyt: torch.Tensor) -> torch.Tensor:
    """Return the strong-form residual T_t - alpha*(T_xx + T_yy)."""
    if xyt.ndim != 2 or xyt.shape[1] != 3:
        raise ValueError("Input must have shape [N, 3].")

    coords = xyt.detach().clone().requires_grad_(True)
    temperature = model(coords)
    first = torch.autograd.grad(
        temperature, coords, grad_outputs=torch.ones_like(temperature),
        create_graph=True,
    )[0]
    t_x, t_y, t_t = first[:, 0:1], first[:, 1:2], first[:, 2:3]

    t_xx = torch.autograd.grad(
        t_x, coords, grad_outputs=torch.ones_like(t_x), create_graph=True
    )[0][:, 0:1]
    t_yy = torch.autograd.grad(
        t_y, coords, grad_outputs=torch.ones_like(t_y), create_graph=True
    )[0][:, 1:2]
    return t_t - model.alpha * (t_xx + t_yy)


def boundary_condition_error(model: PINN, points: torch.Tensor) -> torch.Tensor:
    """Mean squared boundary temperature for externally sampled boundary points."""
    return torch.mean(model(points) ** 2)


def initial_condition_error(model: PINN, points: torch.Tensor) -> torch.Tensor:
    """Mean squared initial-condition error for points whose time is zero."""
    x, y = points[:, 0:1], points[:, 1:2]
    target = torch.sin(math.pi * x) * torch.sin(math.pi * y)
    return torch.mean((model(points) - target) ** 2)
