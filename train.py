"""Train and evaluate the AeroTwin PINN.

Example:
    python train.py --epochs 1000 --collocation 512

The default problem is a synthetic normalized 2-D heat equation. Results must
not be represented as real turbine or aerospace validation.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from data import (
    TRUE_ALPHA, analytical_temperature, make_training_data,
    sample_collocation, sample_boundary, sample_initial,
)
from pinn import PINN, heat_equation_residual


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate(model: PINN, device: str, seed: int = 1234) -> dict:
    """Evaluate data fit, PDE residual, and exact hard constraints."""
    rng = np.random.default_rng(seed)
    test_np = rng.uniform(0.0, 1.0, size=(1500, 3)).astype(np.float32)
    test_tensor = torch.tensor(test_np, dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        prediction = model(test_tensor).cpu().numpy()
    reference = analytical_temperature(test_np)
    error = prediction - reference

    # Derivative-based metrics must run with autograd enabled.
    audit_points = torch.rand(600, 3, dtype=torch.float32, device=device)
    residual = heat_equation_residual(model, audit_points)
    pde_rmse = torch.sqrt(torch.mean(residual.detach() ** 2)).item()

    boundary = sample_boundary(400, device)
    initial = sample_initial(400, device)
    with torch.no_grad():
        boundary_rmse = torch.sqrt(torch.mean(model(boundary) ** 2)).item()
        x, y = initial[:, 0:1], initial[:, 1:2]
        initial_target = torch.sin(math.pi * x) * torch.sin(math.pi * y)
        initial_rmse = torch.sqrt(torch.mean((model(initial) - initial_target) ** 2)).item()

    return {
        "holdout_rmse": float(np.sqrt(np.mean(error ** 2))),
        "holdout_mae": float(np.mean(np.abs(error))),
        "pde_residual_rmse": float(pde_rmse),
        "boundary_rmse": float(boundary_rmse),
        "initial_condition_rmse": float(initial_rmse),
        "estimated_alpha": float(model.alpha.detach().cpu()),
        "synthetic_reference_alpha": float(TRUE_ALPHA),
        "alpha_relative_error_percent": float(
            abs(model.alpha.detach().cpu().item() - TRUE_ALPHA) / TRUE_ALPHA * 100.0
        ),
        "holdout_samples": int(len(test_np)),
    }


def train(epochs: int = 1000, n_collocation: int = 512,
          learning_rate: float = 1e-3, seed: int = 42,
          output_dir: str = "artifacts", n_sensors: int = 500,
          print_every: int = 50):
    if epochs < 1 or n_collocation < 32 or learning_rate <= 0:
        raise ValueError("Use epochs >= 1, collocation >= 32 and learning_rate > 0.")

    _set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PINN(hidden_dim=64, hidden_layers=4, initial_alpha=0.08).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(40, epochs // 20),
        min_lr=1e-5,
    )
    sensor_xyt, sensor_temp = make_training_data(
        n_sensors=n_sensors, noise=0.002, seed=seed, device=device
    )

    history: list[dict] = []
    start = time.time()
    log_interval = max(1, min(print_every, epochs // 20 or 1))

    for epoch in range(1, epochs + 1):
        model.train()
        collocation = sample_collocation(n_collocation, device)
        residual = heat_equation_residual(model, collocation)
        loss_pde = torch.mean(residual ** 2)
        loss_data = torch.mean((model(sensor_xyt) - sensor_temp) ** 2)

        # Boundary and initial constraints are hard-coded into model.forward().
        # This objective therefore focuses on PDE consistency and observations.
        loss = loss_pde + 25.0 * loss_data

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
        optimizer.step()
        scheduler.step(float(loss.detach().cpu()))

        if epoch == 1 or epoch % log_interval == 0 or epoch == epochs:
            record = {
                "epoch": epoch,
                "total_loss": float(loss.detach().cpu()),
                "pde_loss": float(loss_pde.detach().cpu()),
                "data_loss": float(loss_data.detach().cpu()),
                "alpha": float(model.alpha.detach().cpu()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(record)
            print(
                f"Epoch {epoch:5d}/{epochs} | total={record['total_loss']:.6f} "
                f"| PDE={record['pde_loss']:.6f} | data={record['data_loss']:.6f} "
                f"| alpha={record['alpha']:.5f}",
                flush=True,
            )

    elapsed = time.time() - start
    metrics = _evaluate(model, device, seed + 1000)
    metrics.update({
        "epochs": int(epochs),
        "collocation_points_per_epoch": int(n_collocation),
        "training_sensors": int(n_sensors),
        "device_used": device,
        "training_seconds": round(elapsed, 2),
        "model_version": 2,
        "problem_type": "synthetic_2d_transient_heat_equation",
    })

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_version": 2,
        "model_state_dict": model.state_dict(),
        "alpha": float(model.alpha.detach().cpu()),
        "hidden_dim": 64,
        "hidden_layers": 4,
        "epochs": int(epochs),
        "device_used": device,
    }
    torch.save(checkpoint, output / "aerotwin_pinn.pt")
    (output / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print("\nTraining complete.")
    print(json.dumps(metrics, indent=2))
    return model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the AeroTwin PINN.")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--collocation", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sensors", type=int, default=500)
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    train(
        epochs=args.epochs,
        n_collocation=args.collocation,
        learning_rate=args.lr,
        seed=args.seed,
        output_dir=args.output,
        n_sensors=args.sensors,
    )
