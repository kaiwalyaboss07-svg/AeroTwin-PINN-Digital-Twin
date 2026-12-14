# AeroTwin 3D Thermal Digital Twin — Integrated Final Package

## What this version adds

This package upgrades the Version 2 PINN dashboard with an interactive 3-D
parametric turbine-like blade visualization. The existing 2-D PINN temperature
field is queried at normalized chord/span coordinates and mapped onto the
blade's upper and lower surfaces.

### Files

- `app.py` — Streamlit dashboard with interactive 3-D blade, point prediction,
  2-D field, error map, physics audit, training metrics and convergence plots.
- `turbine_geometry.py` — tapered/twisted NACA-0012-inspired illustrative blade.
- `pinn.py` — PINN architecture and heat-equation residual.
- `data.py` — synthetic data and analytical reference solution.
- `train.py` — model training, evaluation, checkpoint and metrics.
- `requirements.txt` — Python dependencies.

## Important scientific scope

This is **not** a real 3-D turbine CFD or conjugate heat-transfer solver.
The blade is a parametric visualization, not an actual turbine CAD model.
The 2-D synthetic heat-equation PINN field is mapped onto its surface for
demonstration. No measured turbine sensor data, actual turbine material
properties, validated operating boundary conditions, or experimental
validation are included.

Do not claim the displayed values are real turbine temperatures or that the
model is validated for aerospace design or operational decisions.

## Windows setup

Open PowerShell in the extracted project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked in the current PowerShell window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Training

If you already have a Version 2 checkpoint from the previous package, keep
your `artifacts` folder and do not retrain just to see the new 3-D view.

If no compatible Version 2 checkpoint exists, train once:

```powershell
python train.py --epochs 1000 --collocation 512
```

This creates:

- `artifacts/aerotwin_pinn.pt`
- `artifacts/metrics.json`
- `artifacts/training_history.json`

## Run dashboard

```powershell
streamlit run app.py
```

Open `http://localhost:8501`.

## How to use the 3-D blade view

- Rotate: click and drag.
- Zoom: use the mouse wheel or trackpad.
- Inspect: hover over the surface.
- Change normalized time to see the mapped temperature field evolve.
- Adjust root chord, span, taper, sweep and twist to explore the illustrative
  geometry.

The geometry parameters are visualization controls, not measured turbine
design specifications.
