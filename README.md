# AeroTwin | 3D Thermal Digital Twin

Streamlit dashboard for an academic Physics-Informed Neural Network (PINN) prototype. It predicts a **synthetic, normalized 2-D transient heat field** and maps that field onto an illustrative 3-D turbine-like blade surface.

## Project files

- `app.py` — Streamlit dashboard, 3-D blade visualization, point prediction, 2-D field, error map, physics audit and metrics.
- `turbine_geometry.py` — parametric tapered/twisted NACA-0012-inspired illustrative blade geometry.
- `pinn.py` — PyTorch PINN and automatic-differentiation heat-equation residual.
- `data.py` — synthetic observations, analytical solution and sampling utilities.
- `train.py` — model training, evaluation and artifact saving.
- `requirements.txt` — Python dependencies.

## Run on Windows (VS Code / PowerShell)

Open the terminal in the folder containing `app.py`, then run these commands:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, run this once in the same terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Train the model (only if you do not already have a Version 2 checkpoint)

```powershell
python train.py --epochs 1000 --collocation 512
```

Training creates the `artifacts` folder containing:

- `aerotwin_pinn.pt` — trained model checkpoint
- `metrics.json` — evaluation metrics
- `training_history.json` — training loss history

Keep this `artifacts` folder alongside `app.py`. The dashboard requires a Version 2 checkpoint and metrics file.

### Start the dashboard

```powershell
streamlit run app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`.

## Fix for `ModuleNotFoundError: No module named 'plotly'`

This means the packages were not installed in the Python environment running Streamlit. Activate `.venv` in the VS Code terminal and run:

```powershell
python -m pip install -r requirements.txt
```

Then start Streamlit again:

```powershell
python -m streamlit run app.py
```

## GitHub upload

From the project folder, check whether the repository remote is already configured:

```powershell
git remote -v
```

If it is already your AeroTwin repository, commit and push the changes:

```powershell
git add .
git commit -m "Upgrade AeroTwin 3D thermal digital twin dashboard"
git push
```

If no remote is configured, create an empty GitHub repository first, then connect it using the repository URL shown by GitHub:

```powershell
git init
git add .
git commit -m "Initial AeroTwin 3D thermal digital twin"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

For a deployable Streamlit app, include the `artifacts` folder in the repository after training. Do not upload `.venv`, `.env`, or `.streamlit/secrets.toml`.

## Streamlit Community Cloud deployment

1. Push the project to GitHub, including `requirements.txt` and the trained `artifacts` folder.
2. Open Streamlit Community Cloud and choose **Create app**.
3. Select the AeroTwin GitHub repository, branch `main`, and main file path `app.py` (or `AeroTwin_3D_Final/app.py` if the repository contains the enclosing folder).
4. Deploy. Streamlit installs dependencies from `requirements.txt`.

## Scientific scope and limitations

This is **not** a validated 3-D turbine CFD or conjugate heat-transfer solver. The blade is a parametric visualization, not actual turbine CAD. The PINN solves a synthetic normalized 2-D heat equation and maps the output onto the illustrative blade surface. It does not use measured turbine sensor data, real material properties, validated operating boundary conditions, or experimental/CFD validation. Do not present its outputs as real turbine temperatures or as validated for aerospace design or operational decisions.
