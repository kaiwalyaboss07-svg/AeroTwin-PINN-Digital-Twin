"""Save and compare summaries of AeroTwin PINN training runs."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

EXPERIMENTS_PATH = Path(__file__).resolve().parent / "artifacts" / "training_experiments.json"


def _read_metrics(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def record_training_experiment(epochs: int, collocation_points: int,
                               result: dict | None, metrics_path: Path) -> None:
    """Append one completed training run to the experiment log."""
    metrics = _read_metrics(Path(metrics_path))
    result = result if isinstance(result, dict) else {}
    now = datetime.now().astimezone()
    record = {
        "run": now.strftime("Run %Y-%m-%d %H:%M:%S"),
        "date_time": now.isoformat(timespec="seconds"),
        "epochs": int(epochs),
        "collocation_points": int(collocation_points),
    }
    for source in (result, metrics):
        for key, value in source.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                record[key] = float(value)

    EXPERIMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        history = json.loads(EXPERIMENTS_PATH.read_text(encoding="utf-8")) if EXPERIMENTS_PATH.exists() else []
        if not isinstance(history, list):
            history = []
    except (OSError, json.JSONDecodeError):
        history = []
    history.append(record)
    EXPERIMENTS_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")


def render_training_experiment_history() -> None:
    st.caption("A record is added automatically after each successful training run.")
    if not EXPERIMENTS_PATH.exists():
        st.info("No training runs saved yet. Complete a run from Model Training first.")
        return
    try:
        records = json.loads(EXPERIMENTS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st.error("Could not read the training experiment history.")
        return
    if not isinstance(records, list) or not records:
        st.info("No training runs saved yet.")
        return

    df = pd.DataFrame(records)
    st.metric("Saved training runs", len(df))
    st.dataframe(df, use_container_width=True, hide_index=True)

    loss_columns = [c for c in ("total_loss", "data_loss", "pde_loss") if c in df.columns]
    if loss_columns:
        chosen = st.multiselect("Loss metrics to compare", loss_columns, default=loss_columns)
        if chosen:
            fig = go.Figure()
            for column in chosen:
                fig.add_trace(go.Scatter(
                    x=list(range(1, len(df) + 1)),
                    y=pd.to_numeric(df[column], errors="coerce"),
                    mode="lines+markers",
                    name=column.replace("_", " ").title(),
                ))
            fig.update_layout(title="Loss across training runs",
                              xaxis_title="Experiment number",
                              yaxis_title="Loss", yaxis_type="log", height=380)
            st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download experiment history (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="aerotwin_training_experiments.csv",
        mime="text/csv",
    )
