import streamlit as st
import numpy as np
import pandas as pd
import json
import torch
from datetime import datetime


def generate_simulation_report(model, device, resolution=50, time_value=0.5):

    model.eval()

    x = np.linspace(0, 1, resolution)
    y = np.linspace(0, 1, resolution)

    xx, yy = np.meshgrid(x, y)

    points = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        np.full(xx.size, time_value)
    ]).astype(np.float32)

    tensor = torch.tensor(
        points,
        dtype=torch.float32,
        device=device
    )

    with torch.no_grad():
        predictions = model(tensor).detach().cpu().numpy().reshape(-1)

    temperatures = predictions.reshape(resolution, resolution)

    hottest_index = np.argmax(temperatures)
    coolest_index = np.argmin(temperatures)

    hottest_position = np.unravel_index(
        hottest_index,
        temperatures.shape
    )

    coolest_position = np.unravel_index(
        coolest_index,
        temperatures.shape
    )

    report = {
        "Project": "AeroTwin - 3D Thermal Digital Twin",
        "Generated At": datetime.now().isoformat(timespec="seconds"),
        "Simulation Time": float(time_value),
        "Grid Resolution": int(resolution),
        "Maximum Normalized Temperature": float(np.max(temperatures)),
        "Minimum Normalized Temperature": float(np.min(temperatures)),
        "Average Normalized Temperature": float(np.mean(temperatures)),
        "Temperature Standard Deviation": float(np.std(temperatures)),
        "Temperature Range": float(np.ptp(temperatures)),
        "Hottest Location": {
            "X": float(x[hottest_position[1]]),
            "Y": float(y[hottest_position[0]])
        },
        "Coolest Location": {
            "X": float(x[coolest_position[1]]),
            "Y": float(y[coolest_position[0]])
        },
        "Data Type": "Synthetic normalized PINN prediction"
    }

    dataframe = pd.DataFrame({
        "X Coordinate": points[:, 0],
        "Y Coordinate": points[:, 1],
        "Simulation Time": points[:, 2],
        "Normalized Temperature": predictions
    })

    return report, dataframe, temperatures


def render_simulation_report(model, device):

    st.divider()
    st.header("Thermal Simulation Report Generator")

    st.write(
        "Generate and export a summary of the PINN thermal simulation."
    )

    col1, col2 = st.columns(2)

    with col1:
        resolution = st.slider(
            "Report grid resolution",
            20,
            100,
            50,
            step=10,
            key="report_resolution"
        )

    with col2:
        time_value = st.slider(
            "Report simulation time",
            0.0,
            1.0,
            0.5,
            step=0.05,
            key="report_time"
        )

    if st.button("Generate Thermal Report", type="primary"):

        with st.spinner("Generating simulation report..."):

            report, dataframe, temperatures = generate_simulation_report(
                model,
                device,
                resolution,
                time_value
            )

        st.session_state["aerotwin_report"] = report
        st.session_state["aerotwin_report_data"] = dataframe

    if "aerotwin_report" not in st.session_state:
        st.info("Select the simulation settings and generate a report.")
        return

    report = st.session_state["aerotwin_report"]
    dataframe = st.session_state["aerotwin_report_data"]

    st.subheader("Simulation Summary")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Maximum Temperature",
        f"{report['Maximum Normalized Temperature']:.5f}"
    )

    c2.metric(
        "Minimum Temperature",
        f"{report['Minimum Normalized Temperature']:.5f}"
    )

    c3.metric(
        "Average Temperature",
        f"{report['Average Normalized Temperature']:.5f}"
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Temperature Range",
        f"{report['Temperature Range']:.5f}"
    )

    c2.metric(
        "Standard Deviation",
        f"{report['Temperature Standard Deviation']:.5f}"
    )

    st.subheader("Temperature Distribution")

    st.write(
        "Hottest location:",
        report["Hottest Location"]
    )

    st.write(
        "Coolest location:",
        report["Coolest Location"]
    )

    st.subheader("Simulation Data Preview")

    st.dataframe(
        dataframe.head(20),
        use_container_width=True
    )

    st.download_button(
        "Download CSV Data",
        dataframe.to_csv(index=False).encode("utf-8"),
        file_name="aerotwin_simulation_data.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download JSON Report",
        json.dumps(report, indent=4),
        file_name="aerotwin_simulation_report.json",
        mime="application/json"
    )

    st.caption(
        "Report values represent synthetic normalized PINN predictions, "
        "not measured turbine temperatures."
    )