"""
AeroTwin - AI-Based Thermal Anomaly Detection
Identifies abnormal temperature regions using PINN predictions.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch


def predict_temperature_field(model, device, time_value, resolution):

    x = np.linspace(0, 1, resolution)
    y = np.linspace(0, 1, resolution)

    xx, yy = np.meshgrid(x, y)

    points = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        np.full(xx.size, time_value)
    ]).astype(np.float32)

    model.eval()

    with torch.no_grad():
        predictions = model(
            torch.tensor(points, device=device)
        ).cpu().numpy().reshape(resolution, resolution)

    return x, y, xx, yy, predictions


def classify_temperature(value, threshold):

    if value >= threshold + 0.15:
        return "CRITICAL"

    elif value >= threshold + 0.05:
        return "HIGH"

    elif value >= threshold:
        return "WARNING"

    return "NORMAL"


def analyze_thermal_anomalies(field, xx, yy, threshold):

    rows, columns = np.where(field >= threshold)

    records = []

    for row, column in zip(rows, columns):

        temperature = float(field[row, column])

        records.append({
            "X Coordinate": float(xx[row, column]),
            "Y Coordinate": float(yy[row, column]),
            "Temperature": temperature,
            "Risk Level": classify_temperature(
                temperature, threshold
            )
        })

    return pd.DataFrame(records)


def render_thermal_anomaly_detection(model, device):

    st.divider()

    st.header("8. AI-Based Thermal Anomaly Detection")

    st.write(
        "Identify unusual thermal regions using the "
        "temperature field predicted by the PINN model."
    )

    # User controls

    control1, control2, control3 = st.columns(3)

    with control1:
        simulation_time = st.slider(
            "Anomaly simulation time",
            0.0, 1.0, 0.20, 0.05,
            key="anomaly_time"
        )

    with control2:
        threshold = st.slider(
            "Temperature alert threshold",
            0.0, 1.0, 0.45, 0.01,
            key="anomaly_threshold"
        )

    with control3:
        resolution = st.slider(
            "Detection resolution",
            20, 100, 60, 10,
            key="anomaly_resolution"
        )

    # Generate prediction field

    with st.spinner("Analyzing thermal distribution..."):

        x, y, xx, yy, field = predict_temperature_field(
            model,
            device,
            simulation_time,
            resolution
        )

    # Detect anomalous regions

    anomalies = analyze_thermal_anomalies(
        field, xx, yy, threshold
    )

    total_points = field.size
    anomaly_count = len(anomalies)

    anomaly_percentage = (
        anomaly_count / total_points
    ) * 100

    maximum_temperature = float(np.max(field))
    average_temperature = float(np.mean(field))

    # Performance indicators

    st.subheader("Anomaly Detection Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Maximum Temperature",
        f"{maximum_temperature:.4f}"
    )

    c2.metric(
        "Average Temperature",
        f"{average_temperature:.4f}"
    )

    c3.metric(
        "Detected Hotspots",
        anomaly_count
    )

    c4.metric(
        "Anomalous Area",
        f"{anomaly_percentage:.2f}%"
    )

    # Risk classification

    st.subheader("Thermal Risk Classification")

    if anomalies.empty:

        st.success(
            "No thermal anomalies detected at the selected threshold."
        )

    else:

        risk_counts = (
            anomalies["Risk Level"]
            .value_counts()
        )

        warning_count = risk_counts.get("WARNING", 0)
        high_count = risk_counts.get("HIGH", 0)
        critical_count = risk_counts.get("CRITICAL", 0)

        r1, r2, r3 = st.columns(3)

        r1.metric("Warning Regions", warning_count)
        r2.metric("High Risk Regions", high_count)
        r3.metric("Critical Regions", critical_count)

        if critical_count > 0:
            st.error(
                "Critical thermal regions detected. "
                "Review the highlighted coordinates."
            )

        elif high_count > 0:
            st.warning(
                "High-temperature regions detected."
            )

        else:
            st.info(
                "Only warning-level thermal regions detected."
            )

    # Thermal anomaly visualization

    st.subheader("Thermal Anomaly Visualization")

    figure = go.Figure()

    figure.add_trace(
        go.Heatmap(
            x=x,
            y=y,
            z=field,
            colorscale="Inferno",
            colorbar=dict(title="Normalized T")
        )
    )

    if not anomalies.empty:

        figure.add_trace(
            go.Scatter(
                x=anomalies["X Coordinate"],
                y=anomalies["Y Coordinate"],
                mode="markers",
                name="Detected anomalies",
                marker=dict(
                    color="cyan",
                    size=5,
                    symbol="circle-open"
                )
            )
        )

    figure.update_layout(
        title="PINN Thermal Anomaly Detection Map",
        xaxis_title="Normalized X Coordinate",
        yaxis_title="Normalized Y Coordinate",
        height=550
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )

    # Anomaly coordinates

    st.subheader("Detected Anomaly Coordinates")

    if not anomalies.empty:

        st.dataframe(
            anomalies.sort_values(
                "Temperature",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        # Export report

        csv_report = anomalies.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Thermal Anomaly Report",
            data=csv_report,
            file_name="aerotwin_anomaly_report.csv",
            mime="text/csv"
        )

    else:

        st.write(
            "No coordinates exceeded the configured threshold."
        )

    st.caption(
        "Research note: Anomalies are identified using a "
        "user-configured threshold on normalized synthetic "
        "PINN predictions. They are not validated physical "
        "turbine fault detections."
    )