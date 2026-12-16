```python
"""
AeroTwin - Thermal Monitoring and Analysis Module
Provides temperature monitoring, thermal statistics,
location-based comparison and CSV report generation.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch


def generate_thermal_data(model, device, time_steps=30):

    locations = {
        "Blade Root": (0.15, 0.15),
        "Lower Section": (0.30, 0.40),
        "Center": (0.50, 0.50),
        "Upper Section": (0.70, 0.65),
        "Blade Tip": (0.90, 0.90)
    }

    times = np.linspace(0, 1, time_steps)

    records = []

    model.eval()

    for location, coordinates in locations.items():

        x, y = coordinates

        for t in times:

            point = torch.tensor(
                [[x, y, t]],
                dtype=torch.float32,
                device=device
            )

            with torch.no_grad():
                temperature = model(point).item()

            records.append({
                "Location": location,
                "X Coordinate": x,
                "Y Coordinate": y,
                "Simulation Time": round(float(t), 3),
                "Temperature": float(temperature)
            })

    return pd.DataFrame(records)


def calculate_thermal_statistics(data):

    statistics = {
        "Maximum Temperature": data["Temperature"].max(),
        "Minimum Temperature": data["Temperature"].min(),
        "Average Temperature": data["Temperature"].mean(),
        "Temperature Variation": (
            data["Temperature"].max()
            - data["Temperature"].min()
        )
    }

    return statistics


def render_thermal_monitoring(model, device):

    st.divider()

    st.header("7. Advanced Thermal Monitoring")

    st.write(
        "Monitor temperature changes at different "
        "locations across the turbine blade."
    )

    with st.spinner("Generating thermal monitoring data..."):

        data = generate_thermal_data(model, device)

    statistics = calculate_thermal_statistics(data)

    # Thermal statistics

    st.subheader("Thermal Performance Indicators")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Maximum Temperature",
        f"{statistics['Maximum Temperature']:.4f}"
    )

    c2.metric(
        "Minimum Temperature",
        f"{statistics['Minimum Temperature']:.4f}"
    )

    c3.metric(
        "Average Temperature",
        f"{statistics['Average Temperature']:.4f}"
    )

    c4.metric(
        "Temperature Range",
        f"{statistics['Temperature Variation']:.4f}"
    )

    # Location selection

    st.subheader("Location-Based Temperature Analysis")

    selected_location = st.selectbox(
        "Select blade location",
        data["Location"].unique()
    )

    location_data = data[
        data["Location"] == selected_location
    ]

    # Temperature vs time graph

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=location_data["Simulation Time"],
            y=location_data["Temperature"],
            mode="lines+markers",
            name=selected_location
        )
    )

    fig.update_layout(
        title="Temperature Variation Over Simulation Time",
        xaxis_title="Normalized Simulation Time",
        yaxis_title="Normalized Temperature",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    # Compare all blade locations

    st.subheader("Blade Location Comparison")

    comparison = go.Figure()

    for location in data["Location"].unique():

        location_data = data[
            data["Location"] == location
        ]

        comparison.add_trace(
            go.Scatter(
                x=location_data["Simulation Time"],
                y=location_data["Temperature"],
                mode="lines",
                name=location
            )
        )

    comparison.update_layout(
        title="Thermal Comparison Across Blade Locations",
        xaxis_title="Simulation Time",
        yaxis_title="Normalized Temperature",
        height=500
    )

    st.plotly_chart(
        comparison,
        use_container_width=True
    )

    # Temperature report

    st.subheader("Thermal Monitoring Report")

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )

    # CSV download

    csv_data = data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Thermal Monitoring Report",
        data=csv_data,
        file_name="aerotwin_thermal_report.csv",
        mime="text/csv"
    )

    st.success(
        "Thermal monitoring analysis generated successfully."
    )
