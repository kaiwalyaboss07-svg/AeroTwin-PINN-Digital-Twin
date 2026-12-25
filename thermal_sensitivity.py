import streamlit as st
import numpy as np
import pandas as pd
import torch
import plotly.graph_objects as go


def calculate_sensitivity(model, device, resolution=50, time_value=0.5):

    model.eval()

    axis = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)

    x = xx.ravel()
    y = yy.ravel()
    t = np.full_like(x, time_value)

    epsilon = 0.001

    def predict(x_values, y_values):
        points = np.column_stack([
            x_values,
            y_values,
            t
        ]).astype(np.float32)

        inputs = torch.tensor(
            points,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():
            output = model(inputs)

        return output.detach().cpu().numpy().reshape(-1)

    x_plus = np.clip(x + epsilon, 0.0, 1.0)
    x_minus = np.clip(x - epsilon, 0.0, 1.0)

    y_plus = np.clip(y + epsilon, 0.0, 1.0)
    y_minus = np.clip(y - epsilon, 0.0, 1.0)

    temp_x_plus = predict(x_plus, y)
    temp_x_minus = predict(x_minus, y)

    temp_y_plus = predict(x, y_plus)
    temp_y_minus = predict(x, y_minus)

    gradient_x = (
        temp_x_plus - temp_x_minus
    ) / (x_plus - x_minus)

    gradient_y = (
        temp_y_plus - temp_y_minus
    ) / (y_plus - y_minus)

    sensitivity = np.sqrt(
        gradient_x ** 2 + gradient_y ** 2
    )

    results = pd.DataFrame({
        "X Coordinate": x,
        "Y Coordinate": y,
        "Simulation Time": t,
        "Temperature Sensitivity X": gradient_x,
        "Temperature Sensitivity Y": gradient_y,
        "Total Sensitivity": sensitivity
    })

    return axis, sensitivity.reshape(resolution, resolution), results


def render_thermal_sensitivity(model, device):

    st.divider()
    st.header("Thermal Sensitivity Analysis")

    st.write(
        "Examine how small changes in normalized spatial coordinates "
        "affect the PINN-predicted temperature field."
    )

    col1, col2 = st.columns(2)

    with col1:
        resolution = st.slider(
            "Analysis resolution",
            20,
            100,
            50,
            step=10,
            key="sensitivity_resolution"
        )

    with col2:
        time_value = st.slider(
            "Simulation time",
            0.0,
            1.0,
            0.5,
            step=0.05,
            key="sensitivity_time"
        )

    if st.button("Run Sensitivity Analysis", type="primary"):

        with st.spinner("Calculating temperature sensitivity..."):

            axis, sensitivity, results = calculate_sensitivity(
                model,
                device,
                resolution,
                time_value
            )

            st.session_state["sensitivity_results"] = results
            st.session_state["sensitivity_map"] = sensitivity
            st.session_state["sensitivity_axis"] = axis

    if "sensitivity_results" not in st.session_state:
        st.info("Click Run Sensitivity Analysis to begin.")
        return

    results = st.session_state["sensitivity_results"]
    sensitivity = st.session_state["sensitivity_map"]
    axis = st.session_state["sensitivity_axis"]

    maximum = float(np.max(sensitivity))
    average = float(np.mean(sensitivity))
    minimum = float(np.min(sensitivity))

    max_index = np.unravel_index(
        np.argmax(sensitivity),
        sensitivity.shape
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Maximum Sensitivity", f"{maximum:.5f}")
    c2.metric("Average Sensitivity", f"{average:.5f}")
    c3.metric("Minimum Sensitivity", f"{minimum:.5f}")

    st.subheader("Spatial Sensitivity Distribution")

    fig = go.Figure(
        data=go.Heatmap(
            x=axis,
            y=axis,
            z=sensitivity,
            colorscale="Turbo",
            colorbar=dict(title="Sensitivity")
        )
    )

    fig.update_layout(
        title="Temperature Sensitivity Across the PINN Domain",
        xaxis_title="Normalized chord coordinate X",
        yaxis_title="Normalized span coordinate Y",
        template="plotly_dark",
        height=550
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Maximum Sensitivity Location")

    st.write(
        f"X coordinate: {axis[max_index[1]]:.4f}"
    )

    st.write(
        f"Y coordinate: {axis[max_index[0]]:.4f}"
    )

    st.subheader("Sensitivity Data")

    st.dataframe(
        results.head(20),
        use_container_width=True
    )

    st.download_button(
        "Download Sensitivity CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="aerotwin_sensitivity_analysis.csv",
        mime="text/csv"
    )

    st.caption(
        "Sensitivity is estimated using finite differences on the "
        "synthetic normalized PINN prediction field. It is not a "
        "physical heat-transfer coefficient."
    )