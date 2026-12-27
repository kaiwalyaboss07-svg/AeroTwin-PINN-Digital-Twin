import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch


def benchmark_inference(
    model,
    device,
    batch_sizes=(1, 8, 32, 64, 128),
    warmup_runs=5,
    benchmark_runs=30
):
    model.eval()
    results = []

    device = torch.device(device)

    for batch_size in batch_sizes:

        inputs = torch.rand(
            batch_size,
            3,
            dtype=torch.float32,
            device=device
        )

        # Warm-up to reduce first-run overhead.
        with torch.inference_mode():
            for _ in range(warmup_runs):
                model(inputs)

        if device.type == "cuda":
            torch.cuda.synchronize()

        timings = []

        with torch.inference_mode():
            for _ in range(benchmark_runs):

                if device.type == "cuda":
                    torch.cuda.synchronize()

                start = time.perf_counter()

                model(inputs)

                if device.type == "cuda":
                    torch.cuda.synchronize()

                elapsed = time.perf_counter() - start
                timings.append(elapsed)

        average_time = float(np.mean(timings))
        median_time = float(np.median(timings))
        total_time = float(np.sum(timings))

        results.append({
            "Batch Size": batch_size,
            "Average Latency (ms)": average_time * 1000,
            "Median Latency (ms)": median_time * 1000,
            "Throughput (predictions/sec)": batch_size / average_time,
            "Total Benchmark Time (sec)": total_time
        })

    return pd.DataFrame(results)


def render_inference_performance(model, device):

    st.divider()
    st.header("PINN Inference Performance Benchmark")

    st.write(
        "Evaluate the prediction speed and throughput of the "
        "trained Physics-Informed Neural Network."
    )

    st.info(
        f"Active compute device: {device}"
    )

    col1, col2 = st.columns(2)

    with col1:
        warmup_runs = st.slider(
            "Warm-up runs",
            1,
            20,
            5,
            key="benchmark_warmup"
        )

    with col2:
        benchmark_runs = st.slider(
            "Benchmark repetitions",
            10,
            100,
            30,
            key="benchmark_repetitions"
        )

    if st.button(
        "Run Performance Benchmark",
        type="primary",
        key="run_inference_benchmark"
    ):

        with st.spinner("Benchmarking PINN inference..."):

            results = benchmark_inference(
                model,
                device,
                warmup_runs=warmup_runs,
                benchmark_runs=benchmark_runs
            )

            st.session_state["inference_benchmark_results"] = results

    if "inference_benchmark_results" not in st.session_state:
        st.info("Run the benchmark to view model performance.")
        return

    results = st.session_state["inference_benchmark_results"]

    fastest = results.loc[
        results["Average Latency (ms)"].idxmin()
    ]

    highest_throughput = results.loc[
        results["Throughput (predictions/sec)"].idxmax()
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Lowest Average Latency",
        f"{fastest['Average Latency (ms)']:.4f} ms"
    )

    c2.metric(
        "Highest Throughput",
        f"{highest_throughput['Throughput (predictions/sec)']:.2f}/sec"
    )

    c3.metric(
        "Batch Tested",
        str(len(results))
    )

    st.subheader("Inference Latency Comparison")

    latency_fig = go.Figure()

    latency_fig.add_trace(
        go.Bar(
            x=results["Batch Size"],
            y=results["Average Latency (ms)"],
            name="Average latency"
        )
    )

    latency_fig.update_layout(
        template="plotly_dark",
        xaxis_title="Batch Size",
        yaxis_title="Average Latency (ms)",
        title="PINN Prediction Latency",
        height=400
    )

    st.plotly_chart(latency_fig, use_container_width=True)

    st.subheader("Prediction Throughput")

    throughput_fig = go.Figure()

    throughput_fig.add_trace(
        go.Scatter(
            x=results["Batch Size"],
            y=results["Throughput (predictions/sec)"],
            mode="lines+markers",
            name="Throughput"
        )
    )

    throughput_fig.update_layout(
        template="plotly_dark",
        xaxis_title="Batch Size",
        yaxis_title="Predictions per second",
        title="Inference Throughput",
        height=400
    )

    st.plotly_chart(throughput_fig, use_container_width=True)

    st.subheader("Benchmark Results")

    st.dataframe(
        results,
        use_container_width=True
    )

    st.download_button(
        "Download Benchmark CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="aerotwin_inference_benchmark.csv",
        mime="text/csv"
    )

    st.caption(
        "Benchmark results measure local model inference performance. "
        "They do not represent training speed or prediction accuracy."
    )