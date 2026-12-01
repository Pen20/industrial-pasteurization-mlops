"""Interactive monitoring dashboard for simulated pasteurization."""

import sys
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sensor_simulator import (
    API_URL,
    sensor_stream,
    predict_observation,
)


st.set_page_config(
    page_title="Industrial Pasteurization Monitoring",
    page_icon="🏭",
    layout="wide",
)

st.title("Industrial Pasteurization Monitoring")

st.caption(
    "MLOps demonstration | Synthetic production data | "
    "FastAPI · MLflow · Random Forest"
)


def reset_simulation():
    st.session_state.stream = sensor_stream()
    st.session_state.history = []
    st.session_state.total = 0
    st.session_state.correct = 0
    st.session_state.total_latency = 0.0
    st.session_state.running = False


if "stream" not in st.session_state:
    reset_simulation()


with st.sidebar:
    st.header("Simulation Controls")

    interval = st.slider(
        "Refresh interval (seconds)",
        min_value=0.2,
        max_value=5.0,
        value=0.5,
        step=0.1,
    )

    window = st.slider(
        "Monitoring window",
        min_value=50,
        max_value=500,
        value=200,
        step=50,
    )

    if st.button("Start simulation", width="stretch"):
        st.session_state.running = True

    if st.button("Pause simulation", width="stretch"):
        st.session_state.running = False

    if st.button("Reset simulation", width="stretch"):
        reset_simulation()

    st.divider()

    st.write("Prediction API")
    st.code(API_URL)

    try:
        response = httpx.get(
            f"{API_URL}/health",
            timeout=5.0,
        )
        response.raise_for_status()

        st.success("API connected")

        st.write(
            "Model version:",
            response.json()["model_version"],
        )

    except httpx.HTTPError:
        st.error("Prediction API unavailable.")
        st.session_state.running = False


@st.fragment(
    run_every=interval if st.session_state.running else None
)
def monitoring_dashboard():

    if st.session_state.running:
        try:
            observation = next(st.session_state.stream)

            with httpx.Client(timeout=10.0) as client:
                result = predict_observation(
                    client,
                    observation,
                )

            st.session_state.total += 1
            st.session_state.correct += int(result["correct"])
            st.session_state.total_latency += result["latency_ms"]

            st.session_state.history.append(result)

            st.session_state.history = (
                st.session_state.history[-500:]
            )

        except StopIteration:
            st.session_state.running = False
            st.rerun()

        except httpx.HTTPError as error:
            st.session_state.running = False
            st.error(f"Prediction request failed: {error}")
            st.rerun()

    if not st.session_state.history:
        st.info("Click Start simulation to begin monitoring.")
        return

    history = pd.DataFrame(
        st.session_state.history[-window:]
    )

    latest = history.iloc[-1]

    total = st.session_state.total

    accuracy = st.session_state.correct / total

    mean_latency = (
        st.session_state.total_latency / total
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Observations", f"{total:,}")
    c2.metric("Accuracy", f"{accuracy:.2%}")
    c3.metric("Confidence", f"{latest['confidence']:.2%}")
    c4.metric("Mean HTTP latency", f"{mean_latency:.1f} ms")
    c5.metric("Current batch", int(latest["batch_id"]))

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Actual process state")
        st.header(latest["actual_state"])

    with right:
        st.subheader("Predicted process state")
        st.header(latest["predicted_state"])

    if latest["correct"]:
        st.success("Prediction matches the actual state.")
    else:
        st.warning("Prediction differs from the actual state.")

    left, right = st.columns(2)

    with left:
        st.subheader("Temperature")
        st.line_chart(
            history.set_index("timestamp")["T"]
        )

        st.subheader("Flow rates")
        st.line_chart(
            history.set_index("timestamp")[["Q_in", "Q_out"]]
        )

        st.subheader("Pressure")
        st.line_chart(
            history.set_index("timestamp")["P"]
        )

    with right:
        st.subheader("State probabilities")

        probabilities = pd.Series(
            latest["probabilities"],
            name="Probability",
        )

        st.bar_chart(probabilities)

        st.subheader("pH")
        st.line_chart(
            history.set_index("timestamp")["pH"]
        )

        st.subheader("HTTP request latency (ms)")
        st.line_chart(
            history.set_index("timestamp")["latency_ms"]
        )

    st.subheader("Recent predictions")

    st.dataframe(
        history[
            [
                "timestamp",
                "batch_id",
                "T",
                "pH",
                "actual_state",
                "predicted_state",
                "confidence",
                "latency_ms",
                "correct",
                "model_version",
            ]
        ].tail(20),
        hide_index=True,
        width="stretch",
    )


monitoring_dashboard()
