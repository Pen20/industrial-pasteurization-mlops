"""Replay synthetic sensor observations through the prediction API."""

import argparse
import json
import os
import time
from pathlib import Path

import httpx
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]

CONFIG = json.loads(
    (ROOT / "configs/features.json").read_text()
)

FEATURES = CONFIG["features"]

DATA_PATH = ROOT / "data/processed/production.parquet"

API_URL = os.getenv(
    "PREDICTION_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


def sensor_stream():
    """Yield observations without loading the entire dataset."""

    parquet_file = pq.ParquetFile(DATA_PATH)

    for batch in parquet_file.iter_batches(batch_size=1024):
        yield from batch.to_pylist()


def predict_observation(client, observation):
    """Send sensor features to FastAPI and record the result."""

    payload = {
        feature: float(observation[feature])
        for feature in FEATURES
    }

    start = time.perf_counter()

    response = client.post(
        f"{API_URL}/predict",
        json=payload,
    )

    latency_ms = (time.perf_counter() - start) * 1000

    response.raise_for_status()
    prediction = response.json()

    return {
        "timestamp": observation["timestamp"],
        "batch_id": observation["batch_id"],
        **payload,
        "actual_state": observation["state"],
        "predicted_state": prediction["predicted_state"],
        "confidence": prediction["confidence"],
        "probabilities": prediction["probabilities"],
        "model_version": prediction["model_version"],
        "latency_ms": latency_ms,
        "correct": (
            observation["state"]
            == prediction["predicted_state"]
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--interval",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Number of observations; 0 means all.",
    )

    args = parser.parse_args()

    if args.interval < 0 or args.limit < 0:
        parser.error("Interval and limit must be non-negative.")

    total = 0
    correct = 0
    total_latency = 0.0

    with httpx.Client(timeout=30.0) as client:
        health = client.get(f"{API_URL}/health")
        health.raise_for_status()

        print("Prediction service is available.\n")

        try:
            for observation in sensor_stream():
                result = predict_observation(
                    client, observation
                )

                total += 1
                correct += int(result["correct"])
                total_latency += result["latency_ms"]

                print(
                    f"Observation={total:05d} | "
                    f"Batch={result['batch_id']} | "
                    f"Actual={result['actual_state']:10s} | "
                    f"Predicted={result['predicted_state']:10s} | "
                    f"Confidence={result['confidence']:.3f} | "
                    f"Latency={result['latency_ms']:.2f} ms",
                    flush=True,
                )

                if args.limit and total >= args.limit:
                    break

                time.sleep(args.interval)

        except KeyboardInterrupt:
            print("\nSimulation stopped by user.")

    if total:
        print("\nSIMULATION SUMMARY")
        print(f"Observations: {total:,}")
        print(f"Correct predictions: {correct:,}")
        print(f"Accuracy: {correct / total:.4%}")
        print(
            f"Mean HTTP latency: "
            f"{total_latency / total:.2f} ms"
        )


if __name__ == "__main__":
    main()
