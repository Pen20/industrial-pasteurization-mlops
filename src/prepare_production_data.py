"""Prepare the held-out dataset for simulated production."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data/raw/synthetic/"
    "synthetic_pasteurization_with_cip_signals1000_big_part2.csv"
)

OUTPUT = ROOT / "data/processed/production.parquet"
TEMP_OUTPUT = OUTPUT.with_suffix(".tmp.parquet")

CONFIG = json.loads(
    (ROOT / "configs/features.json").read_text()
)

FEATURES = CONFIG["features"]
TARGET = CONFIG["target"]
METADATA = CONFIG["metadata"]

START_BATCH, END_BATCH = CONFIG["batch_split"]["production"]

COLUMNS = METADATA + FEATURES + [TARGET]

CHUNK_SIZE = 100_000


def main():
    writer = None
    total_rows = 0
    batch_ids = set()
    previous_timestamp = None
    previous_batch = None

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    try:
        try:
            for chunk in pd.read_csv(
                SOURCE,
                usecols=COLUMNS,
                chunksize=CHUNK_SIZE,
            ):
                chunk = chunk.loc[
                    chunk["batch_id"].between(
                        START_BATCH, END_BATCH
                    ),
                    COLUMNS,
                ].copy()

                if chunk.empty:
                    continue

                if chunk.isna().any().any():
                    raise ValueError("Missing values detected.")

                if not np.isfinite(
                    chunk[FEATURES + ["timestamp"]].to_numpy()
                ).all():
                    raise ValueError("Non-finite values detected.")

                if not set(chunk[TARGET]).issubset(
                    CONFIG["classes"]
                ):
                    raise ValueError("Unknown process state.")

                if not chunk["timestamp"].is_monotonic_increasing:
                    raise ValueError("Unordered timestamps.")

                if not chunk["batch_id"].is_monotonic_increasing:
                    raise ValueError("Unordered batch IDs.")

                if chunk["timestamp"].duplicated().any():
                    raise ValueError("Duplicate timestamps.")

                first_timestamp = chunk["timestamp"].iloc[0]
                first_batch = chunk["batch_id"].iloc[0]

                if previous_timestamp is not None:
                    if first_timestamp <= previous_timestamp:
                        raise ValueError("Invalid timestamp boundary.")

                    if first_batch < previous_batch:
                        raise ValueError("Invalid batch boundary.")

                previous_timestamp = chunk["timestamp"].iloc[-1]
                previous_batch = chunk["batch_id"].iloc[-1]

                chunk[FEATURES] = chunk[FEATURES].astype("float32")
                chunk["batch_id"] = chunk["batch_id"].astype("int32")
                chunk[TARGET] = chunk[TARGET].astype(str)

                table = pa.Table.from_pandas(
                    chunk,
                    preserve_index=False,
                )

                if writer is None:
                    writer = pq.ParquetWriter(
                        TEMP_OUTPUT,
                        table.schema,
                        compression="snappy",
                    )

                writer.write_table(table)

                total_rows += len(chunk)
                batch_ids.update(chunk["batch_id"].unique())

                print(f"Processed observations: {total_rows:,}")

        finally:
            if writer is not None:
                writer.close()

        expected_batches = set(
            range(START_BATCH, END_BATCH + 1)
        )

        if batch_ids != expected_batches:
            raise ValueError("Incomplete production batch coverage.")

        TEMP_OUTPUT.replace(OUTPUT)

    except Exception:
        TEMP_OUTPUT.unlink(missing_ok=True)
        raise

    print("\nPRODUCTION DATASET")
    print(f"Observations: {total_rows:,}")
    print(f"Batches: {len(batch_ids)}")
    print(f"Batch range: {min(batch_ids)}–{max(batch_ids)}")
    print(f"Output: {OUTPUT}")
    print(f"Size: {OUTPUT.stat().st_size / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()
