"""Prepare a portable MLflow database for Docker deployment."""

import sqlite3
from pathlib import Path
from contextlib import closing


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "mlflow.db"

DESTINATION = ROOT / "deployment/mlflow/mlflow.db"

OLD_ROOT = str(ROOT)
NEW_ROOT = "/app"

DESTINATION.parent.mkdir(parents=True, exist_ok=True)

assert SOURCE.is_file(), "MLflow database not found."

with closing(sqlite3.connect(SOURCE)) as source:
    with closing(sqlite3.connect(DESTINATION)) as destination:

        source.backup(destination)

        columns = [
            ("experiments", "artifact_location"),
            ("runs", "artifact_uri"),
            ("logged_models", "artifact_location"),
            ("model_versions", "source"),
            ("model_versions", "storage_location"),
        ]

        for table, column in columns:

            available_columns = {
                row[1]
                for row in destination.execute(
                    f"PRAGMA table_info({table})"
                )
            }

            if column not in available_columns:
                continue

            cursor = destination.execute(
                f"""
                UPDATE {table}
                SET {column} = REPLACE({column}, ?, ?)
                WHERE INSTR({column}, ?) > 0
                """,
                (OLD_ROOT, NEW_ROOT, OLD_ROOT),
            )

            print(
                f"{table}.{column}: "
                f"{cursor.rowcount} updated"
            )

        destination.commit()

        integrity = destination.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        assert integrity == "ok"

print(f"\nDocker database: {DESTINATION}")
print("Database integrity: OK")
