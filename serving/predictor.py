import json
import os

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.tracking import MlflowClient

from serving.schemas import (
    SensorObservation,
    PredictionResponse,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "pasteurization-state-classifier"
MODEL_ALIAS = "champion"

DEFAULT_TRACKING_URI = (
    f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)


class Predictor:
    """Load a registered model and perform state predictions."""

    def __init__(self):

        self.config = json.loads(
            (PROJECT_ROOT / "configs/features.json").read_text()
        )

        self.features = self.config["features"]
        self.classes = self.config["classes"]

        tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            DEFAULT_TRACKING_URI,
        )

        mlflow.set_tracking_uri(tracking_uri)

        client = MlflowClient()

        registered_version = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias=MODEL_ALIAS,
        )

        self.model_name = MODEL_NAME
        self.model_version = str(registered_version.version)

        self.model_uri = (
            f"models:/{self.model_name}/{self.model_version}"
        )

        self.model = mlflow.sklearn.load_model(
            self.model_uri
        )

        if list(self.model.feature_names_in_) != self.features:
            raise ValueError("Model feature configuration mismatch.")

        if list(self.model.classes_) != self.classes:
            raise ValueError("Model class configuration mismatch.")

    def predict(
        self,
        observation: SensorObservation,
    ) -> PredictionResponse:
        """Predict the state of a single observation."""

        return self.predict_batch([observation])[0]

    def predict_batch(
        self,
        observations: list[SensorObservation],
    ) -> list[PredictionResponse]:
        """Predict states for multiple observations."""

        X = pd.DataFrame(
            [
                observation.model_dump()
                for observation in observations
            ],
            columns=self.features,
        )

        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)

        results = []

        for prediction, scores in zip(
            predictions,
            probabilities,
        ):

            class_probabilities = {
                str(label): float(score)
                for label, score in zip(
                    self.model.classes_,
                    scores,
                )
            }

            results.append(
                PredictionResponse(
                    predicted_state=str(prediction),
                    confidence=class_probabilities[str(prediction)],
                    probabilities=class_probabilities,
                    model_name=self.model_name,
                    model_version=self.model_version,
                )
            )

        return results

    def get_model_info(self) -> dict:
        """Return information about the deployed model."""

        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "model_alias": MODEL_ALIAS,
            "model_uri": self.model_uri,
            "model_type": type(self.model).__name__,
            "number_of_features": len(self.features),
            "features": self.features,
            "classes": self.classes,
        }