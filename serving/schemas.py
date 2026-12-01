from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


ProcessState = Literal[
    "Cool",
    "Discharge",
    "Fill",
    "HeatUp",
    "Hold",
    "Idle",
]


class SensorObservation(BaseModel):
    """Sensor features required for process state prediction."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    T: float
    pH: float
    Kappa: float
    Mu: float
    Tau: float
    Q_in: float
    Q_out: float
    P: float
    dTdt: float


class PredictionResponse(BaseModel):
    """Prediction returned for a single observation."""

    predicted_state: ProcessState

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    probabilities: dict[str, float]

    model_name: str
    model_version: str


class BatchPredictionRequest(BaseModel):
    """Collection of sensor observations."""

    observations: list[SensorObservation] = Field(
        min_length=1,
        max_length=1000,
    )


class BatchPredictionResponse(BaseModel):
    """Predictions returned for multiple observations."""

    count: int
    predictions: list[PredictionResponse]