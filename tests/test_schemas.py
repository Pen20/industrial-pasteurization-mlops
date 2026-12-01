"""Unit tests for prediction request validation."""

import pytest
from pydantic import ValidationError

from serving.schemas import (
    SensorObservation,
    BatchPredictionRequest,
)


SAMPLE = {
    "T": 11.48,
    "pH": 6.64,
    "Kappa": 4.98,
    "Mu": 2.20,
    "Tau": 0.20,
    "Q_in": 0.0,
    "Q_out": 0.0,
    "P": 1.25,
    "dTdt": 0.0,
}


def test_valid_observation():
    observation = SensorObservation(**SAMPLE)

    assert observation.T == 11.48
    assert len(observation.model_dump()) == 9


def test_missing_feature():
    invalid = SAMPLE.copy()
    del invalid["T"]

    with pytest.raises(ValidationError):
        SensorObservation(**invalid)


def test_unknown_feature():
    invalid = {**SAMPLE, "unknown_sensor": 1.0}

    with pytest.raises(ValidationError):
        SensorObservation(**invalid)


def test_invalid_feature_type():
    invalid = {**SAMPLE, "T": "invalid"}

    with pytest.raises(ValidationError):
        SensorObservation(**invalid)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_feature(value):
    invalid = {**SAMPLE, "T": value}

    with pytest.raises(ValidationError):
        SensorObservation(**invalid)


def test_valid_batch():
    batch = BatchPredictionRequest(
        observations=[SAMPLE, SAMPLE]
    )

    assert len(batch.observations) == 2


def test_empty_batch():
    with pytest.raises(ValidationError):
        BatchPredictionRequest(observations=[])


def test_batch_size_limit():
    with pytest.raises(ValidationError):
        BatchPredictionRequest(
            observations=[SAMPLE] * 1001
        )
