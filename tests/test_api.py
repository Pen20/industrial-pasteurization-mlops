import pytest

from fastapi.testclient import TestClient
from serving.app import app


SAMPLE = {
    "T": 11.485031127929688,
    "pH": 6.642216205596924,
    "Kappa": 4.982501983642578,
    "Mu": 2.2012643814086914,
    "Tau": 0.2073388248682022,
    "Q_in": 0.0,
    "Q_out": 0.0,
    "P": 1.257358193397522,
    "dTdt": 0.0,
}


EXPECTED_CLASSES = {
    "Cool",
    "Discharge",
    "Fill",
    "HeatUp",
    "Hold",
    "Idle",
}


@pytest.fixture(scope="module")
def client():
    """Initialize the application and load the model once."""

    with TestClient(app) as test_client:
        yield test_client


def test_root(client):
    """Check basic service information."""

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["version"] == "1.0.0"


def test_health(client):
    """Verify that the prediction model is loaded."""

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["model_version"] == "1"


def test_model_info(client):
    """Validate deployed model metadata."""

    response = client.get("/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == (
        "pasteurization-state-classifier"
    )

    assert data["model_version"] == "1"
    assert data["number_of_features"] == 9
    assert set(data["classes"]) == EXPECTED_CLASSES


def test_single_prediction(client):
    """Verify prediction for a known test observation."""

    response = client.post(
        "/predict",
        json=SAMPLE,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_state"] == "Idle"
    assert 0.0 <= data["confidence"] <= 1.0

    assert set(
        data["probabilities"]
    ) == EXPECTED_CLASSES

    assert sum(
        data["probabilities"].values()
    ) == pytest.approx(1.0)

    assert data["confidence"] == pytest.approx(
        data["probabilities"][data["predicted_state"]]
    )

    assert data["model_version"] == "1"


def test_batch_prediction(client):
    """Verify inference for multiple observations."""

    response = client.post(
        "/predict/batch",
        json={
            "observations": [SAMPLE, SAMPLE, SAMPLE]
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 3
    assert len(data["predictions"]) == 3

    for prediction in data["predictions"]:
        assert prediction["predicted_state"] == "Idle"


def test_missing_feature(client):
    """Reject observations with missing features."""

    invalid_sample = SAMPLE.copy()
    invalid_sample.pop("T")

    response = client.post(
        "/predict",
        json=invalid_sample,
    )

    assert response.status_code == 422


def test_unexpected_feature(client):
    """Reject unknown input features."""

    invalid_sample = SAMPLE.copy()
    invalid_sample["unknown_sensor"] = 10

    response = client.post(
        "/predict",
        json=invalid_sample,
    )

    assert response.status_code == 422


def test_invalid_feature_type(client):
    """Reject non-numeric sensor values."""

    invalid_sample = SAMPLE.copy()
    invalid_sample["T"] = "invalid"

    response = client.post(
        "/predict",
        json=invalid_sample,
    )

    assert response.status_code == 422


def test_empty_batch(client):
    """Reject empty prediction batches."""

    response = client.post(
        "/predict/batch",
        json={"observations": []},
    )

    assert response.status_code == 422


def test_oversized_batch(client):
    """Reject batches exceeding the configured limit."""

    response = client.post(
        "/predict/batch",
        json={"observations": [SAMPLE] * 1001},
    )

    assert response.status_code == 422