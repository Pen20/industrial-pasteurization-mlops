from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException

from serving.predictor import Predictor

from serving.schemas import (
    SensorObservation,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the prediction model at application startup."""

    app.state.predictor = Predictor()

    try:
        yield
    finally:
        app.state.predictor = None


app = FastAPI(
    title="Industrial Pasteurization Prediction API",
    description=(
        "Machine learning service for predicting operational "
        "states in a synthetic industrial pasteurization process."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    """Return basic service information."""

    return {
        "service": "Pasteurization Prediction API",
        "version": "1.0.0",
        "documentation": "/docs",
    }


@app.get("/health")
def health(request: Request):
    """Check service readiness."""

    predictor = getattr(
        request.app.state,
        "predictor",
        None,
    )

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_version": predictor.model_version,
    }


@app.get("/model/info")
def model_info(request: Request):
    """Return deployed model metadata."""

    return request.app.state.predictor.get_model_info()


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    observation: SensorObservation,
    request: Request,
):
    """Predict the state of a single sensor observation."""

    return request.app.state.predictor.predict(
        observation
    )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
):
    """Predict states for multiple sensor observations."""

    predictions = request.app.state.predictor.predict_batch(
        payload.observations
    )

    return BatchPredictionResponse(
        count=len(predictions),
        predictions=predictions,
    )