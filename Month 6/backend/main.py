from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import logging
import time
import uuid
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
import joblib
import pandas as pd

from backend.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    PropertyRequest,
)
from src.preprocess import add_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_PATH = Path("models/production_model.pkl")
CONFIDENCE_MARGIN_RATIO = 0.08

PREDICTION_COUNTER = Counter(
    "real_estate_predictions_total",
    "Total number of real estate price predictions served",
    ["endpoint"],
)
PREDICTION_ERRORS = Counter(
    "real_estate_prediction_errors_total",
    "Total number of failed prediction requests",
    ["endpoint"],
)
PREDICTION_LATENCY = Histogram(
    "real_estate_prediction_latency_seconds",
    "Latency of prediction endpoints in seconds",
    ["endpoint"],
)


def _request_to_dataframe(prop: PropertyRequest) -> pd.DataFrame:
    """Convert validated request schema into feature-engineered DataFrame."""
    raw_df = pd.DataFrame(
        [
            {
                "Property_ID": f"REQ-{uuid.uuid4().hex[:8].upper()}",
                "Area": prop.area,
                "Bedrooms": prop.bedrooms,
                "Bathrooms": prop.bathrooms,
                "Age": prop.age,
                "Location": prop.location,
                "Property_Type": prop.property_type,
            }
        ]
    )
    return add_features(raw_df)


def _score_single(model: object, prop: PropertyRequest) -> PredictionResponse:
    """Run inference for a single property record."""
    features_df = _request_to_dataframe(prop)
    raw_pred = float(model.predict(features_df)[0])
    predicted_price = max(0.0, round(raw_pred, 2))
    margin = round(predicted_price * CONFIDENCE_MARGIN_RATIO, 2)

    return PredictionResponse(
        prediction_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc),
        predicted_price=predicted_price,
        currency="INR",
        confidence_interval={
            "lower_bound": round(max(0.0, predicted_price - margin), 2),
            "upper_bound": round(predicted_price + margin, 2),
        },
        model_version="1.0.0",
        metadata={
            "area_sqft": prop.area,
            "location": prop.location,
            "property_type": prop.property_type,
            "bedrooms": prop.bedrooms,
            "bathrooms": prop.bathrooms,
            "age_years": prop.age,
        },
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load trained model artifact once at application startup."""
    if not MODEL_PATH.exists():
        logger.error("Model file missing at %s", MODEL_PATH.resolve())
        raise RuntimeError(f"Trained model not found at {MODEL_PATH}")

    app.state.model = joblib.load(MODEL_PATH)
    logger.info("Loaded production model from %s", MODEL_PATH.resolve())
    yield
    logger.info("Shutting down Real Estate Price Prediction API")


app = FastAPI(
    title="Real Estate Price Prediction API",
    version="1.0.0",
    description="Production FastAPI service for real estate valuation in INR.",
    lifespan=lifespan,
)


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Return service and model readiness status."""
    model_loaded = hasattr(app.state, "model") and app.state.model is not None
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_path=str(MODEL_PATH),
        timestamp=datetime.now(timezone.utc),
    )


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict_price(request: PropertyRequest) -> PredictionResponse:
    """Predict price and confidence range for a single property."""
    endpoint = "/api/v1/predict"
    start_time = time.perf_counter()
    try:
        PREDICTION_COUNTER.labels(endpoint=endpoint).inc()
        result = _score_single(app.state.model, request)
        logger.info(
            "Prediction %s completed -> ₹%.2f (%s, %s)",
            result.prediction_id,
            result.predicted_price,
            request.location,
            request.property_type,
        )
        return result
    except HTTPException:
        PREDICTION_ERRORS.labels(endpoint=endpoint).inc()
        raise
    except Exception as exc:
        PREDICTION_ERRORS.labels(endpoint=endpoint).inc()
        logger.exception("Error during single prediction: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed due to internal error") from exc
    finally:
        PREDICTION_LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start_time)


@app.post("/api/v1/batch", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict prices for a batch of up to 100 properties."""
    endpoint = "/api/v1/batch"
    start_time = time.perf_counter()
    try:
        PREDICTION_COUNTER.labels(endpoint=endpoint).inc(len(request.properties))
        predictions = [_score_single(app.state.model, item) for item in request.properties]
        logger.info("Batch prediction completed for %d properties", len(predictions))
        return BatchPredictionResponse(count=len(predictions), predictions=predictions)
    except Exception as exc:
        PREDICTION_ERRORS.labels(endpoint=endpoint).inc()
        logger.exception("Error during batch prediction: %s", exc)
        raise HTTPException(status_code=500, detail="Batch prediction failed") from exc
    finally:
        PREDICTION_LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start_time)


@app.get("/api/v1/metrics", tags=["Monitoring"])
async def metrics() -> Response:
    """Expose Prometheus metrics in text format."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)