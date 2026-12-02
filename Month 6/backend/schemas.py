from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class PropertyRequest(BaseModel):
    """Input schema for a single property price prediction."""

    area: float = Field(..., gt=0, description="Property area in square feet")
    bedrooms: int = Field(..., ge=1, le=20, description="Number of bedrooms")
    bathrooms: int = Field(..., ge=1, le=20, description="Number of bathrooms")
    age: int = Field(..., ge=0, le=150, description="Age of property in years")
    location: Literal["City Center", "Suburb", "Rural"] = Field(
        ..., description="Property location zone"
    )
    property_type: Literal["Apartment", "House", "Villa"] = Field(
        ..., description="Property type"
    )


class ConfidenceInterval(BaseModel):
    """Estimated lower and upper price bounds in INR."""

    lower_bound: float
    upper_bound: float


class PredictionResponse(BaseModel):
    """Output schema for a single property price prediction."""

    prediction_id: str
    timestamp: datetime
    predicted_price: float
    currency: str = "INR"
    confidence_interval: ConfidenceInterval
    model_version: str = "1.0.0"
    metadata: dict[str, str | float | int]


class BatchPredictionRequest(BaseModel):
    """Input schema for batch property predictions."""

    properties: list[PropertyRequest] = Field(
        ..., min_length=1, max_length=100, description="List of properties to score"
    )


class BatchPredictionResponse(BaseModel):
    """Output schema for batch property predictions."""

    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    model_loaded: bool
    model_path: str
    timestamp: datetime