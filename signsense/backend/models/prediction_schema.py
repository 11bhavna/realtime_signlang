"""Prediction schema definitions using Pydantic."""

from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional, List
import uuid


class PredictionRequest(BaseModel):
    """Schema for incoming prediction requests."""
    user_id: Optional[str] = Field(None, description="Optional user ID for logged-in users")
    frame_data: str = Field(..., description="Base64-encoded image frame from webcam")


class PredictionResult(BaseModel):
    """Schema for a single prediction result."""
    predicted_sign: str = Field(..., description="Predicted sign language gesture")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence score of the prediction")
    all_predictions: Optional[dict] = Field(None, description="All class predictions with scores")


class PredictionHistory(BaseModel):
    """Schema for storing prediction history."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique prediction ID")
    user_id: str = Field(default="anonymous", description="User ID who made the prediction")
    predicted_sign: str = Field(..., description="Predicted sign language gesture")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Prediction timestamp")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class PredictionResponse(BaseModel):
    """Schema for the API prediction response."""
    prediction: PredictionResult
    history_id: str = Field(..., description="ID of the stored prediction history entry")
    smoothed_prediction: Optional[str] = Field(None, description="Smoothed prediction across frames")


class PredictionHistoryResponse(BaseModel):
    """Schema for returning prediction history list."""
    predictions: List[PredictionHistory]
    total: int = Field(..., description="Total number of predictions")
