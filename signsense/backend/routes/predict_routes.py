"""
Prediction API routes for real-time sign language inference.
"""

from fastapi import APIRouter, HTTPException
from ..models.prediction_schema import (
    PredictionRequest,
    PredictionResult,
    PredictionResponse,
    PredictionHistory,
)
from ..preprocessing.frame_processing import preprocess_for_inference
from ..ai_model.model_loader import get_model
from ..utils.file_storage import append_record, PREDICTIONS_FILE

router = APIRouter(prefix="/api/predict", tags=["Prediction"])


@router.post("/", response_model=PredictionResponse)
async def predict_sign(request: PredictionRequest):
    """
    Predict sign language gesture from a webcam frame.
    
    Pipeline:
        1. Decode base64 frame
        2. Preprocess (grayscale, resize, normalize)
        3. Run Capsule Network inference
        4. Return prediction with confidence score
        5. Store in prediction history
    """
    # Preprocess the frame
    preprocessed = preprocess_for_inference(request.frame_data)
    if preprocessed is None:
        raise HTTPException(status_code=400, detail="Invalid image frame data")
    
    # Run model inference
    model = get_model()
    try:
        predicted_sign, confidence, all_predictions = model.predict(preprocessed)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    # Get smoothed prediction
    smoothed = model.get_smoothed_prediction()
    
    # Build prediction result
    result = PredictionResult(
        predicted_sign=predicted_sign,
        confidence_score=round(confidence, 4),
        all_predictions=all_predictions,
    )
    
    # Store prediction history
    history_entry = PredictionHistory(
        user_id=request.user_id or "anonymous",
        predicted_sign=predicted_sign,
        confidence_score=round(confidence, 4),
    )
    stored = append_record(PREDICTIONS_FILE, history_entry)
    
    return PredictionResponse(
        prediction=result,
        history_id=stored["id"],
        smoothed_prediction=smoothed,
    )


@router.post("/reset-smoother")
async def reset_smoother():
    """Reset the prediction smoothing window."""
    model = get_model()
    model.reset_smoother()
    return {"message": "Prediction smoother reset"}


@router.get("/health")
async def model_health():
    """Check if the model is loaded and ready."""
    model = get_model()
    return {
        "model_loaded": model.is_loaded,
        "device": model.device,
        "status": "ready" if model.is_loaded else "not_ready",
    }
