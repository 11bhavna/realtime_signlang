"""
Prediction history API routes.
"""

from fastapi import APIRouter, HTTPException, Query
from typing import Optional
from ..models.prediction_schema import PredictionHistory, PredictionHistoryResponse
from ..models.user_schema import User, UserCreate, Session
from ..utils.file_storage import (
    get_records,
    get_records_by_field,
    get_record_by_id,
    delete_record,
    append_record,
    count_records,
    PREDICTIONS_FILE,
    USERS_FILE,
    SESSIONS_FILE,
)

router = APIRouter(prefix="/api", tags=["History"])


# ---------------------------------------------------------------------------
# Prediction History Endpoints
# ---------------------------------------------------------------------------

@router.get("/history", response_model=PredictionHistoryResponse)
async def get_prediction_history(
    user_id: Optional[str] = Query(None, description="Filter by user ID"),
    limit: int = Query(50, ge=1, le=500, description="Max records to return"),
):
    """Get prediction history, optionally filtered by user."""
    if user_id:
        predictions = get_records_by_field(PREDICTIONS_FILE, "user_id", user_id, PredictionHistory)
    else:
        predictions = get_records(PREDICTIONS_FILE, PredictionHistory)
    
    # Sort by timestamp (most recent first) and limit
    predictions.sort(key=lambda p: p.timestamp, reverse=True)
    predictions = predictions[:limit]
    
    return PredictionHistoryResponse(
        predictions=predictions,
        total=len(predictions),
    )


@router.get("/history/{prediction_id}")
async def get_prediction(prediction_id: str):
    """Get a specific prediction by ID."""
    prediction = get_record_by_id(PREDICTIONS_FILE, prediction_id, PredictionHistory)
    if not prediction:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return prediction


@router.delete("/history/{prediction_id}")
async def delete_prediction(prediction_id: str):
    """Delete a prediction record."""
    success = delete_record(PREDICTIONS_FILE, prediction_id)
    if not success:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return {"message": "Prediction deleted", "id": prediction_id}


@router.delete("/history")
async def clear_history(user_id: Optional[str] = Query(None)):
    """Clear all prediction history, optionally for a specific user."""
    from ..utils.file_storage import read_json, write_json
    
    if user_id:
        records = read_json(PREDICTIONS_FILE)
        records = [r for r in records if r.get("user_id") != user_id]
        write_json(PREDICTIONS_FILE, records)
    else:
        write_json(PREDICTIONS_FILE, [])
    
    return {"message": "History cleared"}


# ---------------------------------------------------------------------------
# User Endpoints
# ---------------------------------------------------------------------------

@router.post("/users", response_model=User)
async def create_user(user_data: UserCreate):
    """Create a new user."""
    user = User(username=user_data.username, email=user_data.email)
    stored = append_record(USERS_FILE, user)
    return User(**stored)


@router.get("/users/{user_id}", response_model=User)
async def get_user(user_id: str):
    """Get a user by ID."""
    user = get_record_by_id(USERS_FILE, user_id, User)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


# ---------------------------------------------------------------------------
# Session Endpoints
# ---------------------------------------------------------------------------

@router.post("/sessions", response_model=Session)
async def create_session(user_id: str):
    """Create a new session for a user."""
    session = Session(user_id=user_id)
    stored = append_record(SESSIONS_FILE, session)
    return Session(**stored)


@router.get("/sessions/{session_id}", response_model=Session)
async def get_session(session_id: str):
    """Get a session by ID."""
    session = get_record_by_id(SESSIONS_FILE, session_id, Session)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

@router.get("/stats")
async def get_stats():
    """Get overall statistics."""
    return {
        "total_predictions": count_records(PREDICTIONS_FILE),
        "total_users": count_records(USERS_FILE),
        "total_sessions": count_records(SESSIONS_FILE),
    }
