"""User schema definitions using Pydantic."""

from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional
import uuid


class UserCreate(BaseModel):
    """Schema for creating a new user."""
    username: str = Field(..., min_length=3, max_length=50, description="Username")
    email: str = Field(..., description="User email address")


class User(BaseModel):
    """Full user schema with all fields."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique user ID")
    username: str = Field(..., min_length=3, max_length=50, description="Username")
    email: str = Field(..., description="User email address")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Account creation timestamp")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class Session(BaseModel):
    """Session schema for tracking user sessions."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique session ID")
    user_id: str = Field(..., description="Associated user ID")
    session_token: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Session token")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Session creation timestamp")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
