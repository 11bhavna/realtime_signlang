"""File-based JSON storage system — no external database required."""

import json
import os
from typing import List, Optional, Type, TypeVar
from pydantic import BaseModel
from datetime import datetime
import threading

T = TypeVar("T", bound=BaseModel)

STORAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "storage")

# Thread lock for file operations
_file_lock = threading.Lock()


def _ensure_storage_dir():
    """Ensure the storage directory exists."""
    os.makedirs(STORAGE_DIR, exist_ok=True)


def _get_file_path(filename: str) -> str:
    """Get the full path for a storage file."""
    _ensure_storage_dir()
    return os.path.join(STORAGE_DIR, filename)


def _json_serializer(obj):
    """Custom JSON serializer for datetime objects."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Type {type(obj)} not serializable")


def read_json(filename: str) -> List[dict]:
    """Read all records from a JSON file."""
    filepath = _get_file_path(filename)
    with _file_lock:
        if not os.path.exists(filepath):
            return []
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, IOError):
            return []


def write_json(filename: str, data: List[dict]) -> None:
    """Write all records to a JSON file."""
    filepath = _get_file_path(filename)
    with _file_lock:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=_json_serializer)


def append_record(filename: str, record: BaseModel) -> dict:
    """Append a single record to a JSON file."""
    records = read_json(filename)
    record_dict = record.model_dump()
    # Convert datetime objects to ISO format strings
    for key, value in record_dict.items():
        if isinstance(value, datetime):
            record_dict[key] = value.isoformat()
    records.append(record_dict)
    write_json(filename, records)
    return record_dict


def get_records(filename: str, model_class: Type[T]) -> List[T]:
    """Get all records from a JSON file as Pydantic models."""
    records = read_json(filename)
    return [model_class(**record) for record in records]


def get_record_by_id(filename: str, record_id: str, model_class: Type[T]) -> Optional[T]:
    """Get a single record by its ID."""
    records = read_json(filename)
    for record in records:
        if record.get("id") == record_id:
            return model_class(**record)
    return None


def get_records_by_field(filename: str, field: str, value: str, model_class: Type[T]) -> List[T]:
    """Get records filtered by a specific field value."""
    records = read_json(filename)
    filtered = [r for r in records if r.get(field) == value]
    return [model_class(**record) for record in filtered]


def delete_record(filename: str, record_id: str) -> bool:
    """Delete a record by its ID."""
    records = read_json(filename)
    original_length = len(records)
    records = [r for r in records if r.get("id") != record_id]
    if len(records) < original_length:
        write_json(filename, records)
        return True
    return False


def count_records(filename: str) -> int:
    """Count total records in a JSON file."""
    return len(read_json(filename))


# Storage file constants
USERS_FILE = "users.json"
PREDICTIONS_FILE = "predictions.json"
SESSIONS_FILE = "sessions.json"
