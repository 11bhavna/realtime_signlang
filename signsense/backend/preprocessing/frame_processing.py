"""
Frame preprocessing pipeline for the Capsule Network model.
Handles image resizing, normalization, and format conversion.
"""

import cv2
import numpy as np
import base64
from typing import Optional

# Target image size for the model
TARGET_SIZE = (64, 64)


def decode_base64_frame(base64_str: str) -> Optional[np.ndarray]:
    """
    Decode a base64-encoded image string to a numpy array (BGR).
    
    Args:
        base64_str: Base64-encoded image data (may include data URI prefix)
        
    Returns:
        BGR image as numpy array, or None on failure
    """
    try:
        # Remove data URI prefix if present
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]
        
        img_bytes = base64.b64decode(base64_str)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


def preprocess_frame(frame: np.ndarray, target_size: tuple = TARGET_SIZE) -> np.ndarray:
    """
    Preprocess a frame for Capsule Network input.
    
    Pipeline:
        1. Convert BGR to grayscale
        2. Apply Gaussian blur for noise reduction
        3. Resize to target size (64×64)
        4. Normalize pixel values to [0, 1]
    
    Args:
        frame: BGR or grayscale image (numpy array)
        target_size: Target (width, height) tuple
        
    Returns:
        Preprocessed image as numpy array of shape (64, 64), values in [0, 1]
    """
    # Convert to grayscale if needed
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()
    
    # Gaussian blur for noise reduction
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Adaptive histogram equalization for better contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(blurred)
    
    # Resize to target size
    resized = cv2.resize(enhanced, target_size, interpolation=cv2.INTER_AREA)
    
    # Normalize to [0, 1]
    normalized = resized.astype(np.float32) / 255.0
    
    return normalized


def preprocess_for_inference(base64_frame: str) -> Optional[np.ndarray]:
    """
    Full preprocessing pipeline: base64 decode → hand region not extracted here
    (done upstream) → preprocess for model.
    
    Args:
        base64_frame: Base64-encoded image from the webcam
        
    Returns:
        Preprocessed frame ready for model input, or None on failure
    """
    frame = decode_base64_frame(base64_frame)
    if frame is None:
        return None
    
    return preprocess_frame(frame)


def encode_frame_base64(frame: np.ndarray) -> str:
    """
    Encode a BGR frame to a base64 JPEG string.
    
    Args:
        frame: BGR image as numpy array
        
    Returns:
        Base64-encoded JPEG string
    """
    _, buffer = cv2.imencode(".jpg", frame)
    return base64.b64encode(buffer).decode("utf-8")
