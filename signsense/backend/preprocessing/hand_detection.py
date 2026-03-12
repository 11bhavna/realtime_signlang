"""
Hand detection and segmentation using OpenCV.
Detects the hand region in a webcam frame for sign language recognition.
"""

import cv2
import numpy as np
from typing import Optional, Tuple


class HandDetector:
    """
    Detects and extracts hand regions from video frames using
    skin color segmentation and contour analysis.
    """
    
    # HSV range for skin color detection
    LOWER_SKIN = np.array([0, 20, 70], dtype=np.uint8)
    UPPER_SKIN = np.array([20, 255, 255], dtype=np.uint8)
    
    # Minimum contour area to consider as a hand
    MIN_CONTOUR_AREA = 5000
    
    # Padding around detected hand region (pixels)
    PADDING = 20
    
    def __init__(self):
        # Background subtractor for improved detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=False
        )
        self._bg_initialized = False
        self._frame_count = 0
    
    def detect_hand(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect the hand bounding box in a frame.
        
        Args:
            frame: BGR image from webcam (numpy array)
            
        Returns:
            Bounding box (x, y, w, h) or None if no hand detected
        """
        self._frame_count += 1
        
        # Convert to HSV for skin detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create skin mask
        skin_mask = cv2.inRange(hsv, self.LOWER_SKIN, self.UPPER_SKIN)
        
        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Gaussian blur to smooth edges
        skin_mask = cv2.GaussianBlur(skin_mask, (5, 5), 0)
        
        # Threshold to get binary mask
        _, skin_mask = cv2.threshold(skin_mask, 127, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Find the largest contour (assumed to be the hand)
        largest_contour = max(contours, key=cv2.contourArea)
        
        if cv2.contourArea(largest_contour) < self.MIN_CONTOUR_AREA:
            return None
        
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Add padding
        h_frame, w_frame = frame.shape[:2]
        x = max(0, x - self.PADDING)
        y = max(0, y - self.PADDING)
        w = min(w_frame - x, w + 2 * self.PADDING)
        h = min(h_frame - y, h + 2 * self.PADDING)
        
        return (x, y, w, h)
    
    def extract_hand_region(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract the hand region from a frame.
        
        Args:
            frame: BGR image from webcam
            
        Returns:
            Cropped hand region as numpy array, or None if no hand detected
        """
        bbox = self.detect_hand(frame)
        if bbox is None:
            return None
        
        x, y, w, h = bbox
        hand_region = frame[y:y+h, x:x+w]
        
        return hand_region
    
    def draw_detection(self, frame: np.ndarray, label: str = "", confidence: float = 0.0) -> np.ndarray:
        """
        Draw the hand bounding box and label on the frame.
        
        Args:
            frame: BGR image from webcam
            label: Predicted sign label
            confidence: Prediction confidence
            
        Returns:
            Frame with drawn annotations
        """
        annotated = frame.copy()
        bbox = self.detect_hand(frame)
        
        if bbox is not None:
            x, y, w, h = bbox
            # Draw bounding box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw label
            if label:
                text = f"{label} ({confidence:.1%})"
                cv2.putText(
                    annotated, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2,
                )
        
        return annotated
