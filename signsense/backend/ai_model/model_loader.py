"""
Model loader for the Capsule Network.
Handles loading trained weights and running inference.
"""

import os
import torch
import numpy as np
from collections import deque
from typing import Optional, Tuple, Dict

from .capsule_network import CapsuleNetwork, SIGN_CLASSES, NUM_CLASSES


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "model_training")
DEFAULT_MODEL_PATH = os.path.join(MODEL_DIR, "capsnet_sign_language.pth")


# ---------------------------------------------------------------------------
# Prediction Smoother
# ---------------------------------------------------------------------------
class PredictionSmoother:
    """
    Smooths predictions across multiple frames using a sliding window.
    Reduces noise from frame-to-frame prediction jitter.
    """
    
    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.predictions: deque = deque(maxlen=window_size)
    
    def add_prediction(self, prediction: str, confidence: float):
        """Add a new prediction to the window."""
        self.predictions.append((prediction, confidence))
    
    def get_smoothed_prediction(self) -> Optional[str]:
        """
        Get the most common prediction in the current window,
        weighted by confidence scores.
        """
        if not self.predictions:
            return None
        
        # Weighted voting
        votes: Dict[str, float] = {}
        for pred, conf in self.predictions:
            votes[pred] = votes.get(pred, 0) + conf
        
        return max(votes, key=votes.get)
    
    def reset(self):
        """Clear the prediction window."""
        self.predictions.clear()


# ---------------------------------------------------------------------------
# Model Loader & Inference Engine
# ---------------------------------------------------------------------------
class SignLanguageModel:
    """
    Manages the Capsule Network model lifecycle: loading, inference, and prediction smoothing.
    """
    
    def __init__(self, model_path: str = None, device: str = None):
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[CapsuleNetwork] = None
        self.smoother = PredictionSmoother(window_size=5)
        self._loaded = False
    
    def load_model(self) -> bool:
        """
        Load the trained Capsule Network model.
        
        Returns:
            True if model loaded successfully, False otherwise.
        """
        try:
            self.model = CapsuleNetwork(
                in_channels=1,
                num_classes=NUM_CLASSES,
            )
            
            if os.path.exists(self.model_path):
                state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state_dict)
                print(f"[SignSense] Model loaded from {self.model_path}")
            else:
                print(f"[SignSense] No trained model found at {self.model_path}. Using random weights (for demo).")
            
            self.model.to(self.device)
            self.model.eval()
            self._loaded = True
            return True
        except Exception as e:
            print(f"[SignSense] Error loading model: {e}")
            self._loaded = False
            return False
    
    @property
    def is_loaded(self) -> bool:
        return self._loaded
    
    def predict(self, preprocessed_frame: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """
        Run inference on a preprocessed frame.
        
        Args:
            preprocessed_frame: Numpy array of shape (64, 64), normalized [0, 1]
            
        Returns:
            Tuple of (predicted_sign, confidence_score, all_predictions_dict)
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        with torch.no_grad():
            # Convert to tensor: [1, 1, 64, 64]
            tensor = torch.FloatTensor(preprocessed_frame).unsqueeze(0).unsqueeze(0).to(self.device)
            
            # Forward pass
            class_probs, _ = self.model(tensor)
            
            # Get probabilities
            probs = class_probs.squeeze(0).cpu().numpy()
            
            # Normalize to [0, 1]
            probs = probs / (probs.sum() + 1e-8)
            
            # Best prediction
            predicted_idx = int(np.argmax(probs))
            predicted_sign = SIGN_CLASSES[predicted_idx]
            confidence = float(probs[predicted_idx])
            
            # All predictions
            all_predictions = {
                SIGN_CLASSES[i]: float(probs[i]) for i in range(NUM_CLASSES)
            }
            
            # Add to smoother
            self.smoother.add_prediction(predicted_sign, confidence)
            
            return predicted_sign, confidence, all_predictions
    
    def get_smoothed_prediction(self) -> Optional[str]:
        """Get the smoothed prediction from recent frames."""
        return self.smoother.get_smoothed_prediction()
    
    def reset_smoother(self):
        """Reset the prediction smoother."""
        self.smoother.reset()


# ---------------------------------------------------------------------------
# Global singleton
# ---------------------------------------------------------------------------
_model_instance: Optional[SignLanguageModel] = None


def get_model() -> SignLanguageModel:
    """Get or create the global model instance."""
    global _model_instance
    if _model_instance is None:
        _model_instance = SignLanguageModel()
        _model_instance.load_model()
    return _model_instance
