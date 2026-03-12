"""
Real-time sign language detection from webcam using CapsNet.
Standalone script that runs inference directly (no API server needed).

Usage:
    python realtime_detection/webcam_inference.py
"""

import os
import sys
import cv2
import numpy as np
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.ai_model.model_loader import SignLanguageModel
from backend.preprocessing.hand_detection import HandDetector
from backend.preprocessing.frame_processing import preprocess_frame


def main():
    print("[SignSense] Real-Time Sign Language Detection")
    print("[SignSense] Press 'q' to quit, 'r' to reset smoother")
    print("-" * 50)
    
    # Initialize model
    model = SignLanguageModel()
    model.load_model()
    
    # Initialize hand detector
    detector = HandDetector()
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[SignSense] ERROR: Cannot open webcam.")
        sys.exit(1)
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    fps_counter = 0
    fps_start = time.time()
    fps = 0.0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Mirror the frame for natural interaction
        frame = cv2.flip(frame, 1)
        
        # Detect hand
        hand_region = detector.extract_hand_region(frame)
        
        prediction_text = "No hand detected"
        confidence = 0.0
        
        if hand_region is not None and hand_region.size > 0:
            # Preprocess for model
            preprocessed = preprocess_frame(hand_region)
            
            # Run inference
            predicted_sign, confidence, _ = model.predict(preprocessed)
            smoothed = model.get_smoothed_prediction()
            
            prediction_text = f"{smoothed or predicted_sign} ({confidence:.1%})"
        
        # Draw detection and annotations
        annotated = detector.draw_detection(frame, prediction_text.split(" (")[0], confidence)
        
        # FPS counter
        fps_counter += 1
        if time.time() - fps_start >= 1.0:
            fps = fps_counter
            fps_counter = 0
            fps_start = time.time()
        
        # Draw info overlay
        cv2.rectangle(annotated, (0, 0), (350, 90), (0, 0, 0), -1)
        cv2.putText(annotated, "SignSense - Real-Time Detection", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(annotated, f"Prediction: {prediction_text}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(annotated, f"FPS: {fps}", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
        # Show confidence bar
        bar_x, bar_y = 400, 10
        bar_width = 200
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_width, bar_y + 20), (50, 50, 50), -1)
        fill_width = int(bar_width * confidence)
        color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255) if confidence > 0.4 else (0, 0, 255)
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + fill_width, bar_y + 20), color, -1)
        cv2.putText(annotated, f"{confidence:.0%}", (bar_x + bar_width + 5, bar_y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow("SignSense - Sign Language Detection", annotated)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            model.reset_smoother()
            print("[SignSense] Smoother reset")
    
    cap.release()
    cv2.destroyAllWindows()
    print("[SignSense] Exited.")


if __name__ == "__main__":
    main()
