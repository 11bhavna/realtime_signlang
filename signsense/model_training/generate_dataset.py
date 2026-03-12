"""
Simulated dataset generator for sign language gestures.
Generates synthetic grayscale images with distinct visual patterns for each class.
This is for demo/testing purposes — replace with real data for production.

Usage:
    python model_training/generate_dataset.py
"""

import os
import sys
import cv2
import numpy as np
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.ai_model.capsule_network import SIGN_CLASSES

DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")
IMG_SIZE = 64
TRAIN_SAMPLES_PER_CLASS = 100
TEST_SAMPLES_PER_CLASS = 20


def generate_sign_image(class_idx: int, img_size: int = IMG_SIZE) -> np.ndarray:
    """
    Generate a synthetic grayscale image for a given sign class.
    Each class gets a visually distinct pattern (circles, lines, rectangles, etc.)
    with random variations for diversity.
    """
    img = np.zeros((img_size, img_size), dtype=np.uint8)
    
    # Use class index to seed different patterns
    pattern_type = class_idx % 7
    intensity = 128 + (class_idx * 4) % 128
    
    # Add some noise as background
    noise = np.random.randint(0, 30, (img_size, img_size), dtype=np.uint8)
    img = img + noise
    
    cx, cy = img_size // 2, img_size // 2
    jitter_x = random.randint(-5, 5)
    jitter_y = random.randint(-5, 5)
    
    if pattern_type == 0:
        # Circle pattern
        radius = random.randint(12, 22)
        cv2.circle(img, (cx + jitter_x, cy + jitter_y), radius, int(intensity), -1)
    
    elif pattern_type == 1:
        # Vertical line(s)
        num_lines = 1 + (class_idx // 7) % 3
        for i in range(num_lines):
            x = cx + jitter_x + (i - num_lines // 2) * 8
            cv2.line(img, (x, 10), (x, img_size - 10), int(intensity), 3)
    
    elif pattern_type == 2:
        # Rectangle
        w = random.randint(15, 25)
        h = random.randint(15, 25)
        cv2.rectangle(img, (cx - w + jitter_x, cy - h + jitter_y),
                      (cx + w + jitter_x, cy + h + jitter_y), int(intensity), -1)
    
    elif pattern_type == 3:
        # Diagonal line
        angle_offset = (class_idx // 7) * 15
        x1 = int(cx + 20 * np.cos(np.radians(angle_offset)))
        y1 = int(cy + 20 * np.sin(np.radians(angle_offset)))
        x2 = int(cx - 20 * np.cos(np.radians(angle_offset)))
        y2 = int(cy - 20 * np.sin(np.radians(angle_offset)))
        cv2.line(img, (x1 + jitter_x, y1 + jitter_y),
                 (x2 + jitter_x, y2 + jitter_y), int(intensity), 4)
    
    elif pattern_type == 4:
        # Triangle
        size = random.randint(15, 22)
        pts = np.array([
            [cx + jitter_x, cy - size + jitter_y],
            [cx - size + jitter_x, cy + size + jitter_y],
            [cx + size + jitter_x, cy + size + jitter_y],
        ], dtype=np.int32)
        cv2.fillPoly(img, [pts], int(intensity))
    
    elif pattern_type == 5:
        # Cross pattern
        thickness = 3 + (class_idx // 7)
        cv2.line(img, (cx - 15 + jitter_x, cy + jitter_y),
                 (cx + 15 + jitter_x, cy + jitter_y), int(intensity), thickness)
        cv2.line(img, (cx + jitter_x, cy - 15 + jitter_y),
                 (cx + jitter_x, cy + 15 + jitter_y), int(intensity), thickness)
    
    elif pattern_type == 6:
        # Concentric circles
        for r in range(8, 25, 6 + (class_idx // 7)):
            cv2.circle(img, (cx + jitter_x, cy + jitter_y), r, int(intensity), 2)
    
    # Add a small class-specific marker in corner
    marker_size = 4 + class_idx % 5
    cv2.circle(img, (8, 8), marker_size, int(intensity), -1)
    
    return np.clip(img, 0, 255).astype(np.uint8)


def generate_dataset():
    """Generate the full simulated dataset."""
    print(f"[Dataset Generator] Generating simulated sign language dataset...")
    print(f"  Classes: {len(SIGN_CLASSES)}")
    print(f"  Train samples per class: {TRAIN_SAMPLES_PER_CLASS}")
    print(f"  Test samples per class: {TEST_SAMPLES_PER_CLASS}")
    print(f"  Image size: {IMG_SIZE}x{IMG_SIZE}")
    
    for split, num_samples in [("train", TRAIN_SAMPLES_PER_CLASS), ("test", TEST_SAMPLES_PER_CLASS)]:
        for class_idx, class_name in enumerate(SIGN_CLASSES):
            class_dir = os.path.join(DATASET_DIR, split, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            for i in range(num_samples):
                img = generate_sign_image(class_idx)
                img_path = os.path.join(class_dir, f"{class_name}_{i:04d}.png")
                cv2.imwrite(img_path, img)
            
            print(f"  [{split}] Generated {num_samples} images for class '{class_name}'")
    
    total = len(SIGN_CLASSES) * (TRAIN_SAMPLES_PER_CLASS + TEST_SAMPLES_PER_CLASS)
    print(f"\n[Dataset Generator] Done! Total images: {total}")
    print(f"  Train: {os.path.join(DATASET_DIR, 'train')}")
    print(f"  Test:  {os.path.join(DATASET_DIR, 'test')}")


if __name__ == "__main__":
    generate_dataset()
