"""
Data augmentation techniques for sign language gesture images.
Includes rotation, scaling, flipping, and brightness adjustment.
"""

import cv2
import numpy as np
import random
from typing import Callable, List


def random_rotation(image: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """Randomly rotate the image by up to ±max_angle degrees."""
    angle = random.uniform(-max_angle, max_angle)
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return rotated


def random_scale(image: np.ndarray, scale_range: tuple = (0.85, 1.15)) -> np.ndarray:
    """Randomly scale the image."""
    scale = random.uniform(*scale_range)
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale), int(w * scale)
    
    scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Crop or pad to original size
    if scale > 1.0:
        # Center crop
        start_y = (new_h - h) // 2
        start_x = (new_w - w) // 2
        scaled = scaled[start_y:start_y + h, start_x:start_x + w]
    else:
        # Center pad
        pad_y = (h - new_h) // 2
        pad_x = (w - new_w) // 2
        padded = np.zeros_like(image)
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = scaled
        scaled = padded
    
    return scaled


def random_flip(image: np.ndarray, horizontal: bool = True) -> np.ndarray:
    """Randomly flip the image horizontally."""
    if horizontal and random.random() > 0.5:
        return cv2.flip(image, 1)
    return image


def random_brightness(image: np.ndarray, delta: float = 0.2) -> np.ndarray:
    """Randomly adjust brightness."""
    factor = random.uniform(1.0 - delta, 1.0 + delta)
    adjusted = np.clip(image * factor, 0, 1.0 if image.max() <= 1.0 else 255)
    return adjusted.astype(image.dtype)


def random_noise(image: np.ndarray, noise_level: float = 0.02) -> np.ndarray:
    """Add random Gaussian noise."""
    noise = np.random.normal(0, noise_level, image.shape).astype(image.dtype)
    noisy = np.clip(image + noise, 0, 1.0 if image.max() <= 1.0 else 255)
    return noisy


def random_translate(image: np.ndarray, max_shift: int = 5) -> np.ndarray:
    """Randomly translate the image."""
    dx = random.randint(-max_shift, max_shift)
    dy = random.randint(-max_shift, max_shift)
    h, w = image.shape[:2]
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    translated = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return translated


class TrainAugmentation:
    """
    Composite augmentation pipeline for training.
    Applies a random subset of augmentations to each image.
    """
    
    def __init__(self, probability: float = 0.5):
        self.probability = probability
        self.augmentations: List[Callable] = [
            random_rotation,
            random_scale,
            random_flip,
            random_brightness,
            random_noise,
            random_translate,
        ]
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Apply random augmentations to the image."""
        for aug in self.augmentations:
            if random.random() < self.probability:
                image = aug(image)
        return image


def augment_dataset(images: List[np.ndarray], labels: List[int], multiplier: int = 3):
    """
    Augment a dataset by generating `multiplier` augmented copies of each image.
    
    Args:
        images: List of images (numpy arrays)
        labels: Corresponding labels
        multiplier: Number of augmented copies per image
        
    Returns:
        Tuple of (augmented_images, augmented_labels)
    """
    augmentor = TrainAugmentation(probability=0.5)
    aug_images = list(images)
    aug_labels = list(labels)
    
    for img, label in zip(images, labels):
        for _ in range(multiplier):
            aug_img = augmentor(img.copy())
            aug_images.append(aug_img)
            aug_labels.append(label)
    
    return aug_images, aug_labels
