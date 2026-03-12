"""
Dataset loader for the sign language gesture dataset.
Supports loading from a structured folder: dataset/train/<class>/ and dataset/test/<class>/
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from typing import Tuple, List, Optional

# Add parent directory to path for imports
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.ai_model.capsule_network import SIGN_CLASSES, NUM_CLASSES


# ---------------------------------------------------------------------------
# Dataset paths
# ---------------------------------------------------------------------------
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")

# Image settings
IMG_SIZE = 64


class SignLanguageDataset(Dataset):
    """
    PyTorch Dataset for sign language gesture images.
    
    Expected folder structure:
        dataset/train/A/img001.jpg
        dataset/train/A/img002.jpg
        dataset/train/B/img001.jpg
        ...
        dataset/test/A/img001.jpg
        ...
    """
    
    def __init__(self, root_dir: str, transform=None, img_size: int = IMG_SIZE):
        self.root_dir = root_dir
        self.transform = transform
        self.img_size = img_size
        self.samples: List[Tuple[str, int]] = []  # (image_path, class_index)
        self.class_to_idx = {cls: idx for idx, cls in enumerate(SIGN_CLASSES)}
        
        self._load_samples()
    
    def _load_samples(self):
        """Scan the directory and build the list of (path, label) pairs."""
        if not os.path.exists(self.root_dir):
            print(f"[Dataset] WARNING: Directory not found: {self.root_dir}")
            return
        
        for class_name in sorted(os.listdir(self.root_dir)):
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            
            if class_name not in self.class_to_idx:
                print(f"[Dataset] Skipping unknown class: {class_name}")
                continue
            
            class_idx = self.class_to_idx[class_name]
            
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    img_path = os.path.join(class_dir, img_name)
                    self.samples.append((img_path, class_idx))
        
        print(f"[Dataset] Loaded {len(self.samples)} samples from {self.root_dir}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, label = self.samples[idx]
        
        # Load image in grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Return a black image if loading fails
            img = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        
        # Resize
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Apply custom transform if provided
        if self.transform:
            img = self.transform(img)
        
        # Convert to tensor: [1, H, W]
        tensor = torch.FloatTensor(img).unsqueeze(0)
        
        # One-hot encode the label
        one_hot = F.one_hot(torch.tensor(label), num_classes=NUM_CLASSES).float()
        
        return tensor, one_hot


def get_data_loaders(
    batch_size: int = 32,
    num_workers: int = 0,
    train_transform=None,
    test_transform=None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test DataLoaders.
    
    Args:
        batch_size: Batch size
        num_workers: Number of data loading workers
        train_transform: Optional transform for training data
        test_transform: Optional transform for test data
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    train_dataset = SignLanguageDataset(TRAIN_DIR, transform=train_transform)
    test_dataset = SignLanguageDataset(TEST_DIR, transform=test_transform)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, test_loader
