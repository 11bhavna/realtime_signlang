"""
Training script for the Capsule Network sign language model.

Usage:
    python -m model_training.train_capsnet
    
    Or from the signsense directory:
    python model_training/train_capsnet.py
"""

import os
import sys
import time
import argparse
import torch
import torch.optim as optim
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.ai_model.capsule_network import CapsuleNetwork, CapsuleLoss, NUM_CLASSES
from model_training.dataset_loader import get_data_loaders
from model_training.data_augmentation import TrainAugmentation


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        class_probs, reconstructions = model(images, labels)
        
        # Compute loss
        loss = criterion(class_probs, labels, reconstructions, images)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # Accuracy
        predicted = class_probs.argmax(dim=1)
        true_labels = labels.argmax(dim=1)
        correct += (predicted == true_labels).sum().item()
        total += labels.size(0)
        
        if (batch_idx + 1) % 20 == 0:
            print(f"  Epoch {epoch} | Batch {batch_idx + 1}/{len(train_loader)} | "
                  f"Loss: {loss.item():.4f} | Acc: {100 * correct / total:.2f}%")
    
    avg_loss = running_loss / len(train_loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def evaluate(model, test_loader, criterion, device):
    """Evaluate the model on the test set."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            class_probs, reconstructions = model(images, labels)
            loss = criterion(class_probs, labels, reconstructions, images)
            
            running_loss += loss.item()
            predicted = class_probs.argmax(dim=1)
            true_labels = labels.argmax(dim=1)
            correct += (predicted == true_labels).sum().item()
            total += labels.size(0)
    
    avg_loss = running_loss / max(len(test_loader), 1)
    accuracy = 100 * correct / max(total, 1)
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="Train CapsNet for sign language recognition")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--routing-iters", type=int, default=3, help="Dynamic routing iterations")
    parser.add_argument("--save-path", type=str, default=None, help="Path to save the trained model")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    args = parser.parse_args()
    
    # Device
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")
    
    # Save path
    save_path = args.save_path or os.path.join(os.path.dirname(__file__), "capsnet_sign_language.pth")
    
    # Data loaders
    augmentation = TrainAugmentation(probability=0.5)
    train_loader, test_loader = get_data_loaders(
        batch_size=args.batch_size,
        train_transform=augmentation,
    )
    
    if len(train_loader.dataset) == 0:
        print("[Train] ERROR: No training data found. Please add images to dataset/train/<class>/")
        print("[Train] You can generate a simulated dataset by running:")
        print("        python model_training/generate_dataset.py")
        sys.exit(1)
    
    # Model
    model = CapsuleNetwork(
        in_channels=1,
        num_classes=NUM_CLASSES,
        routing_iterations=args.routing_iters,
    ).to(device)
    
    # Loss and optimizer
    criterion = CapsuleLoss(alpha=0.0005)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    print(f"[Train] Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[Train] Training samples: {len(train_loader.dataset)}")
    print(f"[Train] Test samples: {len(test_loader.dataset)}")
    print(f"[Train] Starting training for {args.epochs} epochs...")
    print("-" * 60)
    
    best_accuracy = 0.0
    
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        scheduler.step()
        elapsed = time.time() - start
        
        print(f"Epoch {epoch}/{args.epochs} ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}%")
        
        # Save best model
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best model (Test Acc: {test_acc:.2f}%)")
    
    print("-" * 60)
    print(f"[Train] Training complete. Best test accuracy: {best_accuracy:.2f}%")
    print(f"[Train] Model saved to: {save_path}")


if __name__ == "__main__":
    main()
