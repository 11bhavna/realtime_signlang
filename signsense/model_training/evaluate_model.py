"""
Model evaluation script.
Computes accuracy, per-class precision/recall, and confusion matrix.

Usage:
    python model_training/evaluate_model.py --model-path model_training/capsnet_sign_language.pth
"""

import os
import sys
import argparse
import torch
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.ai_model.capsule_network import CapsuleNetwork, SIGN_CLASSES, NUM_CLASSES
from model_training.dataset_loader import get_data_loaders


def evaluate_model(model_path: str, device: str = None, batch_size: int = 32):
    """Evaluate a trained model and print metrics."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = CapsuleNetwork(in_channels=1, num_classes=NUM_CLASSES)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"[Eval] Loaded model from {model_path}")
    else:
        print(f"[Eval] WARNING: Model not found at {model_path}. Using random weights.")
    
    model.to(device)
    model.eval()
    
    # Load test data
    _, test_loader = get_data_loaders(batch_size=batch_size)
    
    if len(test_loader.dataset) == 0:
        print("[Eval] ERROR: No test data found.")
        sys.exit(1)
    
    # Evaluate
    all_preds = []
    all_true = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            class_probs, _ = model(images)
            
            preds = class_probs.argmax(dim=1).cpu().numpy()
            true = labels.argmax(dim=1).cpu().numpy()
            
            all_preds.extend(preds)
            all_true.extend(true)
    
    all_preds = np.array(all_preds)
    all_true = np.array(all_true)
    
    # Overall accuracy
    accuracy = (all_preds == all_true).mean() * 100
    print(f"\n{'='*60}")
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print(f"Total test samples: {len(all_true)}")
    print(f"{'='*60}\n")
    
    # Per-class metrics
    print(f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 56)
    
    for idx, class_name in enumerate(SIGN_CLASSES):
        true_pos = ((all_preds == idx) & (all_true == idx)).sum()
        false_pos = ((all_preds == idx) & (all_true != idx)).sum()
        false_neg = ((all_preds != idx) & (all_true == idx)).sum()
        support = (all_true == idx).sum()
        
        precision = true_pos / max(true_pos + false_pos, 1)
        recall = true_pos / max(true_pos + false_neg, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        
        print(f"{class_name:<12} {precision:>10.4f} {recall:>10.4f} {f1:>10.4f} {support:>10}")
    
    # Confusion matrix (abbreviated for top misclassifications)
    print(f"\n{'='*60}")
    print("Top Misclassifications:")
    print(f"{'='*60}")
    
    misclass = defaultdict(int)
    for pred, true in zip(all_preds, all_true):
        if pred != true:
            misclass[(SIGN_CLASSES[true], SIGN_CLASSES[pred])] += 1
    
    for (true_cls, pred_cls), count in sorted(misclass.items(), key=lambda x: -x[1])[:10]:
        print(f"  {true_cls} -> {pred_cls}: {count} times")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained CapsNet model")
    parser.add_argument("--model-path", type=str,
                        default=os.path.join(os.path.dirname(__file__), "capsnet_sign_language.pth"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    
    evaluate_model(args.model_path, args.device, args.batch_size)


if __name__ == "__main__":
    main()
