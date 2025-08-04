#!/usr/bin/env python3
"""
Test the correctness of IoU calculation
"""

import torch
import numpy as np
from src.model import SegmentationMetrics

def test_iou_calculation():
    """
    Test whether IoU calculation is correct
    """
    print("=== Testing IoU Calculation Correctness ===")
    
    metrics = SegmentationMetrics(threshold=0.5, smooth=1e-6)
    
    # Test 1: Perfect match case
    print("\nTest 1: Perfect match")
    target = torch.ones(1, 1, 4, 4)
    target[0, 0, :2, :2] = 0  # Top-left corner is 0, rest is 1
    
    # Create perfectly matching prediction (using logits)
    pred_perfect = torch.ones(1, 1, 4, 4) * 10  # High logits -> close to 1 after sigmoid
    pred_perfect[0, 0, :2, :2] = -10  # Low logits -> close to 0 after sigmoid
    
    iou_perfect = metrics.iou_score(pred_perfect, target)
    print(f"Perfect match IoU: {iou_perfect:.6f} (should be close to 1.0)")
    
    # Test 2: Complete mismatch case
    print("\nTest 2: Complete mismatch")
    pred_opposite = torch.ones(1, 1, 4, 4) * (-10)  # Low logits -> close to 0 after sigmoid
    pred_opposite[0, 0, :2, :2] = 10  # High logits -> close to 1 after sigmoid
    
    iou_opposite = metrics.iou_score(pred_opposite, target)
    print(f"Complete mismatch IoU: {iou_opposite:.6f} (should be close to 0.0)")
    
    # Test 3: Partial match case
    print("\nTest 3: Partial match")
    pred_partial = torch.ones(1, 1, 4, 4) * 10  # Most pixels are 1
    pred_partial[0, 0, 0, 0] = -10  # Only one pixel is 0
    
    iou_partial = metrics.iou_score(pred_partial, target)
    print(f"Partial match IoU: {iou_partial:.6f}")
    
    # Manual calculation for verification
    pred_binary = (torch.sigmoid(pred_partial) > 0.5).float()
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum() - intersection
    manual_iou = (intersection + 1e-6) / (union + 1e-6)
    print(f"Manual calculation IoU: {manual_iou.item():.6f}")
    
    print(f"\nPrediction binarization result:")
    print(pred_binary.squeeze())
    print(f"Target:")
    print(target.squeeze())
    print(f"Intersection: {intersection.item()}, Union: {union.item()}")
    
    # Test 4: Simulate situations that may occur during training
    print("\nTest 4: Simulate training scenarios")
    
    # Create a larger test case
    target_large = torch.zeros(1, 1, 10, 10)
    target_large[0, 0, 2:8, 2:8] = 1  # Middle 6x6 region is foreground
    
    # Simulate different prediction results
    predictions = [
        torch.randn(1, 1, 10, 10) * 0.5,  # Random prediction 1
        torch.randn(1, 1, 10, 10) * 0.5,  # Random prediction 2
        torch.randn(1, 1, 10, 10) * 0.5,  # Random prediction 3
    ]
    
    ious = []
    for i, pred in enumerate(predictions):
        iou = metrics.iou_score(pred, target_large)
        ious.append(iou)
        print(f"Random prediction {i+1} IoU: {iou:.6f}")
    
    print(f"\nIoU range: {min(ious):.6f} - {max(ious):.6f}")
    print(f"IoU standard deviation: {np.std(ious):.6f}")
    
    # Test 5: Check potential issues in validation set
    print("\nTest 5: Simulate validation set scenarios")
    
    # Create 5 similar but not identical target masks
    targets = []
    for i in range(5):
        target = torch.zeros(1, 1, 8, 8)
        # Create foreground regions of different sizes
        size = 2 + i  # From 2x2 to 6x6
        target[0, 0, 1:1+size, 1:1+size] = 1
        targets.append(target)
    
    # Use the same random prediction
    torch.manual_seed(42)  # Fix random seed
    pred_fixed = torch.randn(1, 1, 8, 8)
    
    print("IoU using same prediction on different targets:")
    for i, target in enumerate(targets):
        iou = metrics.iou_score(pred_fixed, target)
        fg_ratio = target.sum().item() / target.numel()
        print(f"Target {i+1}: foreground ratio={fg_ratio:.3f}, IoU={iou:.6f}")

if __name__ == '__main__':
    test_iou_calculation()