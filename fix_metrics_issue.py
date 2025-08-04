#!/usr/bin/env python3
"""
Fix metrics calculation issues
"""

import torch
import torch.nn as nn

class FixedSegmentationMetrics:
    """
    Fixed segmentation evaluation metrics
    """
    
    def __init__(self, threshold: float = 0.5, smooth: float = 1e-6):
        self.threshold = threshold
        self.smooth = smooth
    
    def dice_coefficient(self, pred, target):
        """
        Dice coefficient - Fixed version
        """
        # If pred is logits, apply sigmoid; if already probabilities, use directly
        if pred.min() < 0 or pred.max() > 1:
            pred = torch.sigmoid(pred)
        
        # Apply threshold
        pred_binary = (pred > self.threshold).float()
        
        # Calculate Dice for each sample, then take average
        batch_size = pred.shape[0]
        dice_scores = []
        
        for i in range(batch_size):
            pred_i = pred_binary[i].view(-1)
            target_i = target[i].view(-1)
            
            intersection = (pred_i * target_i).sum()
            union = pred_i.sum() + target_i.sum()
            
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice.item())
        
        return sum(dice_scores) / len(dice_scores)
    
    def iou_score(self, pred, target):
        """
        IoU score - Fixed version
        """
        # If pred is logits, apply sigmoid; if already probabilities, use directly
        if pred.min() < 0 or pred.max() > 1:
            pred = torch.sigmoid(pred)
        
        # Apply threshold
        pred_binary = (pred > self.threshold).float()
        
        # Calculate IoU for each sample, then take average
        batch_size = pred.shape[0]
        iou_scores = []
        
        for i in range(batch_size):
            pred_i = pred_binary[i].view(-1)
            target_i = target[i].view(-1)
            
            intersection = (pred_i * target_i).sum()
            union = pred_i.sum() + target_i.sum() - intersection
            
            iou = (intersection + self.smooth) / (union + self.smooth)
            iou_scores.append(iou.item())
        
        return sum(iou_scores) / len(iou_scores)

def test_fixed_metrics():
    """
    Test fixed metrics calculation
    """
    print("=== Test fixed metrics calculation ===")
    
    original_metrics = SegmentationMetrics()
    fixed_metrics = FixedSegmentationMetrics()
    
    # Create test data
    batch_size = 2
    height, width = 4, 4
    
    # Test 1: Perfect match
    pred1 = torch.ones(batch_size, 1, height, width) * 0.9
    target1 = torch.ones(batch_size, 1, height, width)
    
    print("\nTest 1 (Perfect match):")
    print(f"  Original - Dice: {original_metrics.dice_coefficient(pred1, target1):.4f}, IoU: {original_metrics.iou_score(pred1, target1):.4f}")
    print(f"  Fixed - Dice: {fixed_metrics.dice_coefficient(pred1, target1):.4f}, IoU: {fixed_metrics.iou_score(pred1, target1):.4f}")
    
    # Test 2: Complete mismatch
    pred2 = torch.zeros(batch_size, 1, height, width)
    target2 = torch.ones(batch_size, 1, height, width)
    
    print("\nTest 2 (Complete mismatch):")
    print(f"  Original - Dice: {original_metrics.dice_coefficient(pred2, target2):.4f}, IoU: {original_metrics.iou_score(pred2, target2):.4f}")
    print(f"  Fixed - Dice: {fixed_metrics.dice_coefficient(pred2, target2):.4f}, IoU: {fixed_metrics.iou_score(pred2, target2):.4f}")
    
    # Test 3: Different predictions, same target
    target3 = torch.ones(batch_size, 1, height, width)
    pred3a = torch.ones(batch_size, 1, height, width) * 0.3  # Below threshold
    pred3b = torch.ones(batch_size, 1, height, width) * 0.7  # Above threshold
    
    print("\nTest 3a (Low prediction 0.3):")
    print(f"  Original - Dice: {original_metrics.dice_coefficient(pred3a, target3):.4f}, IoU: {original_metrics.iou_score(pred3a, target3):.4f}")
    print(f"  Fixed - Dice: {fixed_metrics.dice_coefficient(pred3a, target3):.4f}, IoU: {fixed_metrics.iou_score(pred3a, target3):.4f}")
    
    print("\nTest 3b (High prediction 0.7):")
    print(f"  Original - Dice: {original_metrics.dice_coefficient(pred3b, target3):.4f}, IoU: {original_metrics.iou_score(pred3b, target3):.4f}")
    print(f"  Fixed - Dice: {fixed_metrics.dice_coefficient(pred3b, target3):.4f}, IoU: {fixed_metrics.iou_score(pred3b, target3):.4f}")
    
    # Test 4: Partial match
    pred4 = torch.zeros(batch_size, 1, height, width)
    pred4[:, :, :2, :2] = 0.8  # Partial region high prediction
    target4 = torch.zeros(batch_size, 1, height, width)
    target4[:, :, :3, :3] = 1.0  # Slightly larger target region
    
    print("\nTest 4 (Partial match):")
    print(f"  Original - Dice: {original_metrics.dice_coefficient(pred4, target4):.4f}, IoU: {original_metrics.iou_score(pred4, target4):.4f}")
    print(f"  Fixed - Dice: {fixed_metrics.dice_coefficient(pred4, target4):.4f}, IoU: {fixed_metrics.iou_score(pred4, target4):.4f}")

class SegmentationMetrics:
    """
    Original segmentation evaluation metrics (problematic version)
    """
    
    def __init__(self, threshold: float = 0.5, smooth: float = 1e-6):
        self.threshold = threshold
        self.smooth = smooth
    
    def dice_coefficient(self, pred, target):
        """
        Dice coefficient
        """
        pred = (torch.sigmoid(pred) > self.threshold).float()
        
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return dice.item()
    
    def iou_score(self, pred, target):
        """
        IoU score
        """
        pred = (torch.sigmoid(pred) > self.threshold).float()
        
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum() - intersection
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        return iou.item()

if __name__ == "__main__":
    test_fixed_metrics()