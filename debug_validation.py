#!/usr/bin/env python3
"""
Debug the issue of unchanging validation set IoU
"""

import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from src.utils import load_config
from src.model import create_model, SegmentationMetrics
from src.dataset import create_data_loaders

def debug_validation_issue():
    """
    Debug the issue of unchanging validation set IoU
    """
    # Load configuration
    config = load_config('config/train_config.yaml')
    
    # Create model
    device = torch.device('cpu')
    model = create_model(config).to(device)
    
    # Load best model weights
    checkpoint_path = Path('outputs/train/checkpoint_best.pth')
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model weights: {checkpoint_path}")
    else:
        print("Model weights not found, using randomly initialized model")
    
    # Create data loaders
    data_loaders, datasets = create_data_loaders(config)
    val_loader = data_loaders['val']
    
    print(f"Validation set information:")
    print(f"  Number of batches: {len(val_loader)}")
    print(f"  Number of samples: {len(val_loader.dataset)}")
    print(f"  Batch size: {val_loader.batch_size}")
    
    # Create evaluation metrics
    metrics = SegmentationMetrics()
    
    model.eval()
    
    print("\nAnalyzing each validation sample:")
    
    all_predictions = []
    all_targets = []
    all_dice_scores = []
    all_iou_scores = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            print(f"\nBatch {batch_idx + 1}:")
            print(f"  Image shape: {images.shape}")
            print(f"  Mask shape: {masks.shape}")
            
            # Forward pass
            outputs = model(images)
            print(f"  Output shape: {outputs.shape}")
            
            # Analyze each sample
            for sample_idx in range(images.shape[0]):
                sample_output = outputs[sample_idx:sample_idx+1]
                sample_mask = masks[sample_idx:sample_idx+1]
                
                # Calculate metrics
                dice = metrics.dice_coefficient(sample_output, sample_mask)
                iou = metrics.iou_score(sample_output, sample_mask)
                
                print(f"    Sample {sample_idx + 1}: Dice={dice:.4f}, IoU={iou:.4f}")
                
                # Analyze prediction results
                pred_sigmoid = torch.sigmoid(sample_output)
                pred_binary = (pred_sigmoid > 0.5).float()
                
                # Statistical information
                target_pixels = sample_mask.sum().item()
                pred_pixels = pred_binary.sum().item()
                intersection = (pred_binary * sample_mask).sum().item()
                
                print(f"      Target pixels: {target_pixels}")
                print(f"      Predicted pixels: {pred_pixels}")
                print(f"      Intersection pixels: {intersection}")
                print(f"      Prediction probability range: [{pred_sigmoid.min().item():.4f}, {pred_sigmoid.max().item():.4f}]")
                print(f"      Prediction probability mean: {pred_sigmoid.mean().item():.4f}")
                
                all_predictions.append(pred_binary.cpu().numpy())
                all_targets.append(sample_mask.cpu().numpy())
                all_dice_scores.append(dice)
                all_iou_scores.append(iou)
    
    print(f"\nOverall statistics:")
    print(f"  Average Dice: {np.mean(all_dice_scores):.4f}")
    print(f"  Average IoU: {np.mean(all_iou_scores):.4f}")
    print(f"  Dice standard deviation: {np.std(all_dice_scores):.4f}")
    print(f"  IoU standard deviation: {np.std(all_iou_scores):.4f}")
    
    # Check if prediction results are completely identical
    print(f"\nPrediction result analysis:")
    for i in range(len(all_predictions)):
        pred_sum = np.sum(all_predictions[i])
        target_sum = np.sum(all_targets[i])
        print(f"  Sample {i+1}: predicted pixels={pred_sum}, target pixels={target_sum}")
    
    # Check if all predictions are the same
    if len(all_predictions) > 1:
        first_pred = all_predictions[0]
        all_same = all(np.array_equal(first_pred, pred) for pred in all_predictions[1:])
        print(f"  Are all prediction results the same: {all_same}")
    
    # Save some samples for visualization
    save_sample_visualizations(all_predictions, all_targets, all_dice_scores, all_iou_scores)

def save_sample_visualizations(predictions, targets, dice_scores, iou_scores):
    """
    Save sample visualization results
    """
    output_dir = Path('outputs/debug')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i, (pred, target, dice, iou) in enumerate(zip(predictions, targets, dice_scores, iou_scores)):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Target mask
        axes[0].imshow(target.squeeze(), cmap='gray')
        axes[0].set_title(f'Target Mask')
        axes[0].axis('off')
        
        # Predicted mask
        axes[1].imshow(pred.squeeze(), cmap='gray')
        axes[1].set_title(f'Predicted Mask')
        axes[1].axis('off')
        
        # Overlap display
        overlap = np.zeros((*target.squeeze().shape, 3))
        overlap[:, :, 0] = target.squeeze()  # Red: target
        overlap[:, :, 1] = pred.squeeze()    # Green: prediction
        axes[2].imshow(overlap)
        axes[2].set_title(f'Overlap (Red: Target, Green: Pred)')
        axes[2].axis('off')
        
        plt.suptitle(f'Sample {i+1}: Dice={dice:.4f}, IoU={iou:.4f}')
        plt.tight_layout()
        plt.savefig(output_dir / f'sample_{i+1}_debug.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"\nVisualization results saved to: {output_dir}")

if __name__ == '__main__':
    debug_validation_issue()