#!/usr/bin/env python3
"""
Segmentation model definition
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Optional, Dict, Any


class BabyHeadSegmentationModel(nn.Module):
    """
    Baby head segmentation model
    Based on segmentation-models-pytorch
    """
    
    def __init__(self, 
                 architecture: str = 'UNet',
                 encoder_name: str = 'resnet34',
                 encoder_weights: str = 'imagenet',
                 in_channels: int = 3,
                 classes: int = 1,
                 activation: Optional[str] = 'sigmoid'):
        """
        Args:
            architecture: Model architecture ('UNet', 'UNet++', 'DeepLabV3', 'DeepLabV3+', 'FPN', 'PSPNet')
            encoder_name: Encoder name ('resnet34', 'resnet50', 'efficientnet-b0', etc.)
            encoder_weights: Pretrained weights ('imagenet', None)
            in_channels: Number of input channels
            classes: Number of output classes
            activation: Activation function
        """
        super().__init__()
        
        self.architecture = architecture
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.in_channels = in_channels
        self.classes = classes
        self.activation = activation
        
        # Create model
        self.model = self._create_model()
    
    def _create_model(self):
        """
        Create segmentation model
        """
        model_params = {
            'encoder_name': self.encoder_name,
            'encoder_weights': self.encoder_weights,
            'in_channels': self.in_channels,
            'classes': self.classes,
            'activation': self.activation
        }
        
        if self.architecture == 'UNet':
            return smp.Unet(**model_params)
        elif self.architecture == 'UNet++':
            return smp.UnetPlusPlus(**model_params)
        elif self.architecture == 'DeepLabV3':
            return smp.DeepLabV3(**model_params)
        elif self.architecture == 'DeepLabV3+':
            return smp.DeepLabV3Plus(**model_params)
        elif self.architecture == 'FPN':
            return smp.FPN(**model_params)
        elif self.architecture == 'PSPNet':
            return smp.PSPNet(**model_params)
        elif self.architecture == 'Linknet':
            return smp.Linknet(**model_params)
        elif self.architecture == 'MAnet':
            return smp.MAnet(**model_params)
        else:
            raise ValueError(f"Unsupported architecture: {self.architecture}")
    
    def forward(self, x):
        """
        Forward propagation
        """
        return self.model(x)
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'architecture': self.architecture,
            'encoder_name': self.encoder_name,
            'encoder_weights': self.encoder_weights,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024)  # Assuming float32
        }


class SegmentationLoss(nn.Module):
    """
    Segmentation loss function combination
    """
    
    def __init__(self, 
                 loss_type: str = 'bce_dice',
                 dice_weight: float = 0.5,
                 bce_weight: float = 0.5,
                 focal_alpha: float = 0.25,
                 focal_gamma: float = 2.0,
                 smooth: float = 1e-6):
        """
        Args:
            loss_type: Loss type ('bce', 'dice', 'bce_dice', 'focal', 'focal_dice')
            dice_weight: Dice loss weight
            bce_weight: BCE loss weight
            focal_alpha: Focal Loss alpha parameter
            focal_gamma: Focal Loss gamma parameter
            smooth: Smoothing parameter
        """
        super().__init__()
        
        self.loss_type = loss_type
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.smooth = smooth
        
        # Initialize loss functions
        self.bce_loss = nn.BCEWithLogitsLoss()
    
    def dice_loss(self, pred, target):
        """
        Dice loss
        """
        pred = torch.sigmoid(pred)
        
        # Flatten tensors
        pred = pred.view(-1)
        target = target.view(-1)
        
        # Calculate Dice coefficient
        intersection = (pred * target).sum()
        dice_coeff = (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice_coeff
    
    def focal_loss(self, pred, target):
        """
        Focal Loss
        """
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.focal_alpha * (1 - pt) ** self.focal_gamma * bce_loss
        
        return focal_loss.mean()
    
    def forward(self, pred, target):
        """
        Calculate loss
        """
        if self.loss_type == 'bce':
            return self.bce_loss(pred, target)
        
        elif self.loss_type == 'dice':
            return self.dice_loss(pred, target)
        
        elif self.loss_type == 'bce_dice':
            bce = self.bce_loss(pred, target)
            dice = self.dice_loss(pred, target)
            return self.bce_weight * bce + self.dice_weight * dice
        
        elif self.loss_type == 'focal':
            return self.focal_loss(pred, target)
        
        elif self.loss_type == 'focal_dice':
            focal = self.focal_loss(pred, target)
            dice = self.dice_loss(pred, target)
            return self.bce_weight * focal + self.dice_weight * dice
        
        else:
            raise ValueError(f"Unsupported loss type: {self.loss_type}")


class SegmentationMetrics:
    """
    Segmentation evaluation metrics
    """
    
    def __init__(self, threshold: float = 0.5, smooth: float = 1e-6):
        self.threshold = threshold
        self.smooth = smooth
    
    def dice_coefficient(self, pred, target):
        """
        Dice coefficient - Vectorized version
        """
        # If pred is logits, apply sigmoid; if already probabilities, use directly
        if pred.min() < 0 or pred.max() > 1:
            pred = torch.sigmoid(pred)
        
        # Apply threshold
        pred_binary = (pred > self.threshold).float()
        
        # Flatten spatial dimensions but keep batch dimension
        # Shape: [batch_size, -1]
        pred_flat = pred_binary.view(pred_binary.shape[0], -1)
        target_flat = target.view(target.shape[0], -1)
        
        # Vectorized calculation across batch
        intersection = (pred_flat * target_flat).sum(dim=1)  # [batch_size]
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)  # [batch_size]
        
        # Calculate Dice coefficient for each sample
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        # Return mean across batch
        return dice.mean().item()
    
    def iou_score(self, pred, target):
        """
        IoU score - Vectorized version
        """
        # If pred is logits, apply sigmoid; if already probabilities, use directly
        if pred.min() < 0 or pred.max() > 1:
            pred = torch.sigmoid(pred)
        
        # Apply threshold
        pred_binary = (pred > self.threshold).float()
        
        # Flatten spatial dimensions but keep batch dimension
        # Shape: [batch_size, -1]
        pred_flat = pred_binary.view(pred_binary.shape[0], -1)
        target_flat = target.view(target.shape[0], -1)
        
        # Vectorized calculation across batch
        intersection = (pred_flat * target_flat).sum(dim=1)  # [batch_size]
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection  # [batch_size]
        
        # Calculate IoU for each sample
        iou = (intersection + self.smooth) / (union + self.smooth)
        
        # Return mean across batch
        return iou.mean().item()
    
    def pixel_accuracy(self, pred, target):
        """
        Pixel accuracy - Vectorized version
        """
        pred = (torch.sigmoid(pred) > self.threshold).float()
        
        # Flatten spatial dimensions but keep batch dimension
        pred_flat = pred.view(pred.shape[0], -1)
        target_flat = target.view(target.shape[0], -1)
        
        # Calculate accuracy for each sample
        correct = (pred_flat == target_flat).sum(dim=1).float()  # [batch_size]
        total = target_flat.shape[1]  # number of pixels per sample
        
        accuracy = correct / total  # [batch_size]
        return accuracy.mean().item()
    
    def precision_recall(self, pred, target):
        """
        Precision and recall - Vectorized version
        """
        pred = (torch.sigmoid(pred) > self.threshold).float()
        
        # Flatten spatial dimensions but keep batch dimension
        pred_flat = pred.view(pred.shape[0], -1)
        target_flat = target.view(target.shape[0], -1)
        
        # Calculate TP, FP, FN for each sample
        tp = (pred_flat * target_flat).sum(dim=1)  # [batch_size]
        fp = (pred_flat * (1 - target_flat)).sum(dim=1)  # [batch_size]
        fn = ((1 - pred_flat) * target_flat).sum(dim=1)  # [batch_size]
        
        # Calculate precision and recall for each sample
        precision = (tp + self.smooth) / (tp + fp + self.smooth)
        recall = (tp + self.smooth) / (tp + fn + self.smooth)
        
        # Return mean across batch
        return precision.mean().item(), recall.mean().item()
    
    def f1_score(self, pred, target):
        """
        F1 score
        """
        precision, recall = self.precision_recall(pred, target)
        f1 = 2 * (precision * recall) / (precision + recall + self.smooth)
        return f1


def create_model(config):
    """
    Create model based on configuration
    """
    model = BabyHeadSegmentationModel(
        architecture=config['model']['architecture'],
        encoder_name=config['model']['encoder_name'],
        encoder_weights=config['model']['encoder_weights'],
        in_channels=config['model']['in_channels'],
        classes=config['model']['classes'],
        activation=config['model']['activation']
    )
    
    return model


def create_loss_function(config):
    """
    Create loss function based on configuration
    """
    loss_config = config['training']['loss']
    
    loss_fn = SegmentationLoss(
        loss_type=loss_config['type'],
        dice_weight=loss_config.get('dice_weight', 0.5),
        bce_weight=loss_config.get('bce_weight', 0.5),
        focal_alpha=loss_config.get('focal_alpha', 0.25),
        focal_gamma=loss_config.get('focal_gamma', 2.0),
        smooth=loss_config.get('smooth', 1e-6)
    )
    
    return loss_fn


def test_model():
    """
    Test model creation and forward propagation
    """
    # Create model
    model = BabyHeadSegmentationModel(
        architecture='UNet',
        encoder_name='resnet34',
        encoder_weights='imagenet'
    )
    
    # Print model information
    info = model.get_model_info()
    print("Model information:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Test forward propagation
    x = torch.randn(2, 3, 512, 512)
    with torch.no_grad():
        y = model(x)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    
    # Test loss function
    loss_fn = SegmentationLoss(loss_type='bce_dice')
    target = torch.randint(0, 2, (2, 1, 512, 512)).float()
    
    loss = loss_fn(y, target)
    print(f"Loss value: {loss.item():.4f}")
    
    # Test evaluation metrics
    metrics = SegmentationMetrics()
    dice = metrics.dice_coefficient(y, target)
    iou = metrics.iou_score(y, target)
    
    print(f"Dice coefficient: {dice:.4f}")
    print(f"IoU score: {iou:.4f}")


if __name__ == '__main__':
    test_model()