#!/usr/bin/env python3
"""
Model inference script
"""

import os
import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from model import BabyHeadSegmentationModel
from utils import load_config, load_checkpoint

# Use default English font configuration
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False


class BabyHeadPredictor:
    """
    Baby head segmentation predictor
    """
    
    def __init__(self, model_path, config_path=None, device=None):
        """
        Args:
            model_path: Model checkpoint path
            config_path: Configuration file path
            device: Computing device
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load configuration
        if config_path:
            self.config = load_config(config_path)
        else:
            # Try to load configuration from checkpoint
            checkpoint = torch.load(model_path, map_location='cpu')
            self.config = checkpoint.get('config', self._get_default_config())
        
        # Create model
        self.model = BabyHeadSegmentationModel(
            architecture=self.config['model']['architecture'],
            encoder_name=self.config['model']['encoder_name'],
            encoder_weights='imagenet',  # Use pretrained weights for inference
            in_channels=self.config['model']['in_channels'],
            classes=self.config['model']['classes'],
            activation=self.config['model']['activation']
        ).to(self.device)
        
        # Load model weights
        self.load_model(model_path)
        
        # Set to evaluation mode
        self.model.eval()
        
        # Create preprocessing transforms
        self.image_size = tuple(self.config['model']['image_size'])
        self.transform = self._create_transform()
        
        print(f"Predictor initialized")
        print(f"  Device: {self.device}")
        print(f"  Model architecture: {self.config['model']['architecture']}")
        print(f"  Encoder: {self.config['model']['encoder_name']}")
        print(f"  Image size: {self.image_size}")
    
    def _get_default_config(self):
        """
        Get default configuration
        """
        return {
            'model': {
                'architecture': 'UNet',
                'encoder_name': 'resnet34',
                'in_channels': 3,
                'classes': 1,
                'activation': 'sigmoid',
                'image_size': [512, 512]
            }
        }
    
    def _create_transform(self):
        """
        Create preprocessing transforms
        """
        return A.Compose([
            A.Resize(height=self.image_size[0], width=self.image_size[1]),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    
    def load_model(self, model_path):
        """
        Load model weights
        """
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        print(f"Model weights loaded: {model_path}")
    
    def preprocess_image(self, image):
        """
        Preprocess image
        """
        if isinstance(image, (str, Path)):
            # Load image from file path
            image = cv2.imread(str(image))
            if image is None:
                raise ValueError(f"Cannot read image: {image}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Save original size
        original_size = image.shape[:2]  # (height, width)
        
        # Apply transforms
        transformed = self.transform(image=image)
        tensor_image = transformed['image'].unsqueeze(0)  # Add batch dimension
        
        return tensor_image, original_size
    
    def postprocess_mask(self, mask_tensor, original_size, threshold=0.5):
        """
        Postprocess mask
        """
        # Remove batch dimension and convert to numpy
        mask = mask_tensor.squeeze(0).squeeze(0).cpu().numpy()
        
        # Resize to original size
        mask_resized = cv2.resize(mask, (original_size[1], original_size[0]))
        
        # Binarize
        binary_mask = (mask_resized > threshold).astype(np.uint8) * 255
        
        return mask_resized, binary_mask
    
    def predict(self, image, threshold=0.5, return_confidence=False):
        """
        Predict single image
        
        Args:
            image: Input image (numpy array or file path)
            threshold: Binarization threshold
            return_confidence: Whether to return confidence map
        
        Returns:
            If return_confidence=True: (binary_mask, confidence_map)
            Otherwise: binary_mask
        """
        # Preprocess
        tensor_image, original_size = self.preprocess_image(image)
        tensor_image = tensor_image.to(self.device)
        
        # Inference
        with torch.no_grad():
            output = self.model(tensor_image)
        
        # Postprocess
        confidence_map, binary_mask = self.postprocess_mask(output, original_size, threshold)
        
        if return_confidence:
            return binary_mask, confidence_map
        else:
            return binary_mask
    
    def predict_batch(self, image_paths, output_dir, threshold=0.5, save_visualization=True):
        """
        Batch prediction
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        viz_dir = None
        if save_visualization:
            viz_dir = output_dir / 'visualizations'
            viz_dir.mkdir(exist_ok=True)
        
        results = []
        
        for img_path in image_paths:
            img_path = Path(img_path)
            print(f"Processing: {img_path.name}")
            
            try:
                # Predict
                binary_mask, confidence_map = self.predict(
                    img_path, threshold=threshold, return_confidence=True
                )
                
                # Save mask
                mask_path = output_dir / f"{img_path.stem}_pred_mask.png"
                cv2.imwrite(str(mask_path), binary_mask)
                
                # Save confidence map
                conf_path = output_dir / f"{img_path.stem}_confidence.png"
                conf_vis = (confidence_map * 255).astype(np.uint8)
                cv2.imwrite(str(conf_path), conf_vis)
                
                # Save visualization
                viz_path = None
                if save_visualization and viz_dir is not None:
                    viz_path = viz_dir / f"{img_path.stem}_visualization.png"
                    self.save_visualization(
                        img_path, binary_mask, confidence_map, viz_path
                    )
                
                results.append({
                    'image_path': str(img_path),
                    'mask_path': str(mask_path),
                    'confidence_path': str(conf_path),
                    'visualization_path': str(viz_path) if viz_path else None
                })
                
            except Exception as e:
                print(f"Error processing {img_path.name}: {e}")
                results.append({
                    'image_path': str(img_path),
                    'error': str(e)
                })
        
        return results
    
    def save_visualization(self, image_path, binary_mask, confidence_map, save_path):
        """
        Save visualization results
        """
        # Read original image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create visualization
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Confidence map
        axes[1].imshow(confidence_map, cmap='hot', vmin=0, vmax=1)
        axes[1].set_title('Confidence Map')
        axes[1].axis('off')
        
        # Binary mask
        axes[2].imshow(binary_mask, cmap='gray')
        axes[2].set_title('Predicted Mask')
        axes[2].axis('off')
        
        # Overlay display
        overlay = image.copy()
        mask_colored = np.zeros_like(image)
        mask_colored[:, :, 0] = binary_mask  # Red channel
        overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
        
        axes[3].imshow(overlay)
        axes[3].set_title('Overlay')
        axes[3].axis('off')
        
        plt.tight_layout()
        plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
        plt.close()
    
    def calculate_metrics(self, pred_mask, gt_mask, threshold=0.5):
        """
        Calculate prediction metrics
        """
        # Ensure masks are binary
        pred_binary = (pred_mask > threshold).astype(np.uint8)
        gt_binary = (gt_mask > 128).astype(np.uint8)
        
        # Calculate basic metrics
        tp = np.sum((pred_binary == 1) & (gt_binary == 1))
        fp = np.sum((pred_binary == 1) & (gt_binary == 0))
        fn = np.sum((pred_binary == 0) & (gt_binary == 1))
        tn = np.sum((pred_binary == 0) & (gt_binary == 0))
        
        # Calculate metrics
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        
        dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)
        accuracy = (tp + tn) / (tp + fp + fn + tn + 1e-8)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'dice': dice,
            'iou': iou,
            'accuracy': accuracy
        }


def main():
    parser = argparse.ArgumentParser(description='Baby head segmentation model inference')
    parser.add_argument('--model', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--config', type=str, help='Configuration file path')
    parser.add_argument('--input', type=str, required=True, help='Input image path or directory')
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--threshold', type=float, default=0.5, help='Binarization threshold')
    parser.add_argument('--device', type=str, help='Computing device')
    parser.add_argument('--no_viz', action='store_true', help='Do not save visualization results')
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = BabyHeadPredictor(
        model_path=args.model,
        config_path=args.config,
        device=args.device
    )
    
    # Process input
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single image
        print(f"Processing single image: {input_path}")
        
        binary_mask, confidence_map = predictor.predict(
            input_path, threshold=args.threshold, return_confidence=True
        )
        
        # Save results
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        mask_path = output_dir / f"{input_path.stem}_pred_mask.png"
        cv2.imwrite(str(mask_path), binary_mask)
        
        conf_path = output_dir / f"{input_path.stem}_confidence.png"
        conf_vis = (confidence_map * 255).astype(np.uint8)
        cv2.imwrite(str(conf_path), conf_vis)
        
        if not args.no_viz:
            viz_path = output_dir / f"{input_path.stem}_visualization.png"
            predictor.save_visualization(
                input_path, binary_mask, confidence_map, viz_path
            )
        
        print(f"Results saved to: {output_dir}")
        
    elif input_path.is_dir():
        # Batch processing
        print(f"Batch processing directory: {input_path}")
        
        # Find all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']:
            image_files.extend(input_path.glob(ext))
        
        if not image_files:
            print(f"No image files found in {input_path}")
            return
        
        print(f"Found {len(image_files)} image files")
        
        # Batch prediction
        results = predictor.predict_batch(
            image_files,
            args.output,
            threshold=args.threshold,
            save_visualization=not args.no_viz
        )
        
        # Save results summary
        import json
        summary_path = Path(args.output) / 'prediction_summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"Batch processing completed, results saved to: {args.output}")
        
    else:
        print(f"Input path does not exist: {input_path}")


if __name__ == '__main__':
    main()