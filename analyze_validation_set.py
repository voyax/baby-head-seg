#!/usr/bin/env python3
"""
Analyze validation set data quality
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

def analyze_validation_samples():
    """
    Analyze the data quality of validation set samples
    """
    # Read data split information
    with open('data/processed/data_split.json', 'r') as f:
        data_split = json.load(f)
    
    val_ids = data_split['val']
    print(f"Validation set sample IDs: {val_ids}")
    
    source_dir = Path('data/source')
    mask_dir = Path('data/masks')
    
    print("\n=== Validation Set Sample Analysis ===")
    
    mask_stats = []
    
    for sample_id in val_ids:
        print(f"\nSample {sample_id}:")
        
        # Find image files
        image_files = list(source_dir.glob(f"{sample_id}.*"))
        image_files = [f for f in image_files if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
        
        if not image_files:
            print(f"  ❌ Image file not found")
            continue
            
        image_path = image_files[0]
        mask_path = mask_dir / f"{sample_id}_mask.png"
        
        if not mask_path.exists():
            print(f"  ❌ Mask file not found: {mask_path}")
            continue
        
        # Read image and mask
        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            print(f"  ❌ Cannot read image: {image_path}")
            continue
            
        if mask is None:
            print(f"  ❌ Cannot read mask: {mask_path}")
            continue
        
        print(f"  ✅ Image size: {image.shape}")
        print(f"  ✅ Mask size: {mask.shape}")
        
        # Analyze mask statistics
        mask_binary = (mask > 128).astype(np.uint8)
        total_pixels = mask.shape[0] * mask.shape[1]
        foreground_pixels = np.sum(mask_binary)
        background_pixels = total_pixels - foreground_pixels
        foreground_ratio = foreground_pixels / total_pixels
        
        print(f"  📊 Total pixels: {total_pixels}")
        print(f"  📊 Foreground pixels: {foreground_pixels}")
        print(f"  📊 Background pixels: {background_pixels}")
        print(f"  📊 Foreground ratio: {foreground_ratio:.4f} ({foreground_ratio*100:.2f}%)")
        
        # Analyze mask value distribution
        unique_values = np.unique(mask)
        print(f"  📊 Mask unique values: {unique_values}")
        print(f"  📊 Mask value range: [{mask.min()}, {mask.max()}]")
        
        # Check if mask is purely binary
        is_binary = len(unique_values) <= 2
        print(f"  📊 Is binary mask: {is_binary}")
        
        # Analyze connected components
        num_labels, labels = cv2.connectedComponents(mask_binary)
        print(f"  📊 Number of connected components: {num_labels - 1}")
        
        mask_stats.append({
            'id': sample_id,
            'total_pixels': total_pixels,
            'foreground_pixels': foreground_pixels,
            'foreground_ratio': foreground_ratio,
            'unique_values': unique_values.tolist(),
            'is_binary': is_binary,
            'connected_components': num_labels - 1
        })
    
    # Overall statistics
    print("\n=== Validation Set Overall Statistics ===")
    if mask_stats:
        foreground_ratios = [s['foreground_ratio'] for s in mask_stats]
        print(f"Foreground ratio statistics:")
        print(f"  Mean: {np.mean(foreground_ratios):.4f}")
        print(f"  Standard deviation: {np.std(foreground_ratios):.4f}")
        print(f"  Minimum: {np.min(foreground_ratios):.4f}")
        print(f"  Maximum: {np.max(foreground_ratios):.4f}")
        
        # Check for abnormal samples
        print(f"\nAnomaly detection:")
        for stat in mask_stats:
            if stat['foreground_ratio'] < 0.1:
                print(f"  ⚠️  Sample {stat['id']}: foreground ratio too low ({stat['foreground_ratio']:.4f})")
            elif stat['foreground_ratio'] > 0.8:
                print(f"  ⚠️  Sample {stat['id']}: foreground ratio too high ({stat['foreground_ratio']:.4f})")
            
            if not stat['is_binary']:
                print(f"  ⚠️  Sample {stat['id']}: non-binary mask")
            
            if stat['connected_components'] > 5:
                print(f"  ⚠️  Sample {stat['id']}: too many connected components ({stat['connected_components']})")
    
    # Visualize validation set samples
    visualize_validation_samples(val_ids, mask_stats)
    
    return mask_stats

def visualize_validation_samples(val_ids, mask_stats):
    """
    Visualize validation set samples
    """
    source_dir = Path('data/source')
    mask_dir = Path('data/masks')
    output_dir = Path('outputs/validation_analysis')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, len(val_ids), figsize=(4*len(val_ids), 8))
    if len(val_ids) == 1:
        axes = axes.reshape(-1, 1)
    
    for i, sample_id in enumerate(val_ids):
        # Find image files
        image_files = list(source_dir.glob(f"{sample_id}.*"))
        image_files = [f for f in image_files if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
        
        if not image_files:
            continue
            
        image_path = image_files[0]
        mask_path = mask_dir / f"{sample_id}_mask.png"
        
        if not mask_path.exists():
            continue
        
        # Read image and mask
        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        if image is None or mask is None:
            continue
        
        # Convert color space
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Display original image
        axes[0, i].imshow(image_rgb)
        axes[0, i].set_title(f'Sample {sample_id}\n(Original)')
        axes[0, i].axis('off')
        
        # Display mask
        axes[1, i].imshow(mask, cmap='gray')
        stat = next((s for s in mask_stats if s['id'] == sample_id), None)
        if stat:
            title = f'Mask\nFG: {stat["foreground_ratio"]:.3f}'
        else:
            title = 'Mask'
        axes[1, i].set_title(title)
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'validation_samples.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nVisualization results saved to: {output_dir}/validation_samples.png")

def compare_train_val_distribution():
    """
    Compare the distribution of training and validation sets
    """
    with open('data/processed/data_split.json', 'r') as f:
        data_split = json.load(f)
    
    train_ids = data_split['train']
    val_ids = data_split['val']
    
    def get_foreground_ratios(sample_ids):
        ratios = []
        mask_dir = Path('data/masks')
        
        for sample_id in sample_ids:
            mask_path = mask_dir / f"{sample_id}_mask.png"
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    mask_binary = (mask > 128).astype(np.uint8)
                    total_pixels = mask.shape[0] * mask.shape[1]
                    foreground_pixels = np.sum(mask_binary)
                    ratio = foreground_pixels / total_pixels
                    ratios.append(ratio)
        return ratios
    
    train_ratios = get_foreground_ratios(train_ids)
    val_ratios = get_foreground_ratios(val_ids)
    
    print("\n=== 训练集 vs 验证集分布比较 ===")
    print(f"训练集前景比例: 均值={np.mean(train_ratios):.4f}, 标准差={np.std(train_ratios):.4f}")
    print(f"验证集前景比例: 均值={np.mean(val_ratios):.4f}, 标准差={np.std(val_ratios):.4f}")
    
    # 可视化分布
    plt.figure(figsize=(10, 6))
    plt.hist(train_ratios, bins=10, alpha=0.7, label=f'Train (n={len(train_ratios)})', density=True)
    plt.hist(val_ratios, bins=10, alpha=0.7, label=f'Val (n={len(val_ratios)})', density=True)
    plt.xlabel('Foreground Ratio')
    plt.ylabel('Density')
    plt.title('Distribution of Foreground Ratios: Train vs Val')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_dir = Path('outputs/validation_analysis')
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / 'train_val_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"分布比较图已保存到: {output_dir}/train_val_distribution.png")
    
    return train_ratios, val_ratios

if __name__ == '__main__':
    print("开始分析验证集数据质量...")
    mask_stats = analyze_validation_samples()
    train_ratios, val_ratios = compare_train_val_distribution()
    
    # 保存分析结果
    output_dir = Path('outputs/validation_analysis')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    analysis_result = {
        'validation_stats': mask_stats,
        'train_foreground_ratios': train_ratios,
        'val_foreground_ratios': val_ratios,
        'summary': {
            'train_mean': float(np.mean(train_ratios)),
            'train_std': float(np.std(train_ratios)),
            'val_mean': float(np.mean(val_ratios)),
            'val_std': float(np.std(val_ratios))
        }
    }
    
    with open(output_dir / 'validation_analysis.json', 'w') as f:
        json.dump(analysis_result, f, indent=2)
    
    print(f"\n分析结果已保存到: {output_dir}/validation_analysis.json")