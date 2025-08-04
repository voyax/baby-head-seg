#!/usr/bin/env python3
"""
Data preprocessing script
Includes dataset splitting, statistical analysis, integrity checking and other functions
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

# Use default English font configuration
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd


def analyze_dataset(source_dir, mask_dir, output_dir):
    """
    Analyze dataset statistical information
    """
    source_dir = Path(source_dir)
    mask_dir = Path(mask_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect all image files
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(source_dir.glob(ext))
    
    if not image_files:
        print(f"No image files found in {source_dir}")
        return
    
    print(f"Analyzing {len(image_files)} image files...")
    
    # Statistical information
    stats = {
        'widths': [],
        'heights': [],
        'channels': [],
        'mask_ratios': [],
        'file_sizes': []  # MB
    }
    
    valid_pairs = []
    missing_masks = []
    
    for img_path in tqdm(image_files, desc="Analyzing images"):
        try:
            # Read image
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            h, w, c = img.shape
            stats['widths'].append(w)
            stats['heights'].append(h)
            stats['channels'].append(c)
            
            # File size (MB)
            file_size = img_path.stat().st_size / (1024 * 1024)
            stats['file_sizes'].append(file_size)
            
            # Check corresponding mask file
            base_name = img_path.stem
            mask_path = mask_dir / f"{base_name}_mask.png"
            
            if mask_path.exists():
                # Read mask and calculate area ratio
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    total_pixels = mask.shape[0] * mask.shape[1]
                    white_pixels = np.sum(mask > 128)
                    mask_ratio = white_pixels / total_pixels
                    stats['mask_ratios'].append(mask_ratio)
                    valid_pairs.append(base_name)
                else:
                    missing_masks.append(base_name)
            else:
                missing_masks.append(base_name)
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    # Calculate statistics
    statistics = {}
    for key, values in stats.items():
        if values:
            values = np.array(values)
            statistics[key] = {
                'mean': float(values.mean()),
                'std': float(values.std()),
                'min': float(values.min()),
                'max': float(values.max()),
                'median': float(np.median(values))
            }
    
    # Save statistical information
    stats_path = output_dir / 'image_statistics.json'
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(statistics, f, indent=2, ensure_ascii=False)
    
    # Data integrity report
    integrity_report = {
        'total_source_images': len(image_files),
        'total_masks': len(list(mask_dir.glob('*_mask.png'))),
        'matched_pairs': len(valid_pairs),
        'missing_masks': missing_masks,
        'missing_images': [],  # Can be extended to check missing images
        'image_ids': valid_pairs
    }
    
    integrity_path = output_dir / 'data_integrity.json'
    with open(integrity_path, 'w', encoding='utf-8') as f:
        json.dump(integrity_report, f, indent=2, ensure_ascii=False)
    
    # Generate visualization charts
    create_visualizations(statistics, output_dir)
    
    print(f"\nDataset analysis completed:")
    print(f"  Total images: {len(image_files)}")
    print(f"  Valid pairs: {len(valid_pairs)}")
    print(f"  Missing masks: {len(missing_masks)}")
    print(f"  Statistics saved to: {stats_path}")
    print(f"  Integrity report saved to: {integrity_path}")
    
    return valid_pairs


def create_visualizations(statistics, output_dir):
    """
    Create data statistics visualization charts
    """
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Dataset Statistical Analysis', fontsize=16, fontweight='bold')
    
    # Image size distribution
    if 'widths' in statistics and 'heights' in statistics:
        ax = axes[0, 0]
        widths = [statistics['widths']['mean']]
        heights = [statistics['heights']['mean']]
        ax.scatter(widths, heights, alpha=0.6, s=100)
        ax.set_xlabel('Width (pixels)')
        ax.set_ylabel('Height (pixels)')
        ax.set_title('Image Size Distribution')
        ax.grid(True, alpha=0.3)
    
    # Mask area ratio distribution
    if 'mask_ratios' in statistics:
        ax = axes[0, 1]
        ratios = [statistics['mask_ratios']['mean']]
        ax.hist(ratios, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax.set_xlabel('Mask Area Ratio')
        ax.set_ylabel('Frequency')
        ax.set_title('Mask Area Ratio Distribution')
        ax.grid(True, alpha=0.3)
    
    # File size distribution
    if 'file_sizes' in statistics:
        ax = axes[0, 2]
        sizes = [statistics['file_sizes']['mean']]
        ax.hist(sizes, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
        ax.set_xlabel('File Size (MB)')
        ax.set_ylabel('Frequency')
        ax.set_title('File Size Distribution')
        ax.grid(True, alpha=0.3)
    
    # Statistical summary table
    ax = axes[1, 0]
    ax.axis('tight')
    ax.axis('off')
    
    # Create statistical table data
    table_data = []
    for key, stats in statistics.items():
        if key in ['widths', 'heights', 'mask_ratios']:
            table_data.append([
                key.replace('_', ' ').title(),
                f"{stats['mean']:.2f}",
                f"{stats['std']:.2f}",
                f"{stats['min']:.2f}",
                f"{stats['max']:.2f}"
            ])
    
    if table_data:
        table = ax.table(cellText=table_data,
                        colLabels=['Metric', 'Mean', 'Std Dev', 'Min', 'Max'],
                        cellLoc='center',
                        loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        ax.set_title('Statistical Summary', fontweight='bold')
    
    # Data quality metrics
    ax = axes[1, 1]
    if 'mask_ratios' in statistics:
        quality_metrics = {
            'Average Mask Ratio': statistics['mask_ratios']['mean'],
            'Mask Ratio Std Dev': statistics['mask_ratios']['std'],
            'Min Mask Ratio': statistics['mask_ratios']['min'],
            'Max Mask Ratio': statistics['mask_ratios']['max']
        }
        
        y_pos = np.arange(len(quality_metrics))
        values = list(quality_metrics.values())
        
        bars = ax.barh(y_pos, values, alpha=0.7, color='coral')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(list(quality_metrics.keys()))
        ax.set_xlabel('Value')
        ax.set_title('Data Quality Metrics')
        
        # Add numerical labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{width:.3f}', ha='left', va='center')
    
    # Hide the last subplot
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    # Save chart
    viz_path = output_dir / 'data_statistics.png'
    plt.savefig(viz_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Visualization chart saved to: {viz_path}")


def split_dataset(image_ids, test_size=0.2, val_size=0.2, random_state=None):
    """
    Split dataset into training, validation and test sets
    """
    if len(image_ids) < 3:
        print("Warning: Too little data for effective splitting")
        return {'train': image_ids, 'val': [], 'test': []}
    
    # If no random seed is specified, use a random seed
    if random_state is None:
        random_state = np.random.randint(0, 10000)
        print(f"Using random seed: {random_state}")
    
    # First split out test set
    if test_size > 0 and len(image_ids) > 5:
        train_val_ids, test_ids = train_test_split(
            image_ids, test_size=test_size, random_state=random_state
        )
    else:
        train_val_ids = image_ids
        test_ids = []
    
    # Then split training and validation sets from remaining data
    if val_size > 0 and len(train_val_ids) > 2:
        train_ids, val_ids = train_test_split(
            train_val_ids, test_size=val_size, random_state=random_state
        )
    else:
        train_ids = train_val_ids
        val_ids = []
    
    split_result = {
        'train': sorted(train_ids),
        'val': sorted(val_ids),
        'test': sorted(test_ids) if test_ids else [],
        'train_size': len(train_ids),
        'val_size': len(val_ids),
        'test_size': len(test_ids) if test_ids else 0
    }
    
    return split_result


def create_sample_visualization(source_dir, mask_dir, image_ids, output_dir, num_samples=6):
    """
    Create data sample visualization
    """
    source_dir = Path(source_dir)
    mask_dir = Path(mask_dir)
    output_dir = Path(output_dir)
    
    # Randomly select samples
    np.random.seed(42)
    sample_ids = np.random.choice(image_ids, min(num_samples, len(image_ids)), replace=False)
    
    fig, axes = plt.subplots(2, num_samples, figsize=(3*num_samples, 6))
    if num_samples == 1:
        axes = axes.reshape(2, 1)
    
    fig.suptitle('Data Sample Showcase', fontsize=16, fontweight='bold')
    
    for i, img_id in enumerate(sample_ids):
        # Find image file
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            candidate = source_dir / f"{img_id}{ext}"
            if candidate.exists():
                img_path = candidate
                break
        
        if img_path is None:
            continue
        
        # Read image and mask
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        mask_path = mask_dir / f"{img_id}_mask.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        # Display original image
        axes[0, i].imshow(img)
        axes[0, i].set_title(f'Original {img_id}')
        axes[0, i].axis('off')
        
        # Display mask
        if mask is not None:
            axes[1, i].imshow(mask, cmap='gray')
            axes[1, i].set_title(f'Mask {img_id}')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    
    # Save sample image
    sample_path = output_dir / 'data_samples.png'
    plt.savefig(sample_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Data sample visualization saved to: {sample_path}")


def main():
    parser = argparse.ArgumentParser(description='Data preprocessing and analysis')
    parser.add_argument('--source_dir', type=str, required=True, help='Source image directory')
    parser.add_argument('--mask_dir', type=str, required=True, help='Mask directory')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--test_size', type=float, default=0.0, help='Test set ratio')
    parser.add_argument('--val_size', type=float, default=0.2, help='Validation set ratio')
    parser.add_argument('--random_state', type=int, default=None, help='Random seed, default None uses random seed')
    parser.add_argument('--no_split', action='store_true', help='Do not perform dataset splitting')
    parser.add_argument('--no_viz', action='store_true', help='Do not generate visualizations')
    
    args = parser.parse_args()
    
    # Analyze dataset
    print("Starting dataset analysis...")
    valid_image_ids = analyze_dataset(args.source_dir, args.mask_dir, args.output_dir)
    
    if not valid_image_ids:
        print("No valid image-mask pairs found")
        return
    
    # Dataset splitting
    if not args.no_split:
        print("\nPerforming dataset splitting...")
        split_result = split_dataset(
            valid_image_ids, 
            test_size=args.test_size,
            val_size=args.val_size, 
            random_state=args.random_state
        )
        
        split_path = Path(args.output_dir) / 'data_split.json'
        with open(split_path, 'w', encoding='utf-8') as f:
            json.dump(split_result, f, indent=2, ensure_ascii=False)
        
        print(f"Dataset splitting completed:")
        print(f"  Training set: {split_result['train_size']} samples")
        print(f"  Validation set: {split_result['val_size']} samples")
        print(f"  Test set: {split_result['test_size']} samples")
        print(f"  Split results saved to: {split_path}")
    
    # Generate sample visualization
    if not args.no_viz:
        print("\nGenerating sample visualization...")
        create_sample_visualization(
            args.source_dir, args.mask_dir, valid_image_ids, Path(args.output_dir)
        )
    
    print("\nData preprocessing completed!")


if __name__ == '__main__':
    main()