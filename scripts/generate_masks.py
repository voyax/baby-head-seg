#!/usr/bin/env python3
"""
Generate binary mask images from Labelme annotation files
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import cv2
from tqdm import tqdm


def labelme_to_mask(json_path, img_shape):
    """
    Convert Labelme annotations to binary mask
    
    Args:
        json_path: Labelme annotation file path
        img_shape: Image shape (height, width)
    
    Returns:
        mask: Binary mask array
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Create blank mask
    mask = np.zeros(img_shape, dtype=np.uint8)
    
    # Process all annotation shapes
    for shape in data['shapes']:
        if shape['label'] == 'head' and shape['shape_type'] == 'polygon':
            # Get polygon points
            points = np.array(shape['points'], dtype=np.int32)
            
            # Use PIL to draw polygon
            img = Image.fromarray(mask)
            draw = ImageDraw.Draw(img)
            draw.polygon([tuple(p) for p in points], fill=255)
            mask = np.array(img)
    
    return mask


def get_image_shape(img_path):
    """
    Get image dimensions
    """
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Cannot read image: {img_path}")
    return img.shape[:2]  # (height, width)


def process_source_dir(source_dir, output_dir, validate=False):
    """
    Process all files in source directory
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all JSON files
    json_files = list(source_dir.glob('*.json'))
    
    if not json_files:
        print(f"No JSON annotation files found in {source_dir}")
        return
    
    print(f"Found {len(json_files)} annotation files")
    
    processed_count = 0
    error_count = 0
    
    for json_path in tqdm(json_files, desc="Generating masks"):
        try:
            # Find corresponding image file
            base_name = json_path.stem
            img_path = None
            
            for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                candidate = source_dir / f"{base_name}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break
            
            if img_path is None:
                print(f"Warning: No corresponding image file found for {base_name}")
                error_count += 1
                continue
            
            # Get image dimensions
            img_shape = get_image_shape(img_path)
            
            # Generate mask
            mask = labelme_to_mask(json_path, img_shape)
            
            # Save mask
            mask_path = output_dir / f"{base_name}_mask.png"
            cv2.imwrite(str(mask_path), mask)
            
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {json_path}: {e}")
            error_count += 1
    
    print(f"\nProcessing completed:")
    print(f"  Success: {processed_count} files")
    print(f"  Failed: {error_count} files")
    
    if validate:
        validate_masks(output_dir)


def process_separate_dirs(json_dir, img_dir, output_dir, validate=False):
    """
    Process separate JSON and image directories (compatible with old format)
    """
    json_dir = Path(json_dir)
    img_dir = Path(img_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    json_files = list(json_dir.glob('*.json'))
    
    if not json_files:
        print(f"No JSON annotation files found in {json_dir}")
        return
    
    print(f"Found {len(json_files)} annotation files")
    
    processed_count = 0
    error_count = 0
    
    for json_path in tqdm(json_files, desc="Generating masks"):
        try:
            base_name = json_path.stem
            
            # Find corresponding image file
            img_path = None
            for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                candidate = img_dir / f"{base_name}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break
            
            if img_path is None:
                print(f"Warning: No corresponding image file found for {base_name}")
                error_count += 1
                continue
            
            # Get image dimensions
            img_shape = get_image_shape(img_path)
            
            # Generate mask
            mask = labelme_to_mask(json_path, img_shape)
            
            # Save mask
            mask_path = output_dir / f"{base_name}_mask.png"
            cv2.imwrite(str(mask_path), mask)
            
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {json_path}: {e}")
            error_count += 1
    
    print(f"\nProcessing completed:")
    print(f"  Success: {processed_count} files")
    print(f"  Failed: {error_count} files")
    
    if validate:
        validate_masks(output_dir)


def validate_masks(mask_dir):
    """
    Validate the quality of generated masks
    """
    mask_dir = Path(mask_dir)
    mask_files = list(mask_dir.glob('*_mask.png'))
    
    if not mask_files:
        print("No mask files found")
        return
    
    print(f"\nValidating {len(mask_files)} mask files...")
    
    areas = []
    invalid_masks = []
    
    for mask_path in mask_files:
        try:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                invalid_masks.append(mask_path.name)
                continue
            
            # Calculate mask area ratio
            total_pixels = mask.shape[0] * mask.shape[1]
            white_pixels = np.sum(mask > 128)
            area_ratio = white_pixels / total_pixels
            areas.append(area_ratio)
            
            # Check abnormal masks
            if area_ratio < 0.01 or area_ratio > 0.8:
                print(f"  Warning: {mask_path.name} has abnormal area ratio: {area_ratio:.3f}")
            
        except Exception as e:
            print(f"  Error validating {mask_path.name}: {e}")
            invalid_masks.append(mask_path.name)
    
    if areas:
        areas = np.array(areas)
        print(f"\nMask statistics:")
        print(f"  Average area ratio: {areas.mean():.3f}")
        print(f"  Area ratio range: {areas.min():.3f} - {areas.max():.3f}")
        print(f"  Standard deviation: {areas.std():.3f}")
    
    if invalid_masks:
        print(f"\nInvalid mask files: {len(invalid_masks)} files")
        for name in invalid_masks:
            print(f"  - {name}")


def main():
    parser = argparse.ArgumentParser(description='Generate binary masks from Labelme annotations')
    
    # New file organization method
    parser.add_argument('--source_dir', type=str, help='Source directory containing images and JSON files')
    
    # Compatible with old file organization method
    parser.add_argument('--json_dir', type=str, help='JSON annotation file directory')
    parser.add_argument('--img_dir', type=str, help='Image file directory')
    
    parser.add_argument('--output_dir', type=str, required=True, help='Output mask directory')
    parser.add_argument('--validate', action='store_true', help='Validate the quality of generated masks')
    
    args = parser.parse_args()
    
    if args.source_dir:
        # New file organization method
        process_source_dir(args.source_dir, args.output_dir, args.validate)
    elif args.json_dir and args.img_dir:
        # Compatible with old file organization method
        process_separate_dirs(args.json_dir, args.img_dir, args.output_dir, args.validate)
    else:
        print("Error: Please specify --source_dir or both --json_dir and --img_dir")
        parser.print_help()
        return


if __name__ == '__main__':
    main()