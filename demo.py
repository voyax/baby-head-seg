#!/usr/bin/env python3
"""
Baby head segmentation model demo script
Quick test for training and inference workflow
"""

import os
import sys
import argparse
from pathlib import Path
import subprocess
import json

# Add src directory to Python path
sys.path.append(str(Path(__file__).parent / 'src'))


def ensure_dir_exists(dir_path):
    """Ensure directory exists"""
    Path(dir_path).mkdir(parents=True, exist_ok=True)


def setup_logging():
    """Setup logging"""
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )


def check_data_integrity():
    """
    Check data integrity
    """
    print("\n=== Check Data Integrity ===")
    
    # Check necessary directories and files
    data_dir = Path('data')
    source_dir = data_dir / 'source'
    masks_dir = data_dir / 'masks'
    processed_dir = data_dir / 'processed'
    
    if not source_dir.exists():
        print(f"❌ Source data directory does not exist: {source_dir}")
        return False
    
    # Check for image and annotation files
    image_files = list(source_dir.glob('*.jpg')) + list(source_dir.glob('*.png'))
    json_files = list(source_dir.glob('*.json'))
    
    print(f"📁 Source data directory: {source_dir}")
    print(f"🖼️  Number of image files: {len(image_files)}")
    print(f"📝 Number of annotation files: {len(json_files)}")
    
    if len(image_files) == 0:
        print("❌ No image files found")
        return False
    
    if len(json_files) == 0:
        print("❌ No annotation files found")
        return False
    
    # Check if masks exist
    if masks_dir.exists():
        mask_files = list(masks_dir.glob('*.png'))
        print(f"🎭 Number of mask files: {len(mask_files)}")
    else:
        print("⚠️  Mask directory does not exist, need to generate masks")
    
    print("✅ Data integrity check passed")
    return True


def generate_masks():
    """
    Generate mask files
    """
    print("\n=== Generate Mask Files ===")
    
    cmd = [
        'python', 'scripts/generate_masks.py',
        '--source_dir', 'data/source',
        '--output_dir', 'data/masks',
        '--label_name', 'head'
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("✅ Mask generation completed")
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Mask generation failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def preprocess_data():
    """
    Data preprocessing
    """
    print("\n=== Data Preprocessing ===")
    
    cmd = [
        'python', 'scripts/preprocess_data.py',
        '--source_dir', 'data/source',
        '--mask_dir', 'data/masks',
        '--output_dir', 'data/processed'
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("✅ Data preprocessing completed")
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Data preprocessing failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def train_model(epochs=5, quick_test=False):
    """
    Train model
    """
    print(f"\n=== Train Model (epochs={epochs}) ===")
    
    # Select config file
    if quick_test:
        config_file = 'config/quick_test_config.yaml'
        print(f"📝 Using quick test config: epochs={epochs}, batch_size=2")
    else:
        config_file = 'config/train_config.yaml'
    
    cmd = [
        'python', 'src/train.py',
        '--config', config_file
    ]
    
    try:
        print("🚀 Starting training...")
        result = subprocess.run(cmd, check=True)
        print("✅ Model training completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Model training failed: {e}")
        return False


def test_inference():
    """
    Test inference
    """
    print("\n=== Test Inference ===")
    
    # Find latest model checkpoint
    checkpoint_paths = [
        Path('outputs/quick_test/checkpoint_best.pth'),
        Path('outputs/train/checkpoint_best.pth'),
        Path('outputs/checkpoints')
    ]
    
    latest_checkpoint = None
    for path in checkpoint_paths:
        if path.is_file():
            latest_checkpoint = path
            break
        elif path.is_dir():
            checkpoint_files = list(path.glob('*.pth'))
            if checkpoint_files:
                latest_checkpoint = max(checkpoint_files, key=lambda x: x.stat().st_mtime)
                break
    
    if not latest_checkpoint:
        print("❌ No model checkpoint files found")
        return False
    print(f"📦 Using checkpoint: {latest_checkpoint}")
    
    # Select a test image
    test_images = list(Path('data/source').glob('*.jpg')) + list(Path('data/source').glob('*.png'))
    if not test_images:
        print("❌ No test images found")
        return False
    
    test_image = test_images[0]
    print(f"🖼️  Test image: {test_image}")
    
    # Create output directory
    output_dir = Path('outputs/inference_test')
    ensure_dir_exists(output_dir)
    
    cmd = [
        'python', 'src/inference.py',
        '--model', str(latest_checkpoint),
        '--config', 'config/train_config.yaml',
        '--input', str(test_image),
        '--output', str(output_dir)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("✅ Inference test completed")
        print(result.stdout)
        
        # Check output files
        expected_files = [
            f"{test_image.stem}_pred_mask.png",
            f"{test_image.stem}_confidence.png",
            f"{test_image.stem}_visualization.png"
        ]
        
        for file_name in expected_files:
            file_path = output_dir / file_name
            if file_path.exists():
                print(f"✅ Generated file: {file_path}")
            else:
                print(f"⚠️  Missing file: {file_path}")
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Inference test failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def show_summary():
    """
    Show project summary
    """
    print("\n=== Project Summary ===")
    
    # Data statistics
    processed_dir = Path('data/processed')
    if processed_dir.exists():
        stats_file = processed_dir / 'image_statistics.json'
        split_file = processed_dir / 'data_split.json'
        
        if stats_file.exists():
            with open(stats_file, 'r') as f:
                stats = json.load(f)
            print(f"📊 Image statistics:")
            if 'width' in stats and 'height' in stats:
                print(f"   - Average size: {stats['width']['mean']:.0f}x{stats['height']['mean']:.0f}")
            if 'mask_ratio' in stats:
                print(f"   - Mask coverage: {stats['mask_ratio']['mean']:.2%}")
            print(f"   - Total images: {stats.get('total_images', 'N/A')}")
        
        if split_file.exists():
            with open(split_file, 'r') as f:
                split = json.load(f)
            print(f"📂 Data split:")
            print(f"   - Training set: {split['train_size']} images")
            print(f"   - Validation set: {split['val_size']} images")
    
    # Model files
    checkpoints_dir = Path('outputs/checkpoints')
    if checkpoints_dir.exists():
        checkpoint_files = list(checkpoints_dir.glob('*.pth'))
        print(f"🎯 Model checkpoints: {len(checkpoint_files)} files")
    
    # Inference results
    inference_dir = Path('outputs/inference_test')
    if inference_dir.exists():
        result_files = list(inference_dir.glob('*.png'))
        print(f"🔍 Inference results: {len(result_files)} files")
    
    print("\n🎉 Project demo completed!")
    print("\n📁 Main output directories:")
    print(f"   - Training logs: outputs/logs/")
    print(f"   - Model checkpoints: outputs/checkpoints/")
    print(f"   - Inference results: outputs/inference_test/")


def main():
    parser = argparse.ArgumentParser(description='Baby head segmentation model demo')
    parser.add_argument('--quick', action='store_true', help='Quick test mode (fewer epochs)')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--skip_train', action='store_true', help='Skip training, test inference only')
    parser.add_argument('--skip_inference', action='store_true', help='Skip inference test')
    
    args = parser.parse_args()
    
    print("🚀 Baby Head Segmentation Model Demo")
    print("=" * 50)
    
    # Setup logging
    setup_logging()
    
    # Check data integrity
    if not check_data_integrity():
        print("❌ Data integrity check failed, please check data directory")
        return
    
    # Generate masks (if needed)
    masks_dir = Path('data/masks')
    if not masks_dir.exists() or len(list(masks_dir.glob('*.png'))) == 0:
        if not generate_masks():
            print("❌ Mask generation failed")
            return
    else:
        print("✅ Mask files already exist")
    
    # Data preprocessing
    processed_dir = Path('data/processed')
    if not processed_dir.exists() or not (processed_dir / 'data_split.json').exists():
        if not preprocess_data():
            print("❌ Data preprocessing failed")
            return
    else:
        print("✅ Data preprocessing already completed")
    
    # Train model
    if not args.skip_train:
        epochs = 2 if args.quick else args.epochs
        if not train_model(epochs=epochs, quick_test=args.quick):
            print("❌ Model training failed")
            return
    else:
        print("⏭️  Skip model training")
    
    # Test inference
    if not args.skip_inference:
        if not test_inference():
            print("❌ Inference test failed")
            return
    else:
        print("⏭️  Skip inference test")
    
    # Show summary
    show_summary()


if __name__ == '__main__':
    main()