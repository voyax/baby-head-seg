# Baby Head Shape Contour Detection Segmentation Model - Makefile
# Simplified common operation commands

.PHONY: help install clean setup preprocess train inference demo test

# Default target
help:
	@echo "Baby Head Shape Contour Detection Segmentation Model - Available Commands:"
	@echo ""
	@echo "  setup        - Complete environment setup (install dependencies + data preprocessing)"
	@echo "  install      - Install Python dependencies"
	@echo "  preprocess   - Data preprocessing (generate masks + data analysis)"
	@echo "  train        - Train model"
	@echo "  train-quick  - Quick training (few epochs)"
	@echo "  inference    - Batch inference testing"
	@echo "  demo         - Run complete demo"
	@echo "  demo-quick   - Run quick demo"
	@echo "  clean        - Clean output files"
	@echo "  test         - Run tests"
	@echo ""
	@echo "Data Processing:"
	@echo "  masks        - Generate mask files"
	@echo "  split        - Re-split dataset (random seed)"
	@echo "  analyze      - Analyze dataset statistics"
	@echo ""
	@echo "Debug Tools:"
	@echo "  debug-val    - Debug validation set issues"
	@echo "  tensorboard  - Start TensorBoard"
	@echo ""

# Install dependencies
install:
	@echo "Installing Python dependencies..."
	pip install -r requirements.txt

# Complete environment setup
setup: install preprocess
	@echo "Environment setup completed!"

# Generate mask files
masks:
	@echo "Generating mask files..."
	python scripts/generate_masks.py \
		--source_dir data/source \
		--output_dir data/masks \

# Data preprocessing
preprocess: masks
	@echo "Data preprocessing..."
	python scripts/preprocess_data.py \
		--source_dir data/source \
		--mask_dir data/masks \
		--output_dir data/processed

# Re-split dataset (using random seed)
split:
	@echo "Re-splitting dataset (random seed)..."
	python scripts/preprocess_data.py \
		--source_dir data/source \
		--mask_dir data/masks \
		--output_dir data/processed \
		--no_viz

# Analyze dataset
analyze:
	@echo "Analyzing dataset statistics..."
	python scripts/preprocess_data.py \
		--source_dir data/source \
		--mask_dir data/masks \
		--output_dir data/processed \
		--no_split

# Train model
train:
	@echo "Starting model training..."
	python src/train.py --config config/train_config.yaml

# Quick training
train-quick:
	@echo "Starting quick training..."
	python src/train.py --config config/train_config_quick.yaml

# Batch inference
inference:
	@echo "Batch inference testing..."
	python src/inference.py \
		--model outputs/train/checkpoint_best.pth \
		--config config/train_config.yaml \
		--input data/source \
		--output outputs/inference_test

# Single image inference example
inference-single:
	@echo "Single image inference example..."
	python src/inference.py \
		--model outputs/train/checkpoint_best.pth \
		--config config/train_config.yaml \
		--input data/source/1.jpg \
		--output outputs/inference_test

# Complete demo
demo:
	@echo "Running complete demo..."
	python demo.py

# Quick demo
demo-quick:
	@echo "Running quick demo..."
	python demo.py --quick

# Custom epochs demo
demo-epochs:
	@echo "Running custom epochs demo (10 epochs)..."
	python demo.py --epochs 10

# Skip training demo
demo-inference:
	@echo "Skip training, inference only demo..."
	python demo.py --skip_train

# Debug validation set
debug-val:
	@echo "Debugging validation set issues..."
	python debug_validation.py

# Start TensorBoard
tensorboard:
	@echo "Starting TensorBoard..."
	tensorboard --logdir outputs/train/tensorboard --port 6006

# Clean output files
clean:
	@echo "Cleaning output files..."
	rm -rf outputs/train/*
	rm -rf outputs/inference_test/*
	rm -rf outputs/debug/*
	rm -rf outputs/validation_analysis/*
	@echo "Cleaning completed!"

# Deep clean (including preprocessed data)
clean-all: clean
	@echo "Deep cleaning..."
	rm -rf data/masks/*
	rm -rf data/processed/*
	@echo "Deep cleaning completed!"

# Test environment
test:
	@echo "Testing Python environment and dependencies..."
	python -c "import torch; print(f'PyTorch: {torch.__version__}')"
	python -c "import segmentation_models_pytorch as smp; print(f'SMP: {smp.__version__}')"
	python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
	python -c "import numpy as np; print(f'NumPy: {np.__version__}')"
	@echo "Environment testing completed!"

# Check data integrity
check-data:
	@echo "Checking data integrity..."
	@if [ ! -d "data/source" ]; then echo "Error: data/source directory does not exist"; exit 1; fi
	@if [ -z "$$(ls -A data/source/*.jpg data/source/*.png 2>/dev/null)" ]; then echo "Error: No image files in data/source"; exit 1; fi
	@if [ -z "$$(ls -A data/source/*.json 2>/dev/null)" ]; then echo "Error: No annotation files in data/source"; exit 1; fi
	@echo "Data integrity check passed!"

# Show project status
status:
	@echo "Project Status:"
	@echo "========================================"
	@echo "Data Files:"
	@if [ -d "data/source" ]; then echo "  Source images: $$(ls data/source/*.jpg data/source/*.png 2>/dev/null | wc -l) files"; fi
	@if [ -d "data/source" ]; then echo "  Annotation files: $$(ls data/source/*.json 2>/dev/null | wc -l) files"; fi
	@if [ -d "data/masks" ]; then echo "  Mask files: $$(ls data/masks/*.png 2>/dev/null | wc -l) files"; fi
	@echo ""
	@echo "Model Files:"
	@if [ -f "outputs/train/checkpoint_best.pth" ]; then echo "  ✓ Best model exists"; else echo "  ✗ Best model does not exist"; fi
	@if [ -f "outputs/train/checkpoint_latest.pth" ]; then echo "  ✓ Latest model exists"; else echo "  ✗ Latest model does not exist"; fi
	@echo ""
	@echo "Output Directories:"
	@if [ -d "outputs/train" ]; then echo "  ✓ Training output directory exists"; else echo "  ✗ Training output directory does not exist"; fi
	@if [ -d "outputs/inference_test" ]; then echo "  ✓ Inference output directory exists"; else echo "  ✗ Inference output directory does not exist"; fi
	@echo "========================================"

# Quick start guide
quickstart:
	@echo "Quick Start Guide:"
	@echo "========================================"
	@echo "1. First time setup:"
	@echo "   make setup          # Install dependencies and preprocess data"
	@echo ""
	@echo "2. Train model:"
	@echo "   make train          # Complete training"
	@echo "   make train-quick    # Quick training"
	@echo ""
	@echo "3. Test inference:"
	@echo "   make inference      # Batch inference"
	@echo ""
	@echo "4. One-click demo:"
	@echo "   make demo           # Complete workflow demo"
	@echo "   make demo-quick     # Quick demo"
	@echo "========================================"