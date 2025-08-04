# Baby Head Contour Detection and Segmentation Model

A baby head contour detection and segmentation model training project based on `segmentation-models-pytorch`.

## Project Structure

```
baby-head-seg/
├── data/                    # Data directory
│   ├── source/             # Raw data (images + labelme annotations)
│   ├── masks/              # Generated mask files
│   └── processed/          # Preprocessed data
├── src/                    # Source code
│   ├── dataset.py          # Dataset definition
│   ├── model.py            # Model definition
│   ├── train.py            # Training script
│   ├── inference.py        # Inference script
│   └── utils.py            # Utility functions
├── scripts/                # Data processing scripts
│   ├── generate_masks.py   # Generate masks
│   └── preprocess_data.py  # Data preprocessing
├── config/                 # Configuration files
│   └── train_config.yaml  # Training configuration
├── outputs/                # Output directory (auto-created)
│   ├── checkpoints/        # Model checkpoints
│   ├── logs/              # Training logs
│   └── inference_test/     # Inference test results
├── demo.py                 # Demo script
└── requirements.txt        # Dependencies
```

## Quick Start

### 1. Environment Setup

```bash
# Complete environment setup (install dependencies + data preprocessing)
make setup

# Or execute step by step
make install      # Install dependencies only
make preprocess   # Data preprocessing only
```

### 2. Data Preparation

Place your data in the `data/source/` directory:
- Image files: `.jpg` or `.png` format
- Annotation files: Corresponding `.json` files (labelme format)

Annotation requirements:
- Use labelme for polygon annotation
- Label name should be "head"
- Each image corresponds to a JSON file with the same name

### 3. One-Click Demo

```bash
# Complete demo
make demo

# Quick demo (few epochs)
make demo-quick

# Custom epochs demo
make demo-epochs

# Skip training, inference demo only
make demo-inference
```

The demo script will automatically execute:
1. Data integrity check
2. Generate mask files
3. Data preprocessing and statistics
4. Model training
5. Inference testing
6. Result visualization

## Common Commands

### Data Processing

```bash
make masks        # Generate mask files
make split        # Re-split dataset
make analyze      # Analyze dataset statistics
```

### Model Training

```bash
make train        # Complete training
make train-quick  # Quick training
```

### Model Inference

```bash
make inference         # Batch inference
make inference-single  # Single image inference
```

### Debugging Tools

```bash
make debug-val    # Debug validation set issues
make tensorboard  # Start TensorBoard
make status       # Show project status
make test         # Test environment
```

### Cleanup Commands

```bash
make clean        # Clean output files
make clean-all    # Deep clean (including preprocessed data)
```

## Configuration

Main configuration file: `config/train_config.yaml`

```yaml
# Data configuration
data:
  source_dir: "data/source"
  masks_dir: "data/masks"
  processed_dir: "data/processed"

# Model configuration
model:
  architecture: "UNet"          # Model architecture
  encoder_name: "resnet34"      # Encoder
  image_size: [512, 512]        # Input image size

# Training configuration
training:
  epochs: 50
  batch_size: 4
  learning_rate: 0.001
  optimizer: "AdamW"
  loss_function: "bce_dice"     # Loss function combination
```

## Model Architecture

Supported model architectures:
- **UNet**: Classic U-Net architecture
- **UNet++**: Improved U-Net++
- **DeepLabV3**: DeepLabV3 architecture
- **DeepLabV3+**: DeepLabV3+ architecture
- **FPN**: Feature Pyramid Network
- **PSPNet**: Pyramid Scene Parsing Network

Supported encoders:
- ResNet series: `resnet18`, `resnet34`, `resnet50`, `resnet101`
- EfficientNet series: `efficientnet-b0` to `efficientnet-b7`
- MobileNet series: `mobilenet_v2`
- And more...

## Loss Functions

Supported loss functions:
- **BCE**: Binary Cross Entropy
- **Dice**: Dice Loss
- **Focal**: Focal Loss
- **BCE+Dice**: Combined loss (recommended)
- **BCE+Focal**: Combined loss
- **Dice+Focal**: Combined loss

## Evaluation Metrics

- **Dice Coefficient**: Segmentation quality assessment
- **IoU**: Intersection over Union
- **Pixel Accuracy**: Pixel-level accuracy
- **Precision**: Precision
- **Recall**: Recall
- **F1-Score**: F1-Score

## Model File Types

The project supports two model file formats:

### Complete Checkpoint Files
- **Filename**: `checkpoint_best.pth`, `checkpoint_latest.pth`
- **Size**: ~76MB
- **Contains**: Model weights + optimizer state + training history
- **Usage**: Resume training, complete training state preservation

### Pure Model Weight Files
- **Filename**: `model_weights_best.pth`, `model_weights_final.pth`
- **Size**: ~26MB (66.5% reduction)
- **Contains**: Model weights only
- **Usage**: Inference deployment, model distribution, ONNX conversion

### Extract Model Weights

```bash
# Extract pure model weights from checkpoint
python extract_model_weights.py --checkpoint outputs/train/checkpoint_best.pth
```

## ONNX Model Conversion

Convert PyTorch models to ONNX format, supporting cross-platform deployment and web inference:

```bash
# Basic conversion
python convert_to_onnx.py \
    --model outputs/train/model_weights_best.pth \
    --config config/train_config.yaml \
    --output outputs/train/model_weights_best.onnx

# Conversion with verification
python convert_to_onnx.py \
    --model outputs/train/model_weights_best.pth \
    --verify \
    --tolerance 1e-5
```

### ONNX Model Advantages
- **Cross-platform**: Supports multiple runtime environments
- **Web deployment**: Can run directly in browsers
- **File optimization**: ~25MB, suitable for network transmission
- **High precision**: Output difference with PyTorch model < 0.00001

## Web Demo Deployment

The project includes a complete web demo interface that supports real-time inference in browsers:

```bash
# Enter web directory
cd web

# Start local server
python -m http.server 8001

# Access in browser
open http://localhost:8001
```

### Web Demo Features
- ✅ **Drag & Drop Upload**: Supports image drag and file selection
- ✅ **Real-time Inference**: Run ONNX models in browser
- ✅ **Result Visualization**: Original image, confidence map, mask, overlay
- ✅ **Performance Statistics**: Inference time, model information display
- ✅ **Sample Images**: Built-in test images

### Browser Compatibility
- Chrome 57+, Firefox 52+, Safari 11+, Edge 16+

## Output Files

After training completion, the following will be generated in the `outputs/` directory:

- `train/`: Training outputs
  - `checkpoint_best.pth`: Best complete model (76MB)
  - `checkpoint_latest.pth`: Latest complete model
  - `model_weights_best.pth`: Best model weights (26MB)
  - `model_weights_final.pth`: Final model weights
  - `model_weights_best.onnx`: ONNX model (25MB)
  - TensorBoard log files

- `inference_test/`: Inference test results
  - `*_pred_mask.png`: Predicted masks
  - `*_confidence.png`: Confidence maps
  - `*_visualization.png`: Visualization results

## Important Notes

1. **Data Quality**: Ensure labelme annotation quality, label name should be unified as "head"
2. **Memory Usage**: Adjust batch_size according to GPU memory
3. **Training Time**: GPU training is recommended, CPU training will be very slow
4. **Data Augmentation**: Built-in data augmentation, adjustable in configuration
5. **Early Stopping**: Automatically saves the best model to prevent overfitting

## Troubleshooting

### Training Related Issues

1. **CUDA Out of Memory**
   - Reduce batch_size
   - Reduce image_size
   - Use smaller models

2. **Annotation File Format Error**
   - Check JSON file format
   - Ensure label name is "head"
   - Re-annotate with labelme

3. **Training Not Converging**
   - Adjust learning rate
   - Change loss function
   - Increase data amount
   - Check data quality

4. **Poor Inference Results**
   - Increase training data
   - Adjust post-processing threshold
   - Try different model architectures
   - Increase training epochs

### ONNX Conversion Issues

1. **Data Type Error**
   ```
   InvalidArgument: Unexpected input data type
   ```
   - Ensure input tensor is `float32` type
   - Check model input requirements

2. **Model Loading Failed**
   ```
   ONNXRuntimeError: Model loading failed
   ```
   - Check if ONNX file is complete
   - Validate ONNX model: `python -c "import onnx; onnx.checker.check_model(onnx.load('model.onnx'))"`

3. **Input Shape Mismatch**
   ```
   InvalidArgument: Input shape mismatch
   ```
   - Ensure input shape is `[1, 3, 512, 512]`
   - Check image preprocessing steps

### Web Demo Issues

1. **Model Cannot Load**
   - Ensure access via HTTP server (not file:// protocol)
   - Check browser console error messages
   - Confirm ONNX file is in correct location

2. **Inference Failed**
   - Check image format and size
   - Confirm browser supports WebAssembly
   - Check error messages in browser developer tools

### Debugging Tips

```bash
# Check project status
make status

# Test environment
make test

# Verify data integrity
make check-data

# Debug validation set issues
make debug-val
```

## Extended Features

The project is designed to be modular and can be easily extended:

- Add new model architectures
- Implement new loss functions
- Integrate new data augmentation methods
- Add more evaluation metrics
- Support multi-class segmentation

## License

MIT License