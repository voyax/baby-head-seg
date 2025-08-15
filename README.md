# Baby Head Segmentation

A deep learning project for baby head contour detection and segmentation using PyTorch and segmentation-models-pytorch.

![web demo screenshot.jpg](./docs/assets/web_demo_screenshot.jpg)

## Features

- 🎯 **High Accuracy**: State-of-the-art segmentation models (UNet, UNet++, DeepLabV3+, etc.)
- 🚀 **Easy to Use**: Simple configuration and one-command training
- 📊 **Comprehensive Metrics**: Dice coefficient, IoU, and detailed evaluation
- 🔧 **Model Optimization**: ONNX export and quantization support
- 🌐 **Web Demo**: Interactive web interface for testing
- 📱 **Production Ready**: Optimized models for deployment

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/your-username/baby-head-seg.git
cd baby-head-seg

# Install dependencies
pip install -r requirements.txt

# Or use make for complete setup
make setup
```

### 2. Data Preparation

Prepare your data in the following structure:

```
data/
├── source/          # Original images (.jpg, .png)
│   ├── image1.jpg
│   ├── image1.json  # Labelme annotation
│   ├── image2.jpg
│   └── image2.json
└── masks/           # Generated masks (auto-created)
```

**Annotation Requirements:**
- Use [Labelme](https://github.com/wkentaro/labelme) for polygon annotation
- Label name should be "head"
- Each image should have a corresponding JSON annotation file

### 3. Training

```bash
# Quick demo (recommended for first try)
make demo

# Full training
make train

# Custom training with specific config
python src/train.py --config config/train_config.yaml
```

### 4. Inference

```bash
# Single image inference
python src/inference.py --model outputs/train/model_weights_best.pth --image path/to/image.jpg

# Batch inference
make inference

# Web demo
cd web && python -m http.server 8000
```

## Project Structure

```
baby-head-seg/
├── src/                    # Source code
│   ├── dataset.py          # Dataset implementation
│   ├── model.py            # Model definitions
│   ├── train.py            # Training script
│   ├── inference.py        # Inference script
│   └── utils.py            # Utility functions
├── config/                 # Configuration files
│   ├── train_config.yaml  # Main training config
│   └── lightweight_config.yaml  # Lightweight model config
├── scripts/                # Data processing scripts
│   ├── generate_masks.py   # Generate masks from annotations
│   └── preprocess_data.py  # Data preprocessing
├── web/                    # Web demo
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── convert_to_onnx.py      # ONNX conversion
├── optimize_onnx_model.py  # Model optimization
├── extract_model_weights.py # Extract weights from checkpoints
├── demo.py                 # Demo script
└── Makefile               # Automation commands
```

## Configuration

Main configuration file: `config/train_config.yaml`

```yaml
# Model configuration
model:
  architecture: "UNet"          # UNet, UNet++, DeepLabV3+, FPN, PSPNet
  encoder_name: "mobilenet_v2"  # resnet34, efficientnet-b0, etc.
  image_size: [512, 512]        # Input image size

# Training configuration
training:
  epochs: 100
  batch_size: 8
  learning_rate: 0.0001
  optimizer: "AdamW"
  loss_function: "bce_dice"     # BCE + Dice loss combination
```

## Supported Models

| Architecture | Encoder Options | Description |
|-------------|----------------|-------------|
| UNet | resnet34, mobilenet_v2, efficientnet-b0 | Classic U-Net |
| UNet++ | resnet34, resnet50 | Improved U-Net with nested skip connections |
| DeepLabV3+ | resnet50, resnet101 | Atrous convolution based |
| FPN | resnet34, resnet50 | Feature Pyramid Network |
| PSPNet | resnet50, resnet101 | Pyramid Scene Parsing |

## Model Optimization

### ONNX Export

```bash
# Convert PyTorch model to ONNX
python convert_to_onnx.py --model outputs/train/model_weights_best.pth
```

### Model Quantization

```bash
# Dynamic quantization (recommended)
python optimize_onnx_model.py model.onnx --quantize uint8 --verify

# ORT format conversion
python optimize_onnx_model.py model.onnx --ort --benchmark
```

See [ONNX_OPTIMIZATION_GUIDE.md](ONNX_OPTIMIZATION_GUIDE.md) for detailed optimization instructions.

## Available Commands

### Training & Inference
```bash
make demo          # Complete demo workflow
make train         # Full training
make inference     # Batch inference
```

### Data Processing
```bash
make masks         # Generate mask files
make preprocess    # Data preprocessing
make split         # Re-split dataset
```

### Development
```bash
make clean         # Clean output files
make test          # Test environment
make status        # Show project status
```

## Performance

Typical performance on baby head segmentation:

| Model | Encoder | Dice Score | IoU | Model Size | Inference Speed |
|-------|---------|------------|-----|------------|----------------|
| UNet | MobileNetV2 | 0.95+ | 0.90+ | 9MB | 50+ FPS |
| UNet | ResNet34 | 0.96+ | 0.92+ | 25MB | 30+ FPS |
| UNet++ | ResNet34 | 0.97+ | 0.93+ | 35MB | 25+ FPS |

*Performance may vary depending on data quality and hardware.*

## Web Demo

The project includes a web-based demo for easy testing:

1. Start the web server:
   ```bash
   cd web
   python -m http.server 8000
   ```

2. Open http://localhost:8000 in your browser

3. Upload an image and see real-time segmentation results

## Requirements

- Python 3.8+
- PyTorch 1.9+
- segmentation-models-pytorch
- OpenCV
- NumPy
- Pillow
- PyYAML
- tqdm

See `requirements.txt` for complete dependencies.

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@misc{baby-head-seg,
  title={Baby Head Segmentation: Deep Learning for Medical Image Segmentation},
  author={voyax},
  year={2025},
  url={https://github.com/voyax/baby-head-seg}
}
```

## Acknowledgments

- [segmentation-models-pytorch](https://github.com/qubvel/segmentation_models.pytorch) for the excellent segmentation models
- [Labelme](https://github.com/wkentaro/labelme) for the annotation tool
- PyTorch team for the deep learning framework