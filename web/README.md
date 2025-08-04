# Baby Head Segmentation Web Demo

This is a baby head segmentation demo application based on ONNX Runtime Web.

## Features

- 🚀 **Real-time Inference**: High-performance inference based on ONNX Runtime Web
- 🎨 **Visualization Results**: Support for heatmap, overlay, and comparison display modes
- 📊 **Performance Monitoring**: Real-time display of preprocessing, inference, and post-processing times
- 🖱️ **Drag & Drop Upload**: Support for dragging image files to canvas
- ⚙️ **Flexible Configuration**: Adjustable model path and input parameters
- 📱 **Responsive Design**: Adapts to different screen sizes

## File Structure

```
web/
├── index.html              # Main page
├── styles.css              # Style file
├── app.js                   # Application logic
├── model_weights_best.onnx  # ONNX model file
└── README.md               # Documentation
```

## Quick Start

### 1. Start Local Server

Due to browser security restrictions, access through HTTP server is required:

```bash
# Method 1: Using Python
cd web
python -m http.server 8000

# Method 2: Using Node.js
npx serve .

# Method 3: Using PHP
php -S localhost:8000
```

### 2. Access Application

Open browser and visit: http://localhost:8000

### 3. Usage Steps

1. **Configure Model**: Confirm model path and input parameters
2. **Load Model**: Click "Load Model" button
3. **Select Image**: Upload image file or load sample image
4. **Start Segmentation**: Click "Start Segmentation" button
5. **View Results**: View segmentation results on the right canvas

## Configuration

### Model Configuration

- **Model Path**: Relative path to ONNX model file
- **Input Width/Height**: Expected input size for model (default: 512x512)
- **Input Channels**: Number of image channels (default: 3 for RGB)

### Preprocessing Parameters

Application uses ImageNet normalization parameters:
- **Mean**: [0.485, 0.456, 0.406]
- **Standard Deviation**: [0.229, 0.224, 0.225]

## Features

### Image Processing

- **Auto Scaling**: Intelligent scaling while maintaining aspect ratio
- **Center Display**: Images are centered in canvas
- **Format Support**: Supports PNG, JPG, JPEG, GIF and other formats

### Result Visualization

- **Heatmap**: Use color mapping to display confidence
  - Red: High confidence (>0.7)
  - Yellow-orange: Medium confidence (0.3-0.7)
  - Gray: Low confidence (<0.3)
- **Overlay Display**: Semi-transparent overlay of original image and segmentation result
- **Comparison Display**: Left-right split screen comparison of original and result

### Performance Monitoring

Real-time display of processing time for each stage:
- **Preprocessing Time**: Image normalization and tensor conversion
- **Inference Time**: ONNX model inference
- **Post-processing Time**: Result visualization processing
- **Total Time**: Complete pipeline duration

## Keyboard Shortcuts

- `Ctrl/Cmd + Enter`: Start segmentation
- `Ctrl/Cmd + R`: Clear canvas
- `Ctrl/Cmd + S`: Download result

## Browser Compatibility

- ✅ Chrome 80+
- ✅ Firefox 78+
- ✅ Safari 14+
- ✅ Edge 80+

## Troubleshooting

### Model Loading Failed

1. Check if model file path is correct
2. Ensure access through HTTP server (not file:// protocol)
3. Check browser console error messages

### Inference Failed

1. Confirm input size configuration is correct
2. Check if image is loaded correctly
3. Verify model file integrity

### Performance Issues

1. Use smaller input size
2. Close other browser tabs
3. Use modern browsers that support WebAssembly

## Tech Stack

- **ONNX Runtime Web**: Model inference engine
- **HTML5 Canvas**: Image display and processing
- **Vanilla JavaScript**: Application logic
- **CSS3**: Styling and animations

## Development Notes

### Custom Models

To use other models, please ensure:
1. Model input format is `[batch, channels, height, width]`
2. Output is segmentation mask `[batch, height, width]`
3. Update configuration parameters to match model requirements

### Extended Features

You can add the following by modifying `app.js`:
- Batch processing functionality
- More visualization options
- Model performance analysis
- Result export formats

## License

This project follows the MIT License.