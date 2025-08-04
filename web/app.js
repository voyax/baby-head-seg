// Global variables
let session = null;
let isModelLoaded = false;
let currentConfig = {
    modelPath: './model_weights_best.onnx',
    inputSize: [512, 512],
    inputChannels: 3,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225]
};

// Performance statistics
let performanceStats = {
    preprocessTime: 0,
    inferenceTime: 0,
    postprocessTime: 0,
    totalTime: 0
};

// Initialize model
async function initModel() {
    try {
        updateStatus('Loading model...', 'loading');
        
        // Get configuration
        currentConfig.modelPath = document.getElementById('modelPath').value;
        currentConfig.inputSize = [
            parseInt(document.getElementById('inputHeight').value),
            parseInt(document.getElementById('inputWidth').value)
        ];
        currentConfig.inputChannels = parseInt(document.getElementById('inputChannels').value);
        
        // Update canvas size
        updateCanvasSize();
        
        // Configure ONNX Runtime
        ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/';
        
        // Load ONNX model
        const startTime = performance.now();
        session = await ort.InferenceSession.create(currentConfig.modelPath, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all'
        });
        const loadTime = performance.now() - startTime;
        
        isModelLoaded = true;
        
        // Display model information
        displayModelInfo(loadTime);
        
        updateStatus(`Model loaded successfully (${loadTime.toFixed(2)}ms), please select an image for segmentation`, 'success');
        console.log('ONNX model loaded successfully');
        
    } catch (error) {
        console.error('Failed to load ONNX model:', error);
        updateStatus('Model loading failed: ' + error.message, 'error');
        isModelLoaded = false;
    }
}

// Update canvas size
function updateCanvasSize() {
    const [height, width] = currentConfig.inputSize;
    const inputCanvas = document.getElementById('inputCanvas');
    const outputCanvas = document.getElementById('outputCanvas');
    
    inputCanvas.width = width;
    inputCanvas.height = height;
    outputCanvas.width = width;
    outputCanvas.height = height;
}

// Display model information
function displayModelInfo(loadTime) {
    if (!session) return;
    
    const modelInfo = document.getElementById('modelInfo');
    const content = document.getElementById('modelInfoContent');
    
    const inputs = session.inputNames;
    const outputs = session.outputNames;
    
    content.innerHTML = `
        <div class="info-item">
            <span class="info-label">Model Path:</span>
            <span class="info-value">${currentConfig.modelPath}</span>
        </div>
        <div class="info-item">
            <span class="info-label">Load Time:</span>
            <span class="info-value">${loadTime.toFixed(2)}ms</span>
        </div>
        <div class="info-item">
            <span class="info-label">Input Size:</span>
            <span class="info-value">${currentConfig.inputSize[1]} × ${currentConfig.inputSize[0]}</span>
        </div>
        <div class="info-item">
            <span class="info-label">Input Channels:</span>
            <span class="info-value">${currentConfig.inputChannels}</span>
        </div>

    `;
    
    modelInfo.style.display = 'block';
}

// Update status display
function updateStatus(message, type = '') {
    const status = document.getElementById('status');
    status.textContent = message;
    status.className = 'status ' + type;
}

// Update performance statistics
function updatePerformanceStats() {
    document.getElementById('preprocessTime').textContent = `${performanceStats.preprocessTime.toFixed(2)}ms`;
    document.getElementById('inferenceTime').textContent = `${performanceStats.inferenceTime.toFixed(2)}ms`;
    document.getElementById('postprocessTime').textContent = `${performanceStats.postprocessTime.toFixed(2)}ms`;
    document.getElementById('totalTime').textContent = `${performanceStats.totalTime.toFixed(2)}ms`;
}

// Image preprocessing
function preprocessImage(imageData, width, height) {
    const startTime = performance.now();
    
    const [targetHeight, targetWidth] = currentConfig.inputSize;
    const channels = currentConfig.inputChannels;
    
    const input = new Float32Array(channels * targetHeight * targetWidth);
    
    for (let y = 0; y < targetHeight; y++) {
        for (let x = 0; x < targetWidth; x++) {
            const pixelIndex = (y * targetWidth + x) * 4;
            
            // Get RGB values and normalize
            const r = imageData.data[pixelIndex] / 255.0;
            const g = imageData.data[pixelIndex + 1] / 255.0;
            const b = imageData.data[pixelIndex + 2] / 255.0;
            
            // ImageNet normalization
            const rNorm = (r - currentConfig.mean[0]) / currentConfig.std[0];
            const gNorm = (g - currentConfig.mean[1]) / currentConfig.std[1];
            const bNorm = (b - currentConfig.mean[2]) / currentConfig.std[2];
            
            // CHW format
            const baseIndex = y * targetWidth + x;
            input[baseIndex] = rNorm;
            input[baseIndex + targetHeight * targetWidth] = gNorm;
            input[baseIndex + 2 * targetHeight * targetWidth] = bNorm;
        }
    }
    
    performanceStats.preprocessTime = performance.now() - startTime;
    return input;
}

// Post-process output and overlay on original image
function postprocessOutput(output, originalImageData) {
    const startTime = performance.now();
    
    const [height, width] = currentConfig.inputSize;
    const outputData = output.data;
    
    // Create result image data, copy original image
    const resultImageData = new ImageData(width, height);
    resultImageData.data.set(originalImageData.data);
    
    // Apply heatmap color mapping overlay on original image
     for (let i = 0; i < outputData.length; i++) {
         const value = Math.max(0, Math.min(1, outputData[i]));
         const pixelIndex = i * 4;
         
         if (value > 0.7) {
             // High confidence - red overlay
             resultImageData.data[pixelIndex] = Math.min(255, Math.floor(resultImageData.data[pixelIndex] * 0.3 + 180));
             resultImageData.data[pixelIndex + 1] = Math.floor(resultImageData.data[pixelIndex + 1] * 0.3);
             resultImageData.data[pixelIndex + 2] = Math.floor(resultImageData.data[pixelIndex + 2] * 0.3);
         } else if (value > 0.3) {
             // Medium confidence - orange overlay
             resultImageData.data[pixelIndex] = Math.min(255, Math.floor(resultImageData.data[pixelIndex] * 0.5 + 128));
             resultImageData.data[pixelIndex + 1] = Math.min(255, Math.floor(resultImageData.data[pixelIndex + 1] * 0.5 + 64));
             resultImageData.data[pixelIndex + 2] = Math.floor(resultImageData.data[pixelIndex + 2] * 0.5);
         }
     }
    
    performanceStats.postprocessTime = performance.now() - startTime;
    
    return resultImageData;
}

// Execute prediction
async function predict() {
    if (!isModelLoaded) {
        updateStatus('Please load model first', 'error');
        return;
    }
    
    const canvas = document.getElementById('inputCanvas');
    const ctx = canvas.getContext('2d');
    
    try {
        const totalStartTime = performance.now();
        
        updateStatus('Processing image...', 'loading');
        
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const inputTensor = preprocessImage(imageData, canvas.width, canvas.height);
        
        const [height, width] = currentConfig.inputSize;
        const input = new ort.Tensor('float32', inputTensor, [1, currentConfig.inputChannels, height, width]);
        
        updateStatus('Running inference...', 'loading');
        
        const inferenceStartTime = performance.now();
        const results = await session.run({ [session.inputNames[0]]: input });
        performanceStats.inferenceTime = performance.now() - inferenceStartTime;
        
        const output = results[session.outputNames[0]];
        
        updateStatus('Generating results...', 'loading');
        
        const outputImageData = postprocessOutput(output, imageData);
        const outputCanvas = document.getElementById('outputCanvas');
        const outputCtx = outputCanvas.getContext('2d');
        outputCtx.putImageData(outputImageData, 0, 0);
        
        performanceStats.totalTime = performance.now() - totalStartTime;
        updatePerformanceStats();
        
        updateStatus(`Segmentation completed! Total time: ${performanceStats.totalTime.toFixed(2)}ms`, 'success');
        
    } catch (error) {
        console.error('Prediction failed:', error);
        updateStatus('Prediction failed: ' + error.message, 'error');
    }
}

// Handle file selection
document.getElementById('imageInput').addEventListener('change', function(event) {
    const file = event.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            const img = new Image();
            img.onload = function() {
                const canvas = document.getElementById('inputCanvas');
                const ctx = canvas.getContext('2d');
                
                // Clear canvas
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                
                // Calculate scale ratio to maintain aspect ratio
                const scale = Math.min(canvas.width / img.width, canvas.height / img.height);
                const scaledWidth = img.width * scale;
                const scaledHeight = img.height * scale;
                
                // Center drawing
                const x = (canvas.width - scaledWidth) / 2;
                const y = (canvas.height - scaledHeight) / 2;
                
                ctx.drawImage(img, x, y, scaledWidth, scaledHeight);
                
                document.getElementById('predictBtn').disabled = !isModelLoaded;
                updateStatus(isModelLoaded ? 'Image loaded, click to start segmentation' : 'Please load model first', isModelLoaded ? '' : 'error');
            };
            img.src = e.target.result;
        };
        reader.readAsDataURL(file);
    }
});

// Load sample image
function loadSampleImage() {
    const canvas = document.getElementById('inputCanvas');
    const ctx = canvas.getContext('2d');
    
    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Create gradient background
    const gradient = ctx.createLinearGradient(0, 0, canvas.width, canvas.height);
    gradient.addColorStop(0, '#f0f0f0');
    gradient.addColorStop(1, '#e0e0e0');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    // Draw an ellipse as head example
    ctx.fillStyle = '#8B4513';
    ctx.beginPath();
    ctx.ellipse(canvas.width/2, canvas.height/2.2, canvas.width/3, canvas.height/2.5, 0, 0, 2 * Math.PI);
    ctx.fill();
    
    // Add some details - eyes
    ctx.fillStyle = '#654321';
    ctx.beginPath();
    ctx.ellipse(canvas.width/2.3, canvas.height/2.8, 8, 12, 0, 0, 2 * Math.PI);
    ctx.fill();
    
    ctx.beginPath();
    ctx.ellipse(canvas.width/1.7, canvas.height/2.8, 8, 12, 0, 0, 2 * Math.PI);
    ctx.fill();
    
    // Add mouth
    ctx.strokeStyle = '#654321';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(canvas.width/2, canvas.height/2.1, 15, 0, Math.PI);
    ctx.stroke();
    
    document.getElementById('predictBtn').disabled = !isModelLoaded;
    updateStatus(isModelLoaded ? 'Sample image loaded, click to start segmentation' : 'Please load model first', isModelLoaded ? '' : 'error');
}

// Clear canvas
function clearCanvas() {
    const inputCanvas = document.getElementById('inputCanvas');
    const outputCanvas = document.getElementById('outputCanvas');
    const inputCtx = inputCanvas.getContext('2d');
    const outputCtx = outputCanvas.getContext('2d');
    
    inputCtx.clearRect(0, 0, inputCanvas.width, inputCanvas.height);
    outputCtx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);
    
    // Reset performance statistics
    performanceStats = {
        preprocessTime: 0,
        inferenceTime: 0,
        postprocessTime: 0,
        totalTime: 0
    };
    updatePerformanceStats();
    
    document.getElementById('predictBtn').disabled = true;
    updateStatus('Canvas cleared', '');
}

// Download result
function downloadResult() {
    const canvas = document.getElementById('outputCanvas');
    const link = document.createElement('a');
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
    link.download = `segmentation_result_${timestamp}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
}

// Show overlay effect
function showOverlay() {
    const inputCanvas = document.getElementById('inputCanvas');
    const outputCanvas = document.getElementById('outputCanvas');
    const inputCtx = inputCanvas.getContext('2d');
    const outputCtx = outputCanvas.getContext('2d');
    
    // Create temporary canvas for overlay
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = inputCanvas.width;
    tempCanvas.height = inputCanvas.height;
    const tempCtx = tempCanvas.getContext('2d');
    
    // Draw original image
    tempCtx.drawImage(inputCanvas, 0, 0);
    
    // Overlay segmentation result (semi-transparent)
    tempCtx.globalAlpha = 0.3;
    tempCtx.globalCompositeOperation = 'multiply';
    tempCtx.drawImage(outputCanvas, 0, 0);
    
    // Display overlay result
    outputCtx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);
    outputCtx.drawImage(tempCanvas, 0, 0);
    
    updateStatus('Overlay effect displayed', 'success');
}

// Comparison display
function showComparison() {
    const inputCanvas = document.getElementById('inputCanvas');
    const outputCanvas = document.getElementById('outputCanvas');
    const inputCtx = inputCanvas.getContext('2d');
    const outputCtx = outputCanvas.getContext('2d');
    
    // Create comparison canvas
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = outputCanvas.width;
    tempCanvas.height = outputCanvas.height;
    const tempCtx = tempCanvas.getContext('2d');
    
    // Left half shows original image
    tempCtx.drawImage(inputCanvas, 0, 0, inputCanvas.width/2, inputCanvas.height, 
                     0, 0, tempCanvas.width/2, tempCanvas.height);
    
    // Right half shows segmentation result
    const outputImageData = outputCtx.getImageData(0, 0, outputCanvas.width, outputCanvas.height);
    tempCtx.putImageData(outputImageData, tempCanvas.width/2, 0, 
                        0, 0, tempCanvas.width/2, tempCanvas.height);
    
    // Draw dividing line
    tempCtx.strokeStyle = '#ff0000';
    tempCtx.lineWidth = 2;
    tempCtx.beginPath();
    tempCtx.moveTo(tempCanvas.width/2, 0);
    tempCtx.lineTo(tempCanvas.width/2, tempCanvas.height);
    tempCtx.stroke();
    
    // Display comparison result
    outputCtx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);
    outputCtx.drawImage(tempCanvas, 0, 0);
    
    updateStatus('Comparison effect displayed', 'success');
}

// Reset configuration
function resetConfig() {
    document.getElementById('modelPath').value = '../outputs/train/model_weights_best.onnx';
    document.getElementById('inputWidth').value = '512';
    document.getElementById('inputHeight').value = '512';
    document.getElementById('inputChannels').value = '3';
    
    updateStatus('Configuration reset', '');
}

// Initialization after page load
window.addEventListener('load', function() {
    // Auto load model
    initModel();
    
    // Initialize performance statistics display
    updatePerformanceStats();
    
    // Add drag and drop upload functionality
    const inputCanvas = document.getElementById('inputCanvas');
    
    inputCanvas.addEventListener('dragover', function(e) {
        e.preventDefault();
        inputCanvas.style.borderColor = '#4facfe';
    });
    
    inputCanvas.addEventListener('dragleave', function(e) {
        e.preventDefault();
        inputCanvas.style.borderColor = '#dee2e6';
    });
    
    inputCanvas.addEventListener('drop', function(e) {
        e.preventDefault();
        inputCanvas.style.borderColor = '#dee2e6';
        
        const files = e.dataTransfer.files;
        if (files.length > 0 && files[0].type.startsWith('image/')) {
            const file = files[0];
            const reader = new FileReader();
            reader.onload = function(event) {
                const img = new Image();
                img.onload = function() {
                    const ctx = inputCanvas.getContext('2d');
                    ctx.clearRect(0, 0, inputCanvas.width, inputCanvas.height);
                    
                    const scale = Math.min(inputCanvas.width / img.width, inputCanvas.height / img.height);
                    const scaledWidth = img.width * scale;
                    const scaledHeight = img.height * scale;
                    const x = (inputCanvas.width - scaledWidth) / 2;
                    const y = (inputCanvas.height - scaledHeight) / 2;
                    
                    ctx.drawImage(img, x, y, scaledWidth, scaledHeight);
                    
                    document.getElementById('predictBtn').disabled = !isModelLoaded;
                    updateStatus(isModelLoaded ? 'Image loaded, click to start segmentation' : 'Please load model first', isModelLoaded ? '' : 'error');
                };
                img.src = event.target.result;
            };
            reader.readAsDataURL(file);
        }
    });
});

// Keyboard shortcuts
document.addEventListener('keydown', function(e) {
    if (e.ctrlKey || e.metaKey) {
        switch(e.key) {
            case 'Enter':
                e.preventDefault();
                if (isModelLoaded && !document.getElementById('predictBtn').disabled) {
                    predict();
                }
                break;
            case 'r':
                e.preventDefault();
                clearCanvas();
                break;
            case 's':
                e.preventDefault();
                downloadResult();
                break;
        }
    }
});