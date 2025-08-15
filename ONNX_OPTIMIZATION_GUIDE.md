# ONNX Model Optimization Guide

This guide introduces various methods to reduce ONNX model size and improve inference speed.

## 🎯 Optimization Methods Overview

### 1. Dynamic Quantization
**Most Recommended Method** - Simple and effective, typically reduces model size by 50-75%

```bash
# Using our optimization script
python optimize_onnx_model.py your_model.onnx --quantize uint8

# Or manually using onnxruntime
python -c "
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic('input.onnx', 'output_quantized.onnx', weight_type=QuantType.QUInt8)
"
```

**Advantages:**
- Significantly reduces file size (typically 50-75% reduction)
- Improves CPU inference speed
- Simple implementation, no calibration data required
- Minimal accuracy loss

**Disadvantages:**
- May have slight accuracy loss
- Primarily suitable for CPU inference

### 2. ORT Format Conversion
Optimizes the model specifically for ONNXRuntime with graph optimizations

```bash
# Using our optimization script
python optimize_onnx_model.py your_model.onnx --ort
```

**Advantages:**
- Improves inference speed
- Hardware-specific optimizations
- No accuracy loss
- Suitable for both CPU and GPU

**Disadvantages:**
- Limited size reduction
- ONNXRuntime specific

### 3. Static Quantization
Uses calibration dataset for more precise quantization

```bash
# Requires calibration dataset preparation
python -c "
from onnxruntime.quantization import quantize_static, CalibrationDataReader
# Need to implement CalibrationDataReader class
# quantize_static('input.onnx', 'output.onnx', calibration_data_reader)
"
```

**Advantages:**
- Better quantization results
- Smaller accuracy loss

**Disadvantages:**
- Requires calibration dataset
- Complex implementation

### 4. Model Pruning
Removes unimportant weights and connections

**Note:** Needs to be performed during PyTorch training phase, then converted to ONNX

### 5. Knowledge Distillation
Trains a smaller student model to mimic the behavior of a larger model

## 🚀 Quick Start

### Using Our Optimization Script

```bash
# Dynamic quantization with verification
python optimize_onnx_model.py your_model.onnx --quantize uint8 --verify

# ORT format conversion with benchmarking
python optimize_onnx_model.py your_model.onnx --ort --benchmark

# Combined optimization
python optimize_onnx_model.py your_model.onnx --quantize uint8 --ort --verify --benchmark

# Specify output directory
python optimize_onnx_model.py your_model.onnx --quantize uint8 --output-dir ./optimized_models
```

### Manual Optimization Example

```python
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

# 1. Dynamic quantization
quantize_dynamic(
    model_input='original_model.onnx',
    model_output='quantized_model.onnx',
    weight_type=QuantType.QUInt8
)

# 2. Check file size
import os
original_size = os.path.getsize('original_model.onnx') / (1024 * 1024)
quantized_size = os.path.getsize('quantized_model.onnx') / (1024 * 1024)
print(f"Original size: {original_size:.2f} MB")
print(f"Quantized size: {quantized_size:.2f} MB")
print(f"Reduction: {(1 - quantized_size/original_size)*100:.1f}%")
```

## 📊 Performance Comparison

| Optimization Method | File Size Reduction | Inference Speed Improvement | Accuracy Loss | Implementation Difficulty |
|-------------------|-------------------|---------------------------|---------------|-------------------------|
| Dynamic Quantization | 50-75% | 1.5-3x | Very Small | Simple |
| ORT Format | 5-15% | 1.1-1.5x | None | Simple |
| Static Quantization | 60-80% | 2-4x | Small | Medium |
| Model Pruning | 30-90% | 1.2-5x | Medium | Complex |
| Knowledge Distillation | 50-95% | 2-10x | Medium | Complex |

## 💡 Best Practices

### 1. Choosing the Right Optimization Strategy

**For most scenarios:**
```bash
# Recommended optimization workflow
python optimize_onnx_model.py your_model.onnx --quantize uint8 --verify
```

**For CPU inference:**
- Prioritize dynamic quantization
- Combine with ORT format conversion

**For GPU inference:**
- Prioritize ORT format conversion
- Use quantization cautiously (may not improve speed)

**For mobile devices:**
- Use dynamic quantization
- Consider model pruning
- Consider knowledge distillation

### 2. Validating Optimization Results

```python
# Verify accuracy
import numpy as np
import onnxruntime as ort

def compare_models(original_path, optimized_path):
    # Create test input
    test_input = np.random.randn(1, 3, 512, 512).astype(np.float32)
    
    # Original model inference
    original_session = ort.InferenceSession(original_path)
    original_output = original_session.run(None, {'input': test_input})[0]
    
    # Optimized model inference
    optimized_session = ort.InferenceSession(optimized_path)
    optimized_output = optimized_session.run(None, {'input': test_input})[0]
    
    # Calculate differences
    max_diff = np.max(np.abs(original_output - optimized_output))
    mean_diff = np.mean(np.abs(original_output - optimized_output))
    
    print(f"Max difference: {max_diff:.6f}")
    print(f"Mean difference: {mean_diff:.6f}")
    
    return max_diff < 1e-3  # Acceptable difference threshold

# Usage example
compare_models('original.onnx', 'quantized.onnx')
```

### 3. Benchmarking

```python
import time
import onnxruntime as ort
import numpy as np

def benchmark_model(model_path, num_runs=100):
    session = ort.InferenceSession(model_path)
    test_input = np.random.randn(1, 3, 512, 512).astype(np.float32)
    input_name = session.get_inputs()[0].name
    
    # Warmup
    for _ in range(10):
        session.run(None, {input_name: test_input})
    
    # Benchmark
    start_time = time.time()
    for _ in range(num_runs):
        session.run(None, {input_name: test_input})
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_runs * 1000
    print(f"Average inference time: {avg_time:.2f} ms")
    print(f"Inference speed: {1000/avg_time:.1f} FPS")
    
    return avg_time

# Usage example
original_time = benchmark_model('original.onnx')
optimized_time = benchmark_model('optimized.onnx')
speedup = original_time / optimized_time
print(f"Speedup: {speedup:.2f}x")
```

## 🔧 Advanced Optimization Techniques

### 1. Custom Quantization Configuration

```python
from onnxruntime.quantization import quantize_dynamic, QuantType

# Using different quantization types
quantize_dynamic(
    'input.onnx', 'output_int8.onnx', 
    weight_type=QuantType.QInt8  # Signed INT8
)

quantize_dynamic(
    'input.onnx', 'output_uint8.onnx', 
    weight_type=QuantType.QUInt8  # Unsigned INT8 (recommended)
)
```

### 2. Selective Quantization

```python
# Quantize only specific operation types
from onnxruntime.quantization import quantize_dynamic

quantize_dynamic(
    'input.onnx', 'output.onnx',
    weight_type=QuantType.QUInt8,
    nodes_to_quantize=['Conv', 'MatMul']  # Only quantize convolution and matrix multiplication
)
```

### 3. Model Analysis

```python
import onnx

def analyze_model(model_path):
    model = onnx.load(model_path)
    
    # Count operation types
    op_types = {}
    for node in model.graph.node:
        op_type = node.op_type
        op_types[op_type] = op_types.get(op_type, 0) + 1
    
    print("Model operation statistics:")
    for op_type, count in sorted(op_types.items()):
        print(f"  {op_type}: {count}")
    
    # Count parameters
    total_params = 0
    for initializer in model.graph.initializer:
        param_size = 1
        for dim in initializer.dims:
            param_size *= dim
        total_params += param_size
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Estimated model size: {total_params * 4 / (1024*1024):.2f} MB (FP32)")

# Usage example
analyze_model('your_model.onnx')
```

## ⚠️ Important Notes

1. **Accuracy Validation**: Always verify model accuracy after quantization
2. **Hardware Compatibility**: Some optimizations work better on specific hardware
3. **Inference Framework**: Different inference frameworks have varying optimization support
4. **Model Architecture**: Some architectures (like Transformers) are more sensitive to quantization
5. **Data Types**: Ensure input data types match the optimized model

## 🔍 Troubleshooting

### Common Issues

1. **Severe accuracy degradation after quantization**
   - Try static quantization
   - Adjust quantization parameters
   - Consider mixed precision

2. **No inference speed improvement after optimization**
   - Check hardware support
   - Try different inference providers
   - Verify model is loaded correctly

3. **Model conversion failure**
   - Check ONNX version compatibility
   - Validate original model validity
   - Review detailed error messages

### Debugging Tips

```python
# Enable verbose logging
import onnxruntime as ort
ort.set_default_logger_severity(0)  # Show all logs

# Check model validity
import onnx
model = onnx.load('your_model.onnx')
onnx.checker.check_model(model)
print("Model validation passed")
```

## 📚 Reference Resources

- [ONNX Runtime Official Documentation](https://onnxruntime.ai/docs/)
- [ONNX Runtime Quantization Guide](https://onnxruntime.ai/docs/performance/quantization.html)
- [ONNX Optimizer Documentation](https://github.com/onnx/optimizer)
- [Model Optimization Best Practices](https://onnxruntime.ai/docs/performance/model-optimizations/)

---

**Summary:** For most application scenarios, dynamic quantization is recommended as the primary optimization method. It's simple and effective, typically reducing model size by 50-75% while maintaining good accuracy. Combining with ORT format conversion can achieve even better results.