#!/usr/bin/env python3
"""
ONNX Model Optimization Tool - Focus on Dynamic Quantization and ORT Format Conversion

Features:
1. Dynamic Quantization - Significantly reduce model size
2. ORT Format Conversion - Optimized format for ONNXRuntime
3. Model Verification and Performance Benchmarking

Author: AI Assistant
Version: 2.0
"""

import os
import argparse
import time
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from typing import Dict, List, Tuple, Optional, Any


def get_model_info(model_path: str) -> Dict[str, Any]:
    """
    Get basic model information.
    
    Args:
        model_path: Path to the ONNX model
        
    Returns:
        Dictionary containing model information
    """
    try:
        model = onnx.load(model_path)
        
        # Get input/output information
        input_info = []
        for input_tensor in model.graph.input:
            shape = [
                dim.dim_value if dim.dim_value > 0 else 'dynamic' 
                for dim in input_tensor.type.tensor_type.shape.dim
            ]
            input_info.append((input_tensor.name, shape))
        
        output_info = []
        for output_tensor in model.graph.output:
            shape = [
                dim.dim_value if dim.dim_value > 0 else 'dynamic' 
                for dim in output_tensor.type.tensor_type.shape.dim
            ]
            output_info.append((output_tensor.name, shape))
        
        file_size = os.path.getsize(model_path) / (1024 * 1024)
        
        return {
            'File Path': model_path,
            'File Size': f'{file_size:.2f} MB',
            'Input Info': input_info[0] if input_info else 'Unknown',
            'Output Info': output_info[0] if output_info else 'Unknown'
        }
    except Exception as e:
        return {'Error': str(e)}


def quantize_dynamic_onnx(model_path: str, output_path: str, weight_type: str = 'uint8') -> Tuple[bool, float]:
    """
    Apply dynamic quantization to ONNX model.
    
    Args:
        model_path: Input model path
        output_path: Output quantized model path
        weight_type: Weight type for quantization ('uint8' or 'int8')
        
    Returns:
        Tuple of (success, size_reduction_percentage)
    """
    print(f"  Input model: {model_path}")
    print(f"  Output model: {output_path}")
    
    # Weight type mapping
    weight_type_map = {
        'uint8': QuantType.QUInt8,
        'int8': QuantType.QInt8
    }
    
    if weight_type not in weight_type_map:
        print(f"❌ Unsupported weight type: {weight_type}")
        return False, 0.0
    
    try:
        print(f"  Weight type: {weight_type.upper()}")
        
        quantize_dynamic(
            model_input=model_path,
            model_output=output_path,
            weight_type=weight_type_map[weight_type]
        )
        
        # Calculate file size reduction
        original_size = os.path.getsize(model_path) / (1024 * 1024)
        quantized_size = os.path.getsize(output_path) / (1024 * 1024)
        reduction = (1 - quantized_size / original_size) * 100
        
        print(f"✅ Dynamic quantization completed")
        print(f"  Original size: {original_size:.2f} MB")
        print(f"  Quantized size: {quantized_size:.2f} MB")
        print(f"  Reduction: {reduction:.1f}%")
        
        return True, reduction
        
    except Exception as e:
        print(f"❌ Dynamic quantization failed: {e}")
        return False, 0.0


def convert_to_ort(model_path: str, output_path: str) -> Tuple[bool, float]:
    """
    Convert ONNX model to ORT format.
    
    Args:
        model_path: Input model path
        output_path: Output ORT model path
        
    Returns:
        Tuple of (success, size_reduction_percentage)
    """
    print(f"  Input model: {model_path}")
    print(f"  Output model: {output_path}")
    
    try:
        # Create inference session with graph optimization enabled
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.optimized_model_filepath = output_path
        
        # Load model and save optimized version
        session = ort.InferenceSession(model_path, session_options)
        
        # Calculate file size
        original_size = os.path.getsize(model_path) / (1024 * 1024)
        ort_size = os.path.getsize(output_path) / (1024 * 1024)
        reduction = (1 - ort_size / original_size) * 100
        
        print(f"✅ ORT format conversion completed")
        print(f"  Original size: {original_size:.2f} MB")
        print(f"  ORT size: {ort_size:.2f} MB")
        print(f"  Reduction: {reduction:.1f}%")
        print(f"  Note: Generated model may contain hardware-specific optimizations")
        
        return True, reduction
        
    except Exception as e:
        print(f"❌ ORT format conversion failed: {e}")
        return False, 0.0


def verify_optimized_model(original_path: str, optimized_path: str, tolerance: float = 1e-3) -> bool:
    """
    Verify the accuracy of optimized model.
    
    Args:
        original_path: Path to original model
        optimized_path: Path to optimized model
        tolerance: Tolerance for verification
        
    Returns:
        True if verification passes, False otherwise
    """
    try:
        # Create inference sessions
        original_session = ort.InferenceSession(original_path)
        optimized_session = ort.InferenceSession(optimized_path)
        
        # Get input information
        input_name = original_session.get_inputs()[0].name
        input_shape = original_session.get_inputs()[0].shape
        
        # Handle dynamic dimensions
        test_shape = []
        for dim in input_shape:
            if isinstance(dim, str) or dim == -1:
                test_shape.append(1)  # Set dynamic dimension to 1
            else:
                test_shape.append(dim)
        
        # Generate test input
        test_input = np.random.randn(*test_shape).astype(np.float32)
        
        # Original model inference
        original_output = original_session.run(None, {input_name: test_input})[0]
        
        # Optimized model inference
        optimized_output = optimized_session.run(None, {input_name: test_input})[0]
        
        # Convert to numpy arrays to ensure type consistency
        original_output = np.array(original_output)
        optimized_output = np.array(optimized_output)
        
        # Calculate differences
        max_diff = np.max(np.abs(original_output - optimized_output))
        mean_diff = np.mean(np.abs(original_output - optimized_output))
        
        # Calculate relative difference
        original_abs = np.abs(original_output)
        relative_diff = np.mean(np.abs(original_output - optimized_output) / (original_abs + 1e-8))
        
        print(f"  Output difference statistics:")
        print(f"    Max absolute difference: {max_diff:.6f}")
        print(f"    Mean absolute difference: {mean_diff:.6f}")
        print(f"    Mean relative difference: {relative_diff:.6f}")
        print(f"    Tolerance: {tolerance}")
        
        if max_diff < tolerance:
            print(f"✅ Model verification passed")
            return True
        else:
            print(f"⚠️  Model verification failed, but this is normal for quantized models")
            return False
            
    except Exception as e:
        print(f"❌ Model verification failed: {e}")
        return False


def benchmark_model(original_path: str, optimized_path: Optional[str] = None, runs: int = 100) -> None:
    """
    Benchmark model inference speed.
    
    Args:
        original_path: Path to original model
        optimized_path: Path to optimized model (optional)
        runs: Number of benchmark runs
    """
    def benchmark_single_model(model_path: str, model_name: str) -> Optional[float]:
        """Benchmark a single model and return average inference time."""
        try:
            session = ort.InferenceSession(model_path)
            input_name = session.get_inputs()[0].name
            input_shape = session.get_inputs()[0].shape
            
            # Handle dynamic dimensions
            test_shape = []
            for dim in input_shape:
                if isinstance(dim, str) or dim == -1:
                    test_shape.append(1)
                else:
                    test_shape.append(dim)
            
            test_input = np.random.randn(*test_shape).astype(np.float32)
            
            # Warmup
            for _ in range(10):
                session.run(None, {input_name: test_input})
            
            # Benchmark
            times = []
            for _ in range(runs):
                start_time = time.time()
                session.run(None, {input_name: test_input})
                times.append((time.time() - start_time) * 1000)  # Convert to milliseconds
            
            avg_time = float(np.mean(times))
            fps = 1000 / avg_time
            
            print(f"  Average inference time: {avg_time:.2f} ms")
            print(f"  Inference speed: {fps:.1f} FPS")
            
            return avg_time
            
        except Exception as e:
            print(f"❌ Benchmark failed: {e}")
            return None
    
    print(f"Benchmarking original model...")
    print()
    print(f"⏱️  Benchmarking model inference speed...")
    original_time = benchmark_single_model(original_path, "Original Model")
    
    if optimized_path and os.path.exists(optimized_path):
        print()
        print(f"Benchmarking optimized model...")
        print()
        print(f"⏱️  Benchmarking model inference speed...")
        optimized_time = benchmark_single_model(optimized_path, "Optimized Model")
        
        if original_time and optimized_time:
            speedup = original_time / optimized_time
            print(f"  Speedup vs original model: {speedup:.2f}x")


def main() -> None:
    """
    Main function to handle command line arguments and execute optimization.
    """
    parser = argparse.ArgumentParser(
        description='ONNX Model Optimization Tool - Dynamic Quantization and ORT Format Conversion',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python optimize_onnx_model.py model.onnx --quantize uint8 --verify
  python optimize_onnx_model.py model.onnx --ort --benchmark
  python optimize_onnx_model.py model.onnx --quantize int8 --ort --verify --benchmark
        """
    )
    
    parser.add_argument('model', help='Input ONNX model path')
    parser.add_argument('--output-dir', help='Output directory (default: optimized folder in model directory)')
    
    # Optimization method options
    opt_group = parser.add_argument_group('Optimization Methods')
    opt_group.add_argument('--quantize', choices=['uint8', 'int8'], help='Apply dynamic quantization (specify weight type)')
    opt_group.add_argument('--ort', action='store_true', help='Convert to ORT format')
    
    # Verification and testing options
    test_group = parser.add_argument_group('Verification and Testing')
    test_group.add_argument('--verify', action='store_true', help='Verify optimized model')
    test_group.add_argument('--benchmark', action='store_true', help='Benchmark model performance')
    test_group.add_argument('--tolerance', type=float, default=1e-3, help='Verification tolerance (default: 1e-3)')
    test_group.add_argument('--runs', type=int, default=100, help='Number of benchmark runs (default: 100)')
    
    args = parser.parse_args()
    
    # Check input file
    if not os.path.exists(args.model):
        print(f"❌ Error: Model file does not exist: {args.model}")
        return
    
    # Check if any optimization method is specified
    if not any([args.quantize, args.ort]):
        print("❌ Error: Please specify at least one optimization method")
        print("💡 Use --help to see available options")
        return
    
    print("🚀 Starting ONNX Model Optimization")
    print(f"  Input model: {args.model}")
    
    # Set output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        model_dir = os.path.dirname(args.model)
        output_dir = os.path.join(model_dir, 'optimized')
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"  Output directory: {output_dir}")
    print()
    
    # Get model information
    print("📊 Model Information:")
    model_info = get_model_info(args.model)
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    print()
    
    # Execute optimizations
    current_model = args.model
    optimizations_applied = []
    results = []
    
    # Dynamic quantization
    if args.quantize:
        print("⚡ Applying dynamic quantization...")
        base_name = os.path.splitext(os.path.basename(args.model))[0]
        quant_output = os.path.join(output_dir, f"{base_name}_quantized_{args.quantize}.onnx")
        success, reduction = quantize_dynamic_onnx(current_model, quant_output, args.quantize)
        if success:
            current_model = quant_output
            optimizations_applied.append(f"Dynamic Quantization ({args.quantize.upper()})")
            results.append(('Dynamic Quantization', quant_output, reduction))
        print()
    
    # ORT format conversion
    if args.ort:
        print("🔄 Converting to ORT format...")
        base_name = os.path.splitext(os.path.basename(current_model))[0]
        ort_output = os.path.join(output_dir, f"{base_name}_ort.onnx")
        success, reduction = convert_to_ort(current_model, ort_output)
        if success:
            current_model = ort_output
            optimizations_applied.append("ORT Format")
            results.append(('ORT Format', ort_output, reduction))
        print()
    
    # Display optimization results summary
    if results:
        print("📊 Optimization Results Summary:")
        original_size = os.path.getsize(args.model) / (1024 * 1024)
        print(f"  Original model: {original_size:.2f} MB")
        
        for opt_name, opt_path, reduction in results:
            opt_size = os.path.getsize(opt_path) / (1024 * 1024)
            print(f"  {opt_name}: {opt_size:.2f} MB (reduced {reduction:.1f}%)")
        print()
    
    # Verify models
    if args.verify and current_model != args.model:
        for opt_name, opt_path, _ in results:
            print(f"Verifying {opt_name} model...")
            print()
            print(f"🔍 Verifying optimized model...")
            verify_optimized_model(args.model, opt_path, args.tolerance)
            print()
    
    # Benchmark models
    if args.benchmark:
        benchmark_model(args.model, current_model if current_model != args.model else None, args.runs)
        print()
    
    # Summary
    print("🎉 Optimization completed!")
    if optimizations_applied:
        print(f"  Applied optimizations: {', '.join(optimizations_applied)}")
        print(f"  Final model: {current_model}")
        
        # Display final file size comparison
        original_size = os.path.getsize(args.model) / (1024 * 1024)
        final_size = os.path.getsize(current_model) / (1024 * 1024)
        total_reduction = (1 - final_size / original_size) * 100
        print(f"  Total reduction: {total_reduction:.1f}% ({original_size:.2f} MB → {final_size:.2f} MB)")
    
    print(f"  All optimized models saved in: {output_dir}")
    print()
    print("💡 Usage recommendations:")
    print("  - Dynamic Quantization: Significantly reduces model size, suitable for CPU inference")
    print("  - ORT Format: Optimized for ONNXRuntime, improves inference speed")
    print("  - Recommend testing different versions for performance and accuracy in real applications")


if __name__ == '__main__':
    main()