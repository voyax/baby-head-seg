#!/usr/bin/env python3
"""
模型转换为 ONNX 格式脚本
支持将训练好的 PyTorch 模型转换为 ONNX 格式，以便在 onnxruntime-web 中运行
"""

import os
import argparse
from pathlib import Path
import numpy as np
import torch
import onnx
import onnxruntime as ort
from src.model import BabyHeadSegmentationModel
from src.utils import load_config


def load_model(model_path, config_path=None, device='cpu'):
    """
    加载 PyTorch 模型
    """
    # 加载配置
    if config_path:
        config = load_config(config_path)
    else:
        # 尝试从检查点加载配置
        checkpoint = torch.load(model_path, map_location='cpu')
        config = checkpoint.get('config', {
            'model': {
                'architecture': 'UNet',
                'encoder_name': 'mobilenet_v2',
                'in_channels': 3,
                'classes': 1,
                'activation': 'sigmoid',
                'image_size': [512, 512]
            }
        })
    
    # 创建模型
    model = BabyHeadSegmentationModel(
        architecture=config['model']['architecture'],
        encoder_name=config['model']['encoder_name'],
        encoder_weights='imagenet',  # 转换时使用预训练权重以保持兼容性
        in_channels=config['model']['in_channels'],
        classes=config['model']['classes'],
        activation=config['model']['activation']
    )
    
    # 加载权重
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    return model, config


def convert_to_onnx(model, config, output_path, opset_version=11, dynamic_batch=False):
    """
    将 PyTorch 模型转换为 ONNX 格式
    
    Args:
        model: PyTorch 模型
        config: 配置信息
        output_path: 输出 ONNX 文件路径
        opset_version: ONNX opset 版本
        dynamic_batch: 是否支持动态批次大小
    """
    # 获取输入尺寸
    image_size = config['model']['image_size']
    in_channels = config['model']['in_channels']
    
    # 创建示例输入
    dummy_input = torch.randn(1, in_channels, image_size[0], image_size[1])
    
    # 设置输入输出名称
    input_names = ['input']
    output_names = ['output']
    
    # 设置动态轴（如果需要）
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    
    print(f"开始转换模型到 ONNX 格式...")
    print(f"  输入形状: {dummy_input.shape}")
    print(f"  输出路径: {output_path}")
    print(f"  ONNX opset 版本: {opset_version}")
    print(f"  动态批次: {dynamic_batch}")
    
    # 转换为 ONNX
    torch.onnx.export(
        model,
        (dummy_input,),  # 输入需要是元组格式
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        verbose=False
    )
    
    print(f"✅ 模型已成功转换为 ONNX 格式")
    
    # 验证 ONNX 模型
    try:
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print(f"✅ ONNX 模型验证通过")
    except Exception as e:
        print(f"❌ ONNX 模型验证失败: {e}")
        return False
    
    return True


def verify_onnx_model(onnx_path, pytorch_model, config, tolerance=1e-5):
    """
    验证 ONNX 模型输出与 PyTorch 模型输出的一致性
    """
    print(f"\n验证 ONNX 模型输出一致性...")
    
    # 创建测试输入
    image_size = config['model']['image_size']
    in_channels = config['model']['in_channels']
    test_input = torch.randn(1, in_channels, image_size[0], image_size[1])
    
    # PyTorch 模型推理
    pytorch_model.eval()
    with torch.no_grad():
        pytorch_output = pytorch_model(test_input).numpy()
    
    # ONNX 模型推理
    ort_session = ort.InferenceSession(onnx_path)
    ort_inputs = {ort_session.get_inputs()[0].name: test_input.numpy()}
    onnx_output = ort_session.run(None, ort_inputs)[0]
    
    # 比较输出
    max_diff = np.max(np.abs(pytorch_output - onnx_output))
    mean_diff = np.mean(np.abs(pytorch_output - onnx_output))
    
    print(f"  输出差异统计:")
    print(f"    最大差异: {max_diff:.8f}")
    print(f"    平均差异: {mean_diff:.8f}")
    print(f"    容忍度: {tolerance}")
    
    if max_diff < tolerance:
        print(f"✅ 输出一致性验证通过")
        return True
    else:
        print(f"❌ 输出一致性验证失败，差异超过容忍度")
        return False


def get_model_info(onnx_path):
    """
    获取 ONNX 模型信息
    """
    onnx_model = onnx.load(onnx_path)
    
    # 获取输入输出信息
    inputs = [(input.name, [dim.dim_value for dim in input.type.tensor_type.shape.dim]) 
              for input in onnx_model.graph.input]
    outputs = [(output.name, [dim.dim_value for dim in output.type.tensor_type.shape.dim]) 
               for output in onnx_model.graph.output]
    
    # 获取文件大小
    file_size = os.path.getsize(onnx_path) / (1024 * 1024)  # MB
    
    print(f"\nONNX 模型信息:")
    print(f"  文件路径: {onnx_path}")
    print(f"  文件大小: {file_size:.2f} MB")
    print(f"  ONNX 版本: {onnx_model.opset_import[0].version}")
    print(f"  输入: {inputs}")
    print(f"  输出: {outputs}")
    
    return {
        'file_path': onnx_path,
        'file_size_mb': file_size,
        'opset_version': onnx_model.opset_import[0].version,
        'inputs': inputs,
        'outputs': outputs
    }


def enhanced_verify_onnx_model(onnx_path, pytorch_model, config, tolerance=1e-5, num_test_samples=3):
    """
    增强的 ONNX 模型验证，包含多个测试样本和详细的统计信息
    """
    try:
        import onnxruntime as ort
        import numpy as np
        
        # 加载 ONNX 模型
        session = ort.InferenceSession(onnx_path)
        
        # 获取输入输出信息
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        
        print(f"  ONNX 输入: {input_name}")
        print(f"  ONNX 输出: {output_name}")
        
        # 设置模型为评估模式
        pytorch_model.eval()
        
        all_max_diffs = []
        all_mean_diffs = []
        
        for i in range(num_test_samples):
            print(f"\n  测试样本 {i+1}/{num_test_samples}:")
            
            # 创建随机测试输入
            input_shape = [1, config['model']['in_channels']] + config['model']['image_size']
            test_input = torch.randn(*input_shape, dtype=torch.float32)
            
            # PyTorch 推理
            with torch.no_grad():
                pytorch_output = pytorch_model(test_input)
                if isinstance(pytorch_output, dict):
                    pytorch_output = pytorch_output['out']
                pytorch_result = pytorch_output.numpy()
            
            # ONNX 推理
            onnx_result = session.run([output_name], {input_name: test_input.numpy()})[0]
            
            # 确保 onnx_result 是 numpy 数组
            if not isinstance(onnx_result, np.ndarray):
                onnx_result = np.array(onnx_result)
            
            # 计算差异
            diff = np.abs(pytorch_result - onnx_result)
            max_diff = np.max(diff)
            mean_diff = np.mean(diff)
            
            all_max_diffs.append(max_diff)
            all_mean_diffs.append(mean_diff)
            
            print(f"    最大差异: {max_diff:.8f}")
            print(f"    平均差异: {mean_diff:.8f}")
            print(f"    输出形状: {onnx_result.shape}")
            print(f"    输出范围: [{np.min(onnx_result):.6f}, {np.max(onnx_result):.6f}]")
        
        # 总体统计
        overall_max_diff = max(all_max_diffs)
        overall_mean_diff = np.mean(all_mean_diffs)
        
        print(f"\n  📊 验证统计:")
        print(f"    总体最大差异: {overall_max_diff:.8f}")
        print(f"    总体平均差异: {overall_mean_diff:.8f}")
        print(f"    容忍度: {tolerance}")
        
        # 判断是否通过验证
        if overall_max_diff < tolerance:
            print(f"  ✅ 验证通过 (差异 < {tolerance})")
            return True
        else:
            print(f"  ⚠️  验证失败 (差异 {overall_max_diff:.8f} >= {tolerance})")
            return False
            
    except ImportError:
        print(f"  ⚠️  跳过验证: 需要安装 onnxruntime")
        return True
    except Exception as e:
        print(f"  ❌ 验证出错: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='将 PyTorch 模型转换为 ONNX 格式')
    parser.add_argument('--model', required=True, help='PyTorch 模型文件路径')
    parser.add_argument('--config', help='配置文件路径')
    parser.add_argument('--output', help='输出 ONNX 文件路径')
    parser.add_argument('--opset-version', type=int, default=11, help='ONNX opset 版本')
    parser.add_argument('--dynamic-batch', action='store_true', help='支持动态批次大小')
    parser.add_argument('--verify', action='store_true', help='验证转换后的模型')
    parser.add_argument('--tolerance', type=float, default=1e-5, help='验证容忍度')
    
    args = parser.parse_args()
    
    # 检查输入文件
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    # 设置输出路径
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = model_path.parent / f"{model_path.stem}.onnx"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"🚀 开始模型转换")
    print(f"  输入模型: {model_path}")
    print(f"  配置文件: {args.config or '从模型文件加载'}")
    print(f"  输出路径: {output_path}")
    
    try:
        # 加载模型
        print(f"\n📦 加载 PyTorch 模型...")
        model, config = load_model(str(model_path), args.config)
        print(f"✅ 模型加载成功")
        print(f"  架构: {config['model']['architecture']}")
        print(f"  编码器: {config['model']['encoder_name']}")
        print(f"  输入尺寸: {config['model']['image_size']}")
        
        # 转换为 ONNX
        print(f"\n🔄 转换为 ONNX 格式...")
        success = convert_to_onnx(
            model, config, str(output_path), 
            args.opset_version, args.dynamic_batch
        )
        
        if not success:
            print(f"❌ 转换失败")
            return
        
        # 获取模型信息
        model_info = get_model_info(str(output_path))
        
        # 验证模型
        if args.verify:
            print(f"\n🔍 验证模型输出一致性...")
            verify_success = enhanced_verify_onnx_model(
                str(output_path), model, config, args.tolerance
            )
            if not verify_success:
                print(f"⚠️  验证失败，但 ONNX 文件已生成")
        
        print(f"\n🎉 转换完成！")
        print(f"  ONNX 文件: {output_path}")
        print(f"  文件大小: {model_info['file_size_mb']:.2f} MB")
        
    except Exception as e:
        print(f"❌ 转换过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()