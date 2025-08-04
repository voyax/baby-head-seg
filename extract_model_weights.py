#!/usr/bin/env python3
"""
从 checkpoint 文件中提取纯模型权重

这个脚本可以从完整的 checkpoint 文件中提取出纯模型权重，
生成更小的模型文件，适合推理部署使用。

使用方法:
    python extract_model_weights.py --checkpoint outputs/train/checkpoint_best.pth
    python extract_model_weights.py --checkpoint outputs/train/checkpoint_best.pth --output custom_weights.pth
"""

import argparse
import torch
from pathlib import Path


def extract_model_weights(checkpoint_path, output_path=None):
    """
    从 checkpoint 文件中提取模型权重
    
    Args:
        checkpoint_path (str): checkpoint 文件路径
        output_path (str, optional): 输出文件路径，如果不指定则自动生成
    
    Returns:
        str: 输出文件路径
    """
    checkpoint_path = Path(checkpoint_path)
    
    # 检查输入文件是否存在
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint 文件不存在: {checkpoint_path}")
    
    # 生成输出文件路径
    if output_path is None:
        # 自动生成输出文件名
        if 'best' in checkpoint_path.name:
            output_name = 'model_weights_best.pth'
        elif 'latest' in checkpoint_path.name:
            output_name = 'model_weights_latest.pth'
        elif 'epoch' in checkpoint_path.name:
            # 提取 epoch 数字
            epoch_part = checkpoint_path.stem.split('_')[-1]
            output_name = f'model_weights_epoch_{epoch_part}.pth'
        else:
            output_name = 'model_weights.pth'
        
        output_path = checkpoint_path.parent / output_name
    else:
        output_path = Path(output_path)
    
    print(f"正在从 {checkpoint_path} 提取模型权重...")
    
    # 加载 checkpoint
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        print(f"成功加载 checkpoint，文件大小: {checkpoint_path.stat().st_size / 1024 / 1024:.1f} MB")
    except Exception as e:
        raise RuntimeError(f"无法加载 checkpoint 文件: {e}")
    
    # 提取模型权重
    if 'model_state_dict' in checkpoint:
        model_weights = checkpoint['model_state_dict']
        print("从 checkpoint 中提取 model_state_dict")
    else:
        # 如果 checkpoint 本身就是模型权重
        model_weights = checkpoint
        print("checkpoint 本身就是模型权重")
    
    # 保存模型权重
    try:
        torch.save(model_weights, output_path)
        print(f"模型权重已保存到: {output_path}")
        print(f"输出文件大小: {output_path.stat().st_size / 1024 / 1024:.1f} MB")
    except Exception as e:
        raise RuntimeError(f"无法保存模型权重: {e}")
    
    # 计算大小减少比例
    original_size = checkpoint_path.stat().st_size
    new_size = output_path.stat().st_size
    reduction_percent = (1 - new_size / original_size) * 100
    
    print(f"\n文件大小对比:")
    print(f"  原始 checkpoint: {original_size / 1024 / 1024:.1f} MB")
    print(f"  纯模型权重:     {new_size / 1024 / 1024:.1f} MB")
    print(f"  大小减少:       {reduction_percent:.1f}%")
    
    return str(output_path)


def main():
    parser = argparse.ArgumentParser(
        description='从 checkpoint 文件中提取纯模型权重',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 从最佳模型 checkpoint 中提取权重
  python extract_model_weights.py --checkpoint outputs/train/checkpoint_best.pth
  
  # 指定输出文件名
  python extract_model_weights.py --checkpoint outputs/train/checkpoint_best.pth --output my_model.pth
  
  # 从特定 epoch 的 checkpoint 中提取权重
  python extract_model_weights.py --checkpoint outputs/train/checkpoint_epoch_50.pth
        """
    )
    
    parser.add_argument(
        '--checkpoint', '-c',
        type=str,
        required=True,
        help='输入的 checkpoint 文件路径'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='输出的模型权重文件路径（可选，不指定则自动生成）'
    )
    
    args = parser.parse_args()
    
    try:
        output_path = extract_model_weights(args.checkpoint, args.output)
        print(f"\n✅ 模型权重提取完成！")
        print(f"输出文件: {output_path}")
        print(f"\n💡 提示: 这个权重文件可以直接用于推理，文件更小，加载更快。")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())