#!/usr/bin/env python3
"""
调试IoU不变问题
"""

import torch
import numpy as np
from pathlib import Path
import json
from src.model import SegmentationMetrics, create_model
from src.dataset import create_data_loaders
from src.utils import load_config

def debug_iou_issue():
    """
    调试IoU不变的问题
    """
    print("=== 调试IoU不变问题 ===")
    
    # 加载配置
    config = load_config('config/train_config.yaml')
    
    # 创建数据加载器
    data_loaders, datasets = create_data_loaders(config)
    val_loader = data_loaders['val']
    
    print(f"验证集信息:")
    print(f"  批次数: {len(val_loader)}")
    print(f"  样本数: {len(val_loader.dataset)}")
    print(f"  批次大小: {val_loader.batch_size}")
    
    # 创建评估指标
    metrics = SegmentationMetrics()
    
    # 创建一个简单的模型用于测试
    device = torch.device('cpu')
    model = create_model(config).to(device)
    model.eval()
    
    print("\n=== 分析验证集样本 ===")
    
    batch_ious = []
    sample_details = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            image_ids = batch['image_id']
            
            print(f"\n批次 {batch_idx + 1}:")
            print(f"  图像ID: {image_ids}")
            print(f"  批次大小: {images.shape[0]}")
            
            # 使用随机预测来测试IoU计算
            # 这里我们创建一些不同的预测来看IoU是否会变化
            random_outputs = torch.randn_like(masks)
            
            batch_iou_scores = []
            
            for sample_idx in range(images.shape[0]):
                sample_mask = masks[sample_idx:sample_idx+1]
                sample_output = random_outputs[sample_idx:sample_idx+1]
                
                # 计算IoU
                iou = metrics.iou_score(sample_output, sample_mask)
                batch_iou_scores.append(iou)
                
                # 分析mask的统计信息
                mask_np = sample_mask.cpu().numpy().squeeze()
                total_pixels = mask_np.size
                foreground_pixels = np.sum(mask_np > 0.5)
                foreground_ratio = foreground_pixels / total_pixels
                
                sample_info = {
                    'image_id': image_ids[sample_idx],
                    'iou': iou,
                    'foreground_ratio': foreground_ratio,
                    'total_pixels': total_pixels,
                    'foreground_pixels': int(foreground_pixels)
                }
                sample_details.append(sample_info)
                
                print(f"    样本 {image_ids[sample_idx]}: IoU={iou:.4f}, 前景比例={foreground_ratio:.4f}")
            
            batch_avg_iou = np.mean(batch_iou_scores)
            batch_ious.append(batch_avg_iou)
            print(f"  批次平均IoU: {batch_avg_iou:.4f}")
    
    print(f"\n=== 总体统计 ===")
    print(f"各批次IoU: {[f'{iou:.4f}' for iou in batch_ious]}")
    print(f"IoU标准差: {np.std(batch_ious):.6f}")
    
    # 分析前景比例的分布
    foreground_ratios = [s['foreground_ratio'] for s in sample_details]
    print(f"\n前景比例统计:")
    print(f"  均值: {np.mean(foreground_ratios):.4f}")
    print(f"  标准差: {np.std(foreground_ratios):.4f}")
    print(f"  范围: {np.min(foreground_ratios):.4f} - {np.max(foreground_ratios):.4f}")
    
    # 测试相同输入的IoU计算
    print(f"\n=== 测试IoU计算一致性 ===")
    test_mask = torch.ones(1, 1, 256, 256) * 0.3  # 30%前景
    test_output1 = torch.ones(1, 1, 256, 256) * 0.1  # 低预测
    test_output2 = torch.ones(1, 1, 256, 256) * 0.9  # 高预测
    
    iou1 = metrics.iou_score(test_output1, test_mask)
    iou2 = metrics.iou_score(test_output2, test_mask)
    
    print(f"相同mask，不同预测的IoU:")
    print(f"  低预测IoU: {iou1:.4f}")
    print(f"  高预测IoU: {iou2:.4f}")
    
    return sample_details

if __name__ == '__main__':
    debug_iou_issue()