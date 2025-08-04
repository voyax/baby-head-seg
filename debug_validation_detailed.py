#!/usr/bin/env python3
"""
详细调试验证过程中的IoU计算问题
"""

import torch
import numpy as np
from pathlib import Path
import yaml
from src.dataset import BabyHeadDataset
from src.model import BabyHeadSegmentationModel, SegmentationMetrics
from torch.utils.data import DataLoader
import json

def debug_validation_process():
    """
    详细调试验证过程
    """
    print("=== 详细调试验证过程 ===")
    
    # 加载配置
    with open('config/train_config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载数据分割
    with open('data/processed/data_split.json', 'r') as f:
        data_split = json.load(f)
    
    val_ids = data_split['val']
    print(f"验证集样本数量: {len(val_ids)}")
    print(f"验证集样本ID: {val_ids}")
    
    # 创建验证数据集
    val_dataset = BabyHeadDataset(
        source_dir=config['data']['source_dir'],
        mask_dir=config['data']['mask_dir'],
        image_ids=val_ids,
        image_size=tuple(config['model']['image_size']),
        mode='val'
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=0,  # 设为0以便调试
        pin_memory=False
    )
    
    print(f"验证数据加载器批次数: {len(val_loader)}")
    
    # 创建模型和指标计算器
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = BabyHeadSegmentationModel(
        architecture=config['model']['architecture'],
        encoder_name=config['model']['encoder_name'],
        encoder_weights=config['model']['encoder_weights'],
        in_channels=config['model']['in_channels'],
        classes=config['model']['classes'],
        activation=config['model']['activation']
    )
    model.to(device)
    model.eval()
    
    metrics = SegmentationMetrics()
    
    print("\n=== 逐批次分析验证过程 ===")
    
    total_dice = 0.0
    total_iou = 0.0
    total_samples = 0
    
    all_batch_dices = []
    all_batch_ious = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            image_ids = batch['image_id']
            
            print(f"\n批次 {batch_idx + 1}:")
            print(f"  图像ID: {image_ids}")
            print(f"  批次大小: {len(image_ids)}")
            print(f"  图像形状: {images.shape}")
            print(f"  掩膜形状: {masks.shape}")
            
            # 生成随机预测（模拟模型输出）
            predictions = torch.rand_like(masks)
            predictions = torch.sigmoid(predictions)  # 确保在0-1范围内
            
            print(f"  预测形状: {predictions.shape}")
            print(f"  预测值范围: [{predictions.min():.4f}, {predictions.max():.4f}]")
            print(f"  掩膜值范围: [{masks.min():.4f}, {masks.max():.4f}]")
            
            # 计算批次指标
            batch_dice = metrics.dice_coefficient(predictions, masks)
            batch_iou = metrics.iou_score(predictions, masks)
            
            print(f"  批次Dice: {batch_dice:.6f}")
            print(f"  批次IoU: {batch_iou:.6f}")
            
            all_batch_dices.append(batch_dice)
            all_batch_ious.append(batch_iou)
            
            # 累积指标（模拟训练循环中的做法）
            total_dice += batch_dice * len(image_ids)
            total_iou += batch_iou * len(image_ids)
            total_samples += len(image_ids)
            
            # 分析每个样本
            for i, img_id in enumerate(image_ids):
                sample_pred = predictions[i:i+1]
                sample_mask = masks[i:i+1]
                
                sample_dice = metrics.dice_coefficient(sample_pred, sample_mask)
                sample_iou = metrics.iou_score(sample_pred, sample_mask)
                
                # 分析掩膜统计
                mask_np = sample_mask.cpu().numpy().squeeze()
                pred_np = sample_pred.cpu().numpy().squeeze()
                
                mask_binary = (mask_np > 0.5).astype(np.float32)
                pred_binary = (pred_np > 0.5).astype(np.float32)
                
                foreground_ratio = mask_binary.mean()
                pred_ratio = pred_binary.mean()
                
                print(f"    样本 {img_id}: Dice={sample_dice:.4f}, IoU={sample_iou:.4f}, 真实前景比例={foreground_ratio:.4f}, 预测前景比例={pred_ratio:.4f}")
    
    # 计算平均指标
    avg_dice = total_dice / total_samples
    avg_iou = total_iou / total_samples
    
    print(f"\n=== 总体统计 ===")
    print(f"总样本数: {total_samples}")
    print(f"平均Dice: {avg_dice:.6f}")
    print(f"平均IoU: {avg_iou:.6f}")
    
    print(f"\n各批次Dice: {[f'{d:.6f}' for d in all_batch_dices]}")
    print(f"各批次IoU: {[f'{d:.6f}' for d in all_batch_ious]}")
    
    print(f"\nDice标准差: {np.std(all_batch_dices):.6f}")
    print(f"IoU标准差: {np.std(all_batch_ious):.6f}")
    
    # 检查是否所有批次的指标都相同
    unique_dices = list(set([round(d, 6) for d in all_batch_dices]))
    unique_ious = list(set([round(d, 6) for d in all_batch_ious]))
    
    print(f"\n唯一Dice值数量: {len(unique_dices)}")
    print(f"唯一IoU值数量: {len(unique_ious)}")
    
    if len(unique_dices) == 1:
        print("⚠️  所有批次的Dice值完全相同！")
    if len(unique_ious) == 1:
        print("⚠️  所有批次的IoU值完全相同！")

def test_metrics_calculation():
    """
    测试指标计算的正确性
    """
    print("\n=== 测试指标计算正确性 ===")
    
    metrics = SegmentationMetrics()
    
    # 创建测试数据
    batch_size = 2
    height, width = 4, 4
    
    # 测试1: 完全匹配
    pred1 = torch.ones(batch_size, 1, height, width) * 0.9
    target1 = torch.ones(batch_size, 1, height, width)
    
    dice1 = metrics.dice_coefficient(pred1, target1)
    iou1 = metrics.iou_score(pred1, target1)
    
    print(f"测试1 (完全匹配): Dice={dice1:.4f}, IoU={iou1:.4f}")
    
    # 测试2: 完全不匹配
    pred2 = torch.zeros(batch_size, 1, height, width)
    target2 = torch.ones(batch_size, 1, height, width)
    
    dice2 = metrics.dice_coefficient(pred2, target2)
    iou2 = metrics.iou_score(pred2, target2)
    
    print(f"测试2 (完全不匹配): Dice={dice2:.4f}, IoU={iou2:.4f}")
    
    # 测试3: 不同的预测，相同的目标
    target3 = torch.ones(batch_size, 1, height, width)
    pred3a = torch.ones(batch_size, 1, height, width) * 0.3
    pred3b = torch.ones(batch_size, 1, height, width) * 0.7
    
    dice3a = metrics.dice_coefficient(pred3a, target3)
    iou3a = metrics.iou_score(pred3a, target3)
    
    dice3b = metrics.dice_coefficient(pred3b, target3)
    iou3b = metrics.iou_score(pred3b, target3)
    
    print(f"测试3a (低预测): Dice={dice3a:.4f}, IoU={iou3a:.4f}")
    print(f"测试3b (高预测): Dice={dice3b:.4f}, IoU={iou3b:.4f}")
    
    if abs(dice3a - dice3b) < 1e-6:
        print("⚠️  不同预测产生相同Dice值！")
    if abs(iou3a - iou3b) < 1e-6:
        print("⚠️  不同预测产生相同IoU值！")

if __name__ == "__main__":
    test_metrics_calculation()
    debug_validation_process()