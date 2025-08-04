#!/usr/bin/env python3
"""
分析训练日志中的IoU变化
"""

import re
import matplotlib.pyplot as plt
from pathlib import Path

def parse_training_logs():
    """
    解析训练日志，提取IoU变化
    """
    print("=== 分析训练日志中的IoU变化 ===")
    
    # 查找日志文件
    log_files = list(Path('outputs/train').glob('*.log'))
    if not log_files:
        print("未找到训练日志文件")
        return
    
    # 读取最新的日志文件
    latest_log = max(log_files, key=lambda x: x.stat().st_mtime)
    print(f"分析日志文件: {latest_log}")
    
    epochs = []
    train_losses = []
    train_dices = []
    val_losses = []
    val_dices = []
    val_ious = []
    
    with open(latest_log, 'r', encoding='utf-8') as f:
        for line in f:
            # 匹配训练日志
            train_match = re.search(r'Epoch (\d+) - Train Loss: ([\d.]+), Train Dice: ([\d.]+)', line)
            if train_match:
                epoch = int(train_match.group(1))
                train_loss = float(train_match.group(2))
                train_dice = float(train_match.group(3))
                
                epochs.append(epoch)
                train_losses.append(train_loss)
                train_dices.append(train_dice)
            
            # 匹配验证日志
            val_match = re.search(r'Epoch (\d+) - Val Loss: ([\d.]+), Val Dice: ([\d.]+), Val IoU: ([\d.]+)', line)
            if val_match:
                val_loss = float(val_match.group(2))
                val_dice = float(val_match.group(3))
                val_iou = float(val_match.group(4))
                
                val_losses.append(val_loss)
                val_dices.append(val_dice)
                val_ious.append(val_iou)
    
    if not epochs:
        print("未找到训练记录")
        return
    
    print(f"\n找到 {len(epochs)} 个epoch的记录")
    
    # 分析IoU变化
    if val_ious:
        print(f"\n=== IoU变化分析 ===")
        print(f"IoU值: {val_ious}")
        print(f"IoU范围: {min(val_ious):.6f} - {max(val_ious):.6f}")
        print(f"IoU变化幅度: {max(val_ious) - min(val_ious):.6f}")
        
        # 检查是否真的完全不变
        unique_ious = list(set(val_ious))
        print(f"唯一IoU值数量: {len(unique_ious)}")
        print(f"唯一IoU值: {sorted(unique_ious)}")
        
        if len(unique_ious) == 1:
            print("⚠️  IoU值完全不变！这确实是个问题。")
        else:
            print(f"✅ IoU值有变化，但变化很小。")
    
    # 绘制训练曲线
    if epochs and val_ious:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 训练损失
        axes[0, 0].plot(epochs, train_losses, 'b-', label='Train Loss')
        if val_losses:
            axes[0, 0].plot(epochs[:len(val_losses)], val_losses, 'r-', label='Val Loss')
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Dice系数
        axes[0, 1].plot(epochs, train_dices, 'b-', label='Train Dice')
        if val_dices:
            axes[0, 1].plot(epochs[:len(val_dices)], val_dices, 'r-', label='Val Dice')
        axes[0, 1].set_title('Dice Coefficient')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Dice')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # IoU (放大显示)
        axes[1, 0].plot(epochs[:len(val_ious)], val_ious, 'g-', marker='o', label='Val IoU')
        axes[1, 0].set_title('IoU (Validation)')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('IoU')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # IoU变化的放大视图
        if len(val_ious) > 1:
            iou_changes = [val_ious[i] - val_ious[i-1] for i in range(1, len(val_ious))]
            axes[1, 1].plot(epochs[1:len(val_ious)], iou_changes, 'purple', marker='s', label='IoU Change')
            axes[1, 1].set_title('IoU Change Between Epochs')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('IoU Change')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        # 保存图像
        output_dir = Path('outputs/analysis')
        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n训练曲线已保存到: {output_dir}/training_curves.png")
    
    return {
        'epochs': epochs,
        'val_ious': val_ious,
        'unique_ious': len(set(val_ious)) if val_ious else 0
    }

def analyze_validation_set_size():
    """
    分析验证集大小是否合适
    """
    print("\n=== 验证集大小分析 ===")
    
    # 读取数据分割信息
    try:
        import json
        with open('data/processed/data_split.json', 'r') as f:
            data_split = json.load(f)
        
        train_size = len(data_split['train'])
        val_size = len(data_split['val'])
        total_size = train_size + val_size
        
        print(f"训练集大小: {train_size}")
        print(f"验证集大小: {val_size}")
        print(f"总数据量: {total_size}")
        print(f"验证集比例: {val_size/total_size*100:.1f}%")
        
        # 评估验证集大小是否合适
        if val_size < 10:
            print("⚠️  验证集太小！建议至少10个样本。")
            print("   小验证集会导致指标不稳定，难以评估模型真实性能。")
        elif val_size < 20:
            print("⚠️  验证集偏小，建议增加到20个以上样本。")
        else:
            print("✅ 验证集大小合适。")
        
        # 建议
        if total_size >= 20:
            recommended_val_size = max(5, int(total_size * 0.2))
            print(f"\n建议验证集大小: {recommended_val_size} (20%比例)")
            
            if recommended_val_size != val_size:
                print("💡 建议重新划分数据集以获得更稳定的验证结果。")
    
    except FileNotFoundError:
        print("未找到数据分割文件")

if __name__ == '__main__':
    result = parse_training_logs()
    analyze_validation_set_size()
    
    if result and result['unique_ious'] <= 1:
        print("\n🔍 问题诊断:")
        print("1. 验证集太小（只有5个样本）")
        print("2. 验证集样本可能过于相似")
        print("3. 模型在小验证集上快速过拟合")
        print("\n💡 解决方案:")
        print("1. 增加验证集大小到至少10-15个样本")
        print("2. 确保验证集样本多样性")
        print("3. 考虑使用交叉验证")
        print("4. 监控训练集指标的变化")