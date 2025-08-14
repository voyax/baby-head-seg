#!/usr/bin/env python3
"""
Model training script
"""

import os
import json
import argparse
from pathlib import Path
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

from dataset import create_data_loaders
from model import create_model, create_loss_function, SegmentationMetrics
from utils import load_config, save_checkpoint, load_checkpoint, setup_logging, get_device


class Trainer:
    """
    Trainer class
    """
    
    def __init__(self, config, resume_from=None):
        self.config = config
        # Read device settings from configuration file
        device_name = config.get('experiment', {}).get('device', 'auto')
        self.device = get_device(device_name)
        
        # Set output directory
        self.output_dir = Path(config['training']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up logging
        self.logger = setup_logging(self.output_dir / 'train.log')
        self.writer = SummaryWriter(log_dir=self.output_dir / 'tensorboard')
        
        # Create model
        self.model = create_model(config).to(self.device)
        self.logger.info(f"Model created and moved to device: {self.device}")
        
        # Print model information
        model_info = self.model.get_model_info()
        self.logger.info(f"Model information: {model_info}")
        
        # Create loss function and optimizer
        self.criterion = create_loss_function(config)
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # Create data loaders
        self.data_loaders, self.datasets = create_data_loaders(config)
        self.logger.info(f"Data loaders created")
        for split, loader in self.data_loaders.items():
            self.logger.info(f"  {split}: {len(loader)} batches, {len(loader.dataset)} samples")
        
        # Evaluation metrics
        self.metrics = SegmentationMetrics()
        
        # Training state
        self.start_epoch = 0
        self.best_dice = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_dices = []
        
        # Resume training
        if resume_from:
            self.load_checkpoint(resume_from)
    
    def _create_optimizer(self):
        """
        Create optimizer
        """
        opt_config = self.config['training']['optimizer']
        
        if opt_config['type'] == 'Adam':
            return optim.Adam(
                self.model.parameters(),
                lr=opt_config['lr'],
                weight_decay=opt_config.get('weight_decay', 0)
            )
        elif opt_config['type'] == 'AdamW':
            return optim.AdamW(
                self.model.parameters(),
                lr=opt_config['lr'],
                weight_decay=opt_config.get('weight_decay', 0.01)
            )
        elif opt_config['type'] == 'SGD':
            return optim.SGD(
                self.model.parameters(),
                lr=opt_config['lr'],
                momentum=opt_config.get('momentum', 0.9),
                weight_decay=opt_config.get('weight_decay', 0)
            )
        else:
            raise ValueError(f"Unsupported optimizer type: {opt_config['type']}")
    
    def _create_scheduler(self):
        """
        Create learning rate scheduler
        """
        sched_config = self.config['training'].get('scheduler', {})
        
        if not sched_config or sched_config.get('type') == 'none':
            return None
        
        if sched_config['type'] == 'StepLR':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=sched_config.get('step_size', 10),
                gamma=sched_config.get('gamma', 0.1)
            )
        elif sched_config['type'] == 'ReduceLROnPlateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=sched_config.get('factor', 0.5),
                patience=sched_config.get('patience', 5)
            )
        elif sched_config['type'] == 'CosineAnnealingLR':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['training']['epochs']
            )
        else:
            raise ValueError(f"Unsupported scheduler type: {sched_config['type']}")
    
    def train_epoch(self, epoch):
        """
        Train one epoch
        """
        self.model.train()
        
        running_loss = 0.0
        running_dice = 0.0
        num_batches = len(self.data_loaders['train'])
        
        pbar = tqdm(self.data_loaders['train'], desc=f'Epoch {epoch+1}')
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Forward propagation
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Calculate loss
            loss = self.criterion(outputs, masks)
            
            # Backward propagation
            loss.backward()
            self.optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                dice = self.metrics.dice_coefficient(outputs, masks)
            
            # Update statistics
            running_loss += loss.item()
            running_dice += dice
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Dice': f'{dice:.4f}',
                'LR': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
            })
            
            # Log to tensorboard
            global_step = epoch * num_batches + batch_idx
            self.writer.add_scalar('Train/BatchLoss', loss.item(), global_step)
            self.writer.add_scalar('Train/BatchDice', dice, global_step)
        
        # Calculate average metrics
        avg_loss = running_loss / num_batches
        avg_dice = running_dice / num_batches
        
        self.train_losses.append(avg_loss)
        
        # Log to tensorboard
        self.writer.add_scalar('Train/EpochLoss', avg_loss, epoch)
        self.writer.add_scalar('Train/EpochDice', avg_dice, epoch)
        self.writer.add_scalar('Train/LearningRate', self.optimizer.param_groups[0]['lr'], epoch)
        
        self.logger.info(f'Epoch {epoch+1} - Train Loss: {avg_loss:.4f}, Train Dice: {avg_dice:.4f}')
        
        return avg_loss, avg_dice
    
    def validate_epoch(self, epoch):
        """
        Validate one epoch
        """
        if 'val' not in self.data_loaders:
            return None, None
        
        self.model.eval()
        
        running_loss = 0.0
        running_dice = 0.0
        running_iou = 0.0
        running_accuracy = 0.0
        num_batches = len(self.data_loaders['val'])
        
        with torch.no_grad():
            pbar = tqdm(self.data_loaders['val'], desc='Validation')
            
            for batch in pbar:
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                # Forward propagation
                outputs = self.model(images)
                
                # Calculate loss
                loss = self.criterion(outputs, masks)
                
                # Calculate metrics
                dice = self.metrics.dice_coefficient(outputs, masks)
                iou = self.metrics.iou_score(outputs, masks)
                accuracy = self.metrics.pixel_accuracy(outputs, masks)
                
                # Update statistics
                running_loss += loss.item()
                running_dice += dice
                running_iou += iou
                running_accuracy += accuracy
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Dice': f'{dice:.4f}',
                    'IoU': f'{iou:.4f}'
                })
        
        # Calculate average metrics
        avg_loss = running_loss / num_batches
        avg_dice = running_dice / num_batches
        avg_iou = running_iou / num_batches
        avg_accuracy = running_accuracy / num_batches
        
        self.val_losses.append(avg_loss)
        self.val_dices.append(avg_dice)
        
        # Log to tensorboard
        self.writer.add_scalar('Val/EpochLoss', avg_loss, epoch)
        self.writer.add_scalar('Val/EpochDice', avg_dice, epoch)
        self.writer.add_scalar('Val/EpochIoU', avg_iou, epoch)
        self.writer.add_scalar('Val/EpochAccuracy', avg_accuracy, epoch)
        
        self.logger.info(f'Epoch {epoch+1} - Val Loss: {avg_loss:.4f}, Val Dice: {avg_dice:.4f}, Val IoU: {avg_iou:.4f}')
        
        return avg_loss, avg_dice
    
    def save_checkpoint(self, epoch, is_best=False):
        """
        Save checkpoint
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_dice': self.best_dice,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_dices': self.val_dices,
            'config': self.config
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save latest checkpoint
        latest_path = self.output_dir / 'checkpoint_latest.pth'
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.output_dir / 'checkpoint_best.pth'
            torch.save(checkpoint, best_path)
            self.logger.info(f'Saved best model to: {best_path}')
            
            # Also save pure model weights file
            model_weights_path = self.output_dir / 'model_weights_best.pth'
            torch.save(self.model.state_dict(), model_weights_path)
            self.logger.info(f'Saved best model weights to: {model_weights_path}')
        
        # Save checkpoint periodically
        if (epoch + 1) % self.config['training'].get('save_freq', 10) == 0:
            epoch_path = self.output_dir / f'checkpoint_epoch_{epoch+1}.pth'
            torch.save(checkpoint, epoch_path)
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load checkpoint
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_dice = checkpoint.get('best_dice', 0.0)
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.val_dices = checkpoint.get('val_dices', [])
        
        self.logger.info(f'Resuming training from checkpoint: {checkpoint_path}')
        self.logger.info(f'Starting epoch: {self.start_epoch}, Best Dice: {self.best_dice:.4f}')
    
    def train(self):
        """
        Start training
        """
        self.logger.info('Starting training...')
        self.logger.info(f'Device: {self.device}')
        self.logger.info(f'Total epochs: {self.config["training"]["epochs"]}')
        
        start_time = time.time()
        
        for epoch in range(self.start_epoch, self.config['training']['epochs']):
            epoch_start_time = time.time()
            
            # Training
            train_loss, train_dice = self.train_epoch(epoch)
            
            # Validation
            val_loss, val_dice = self.validate_epoch(epoch)
            
            # Update learning rate
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    if val_dice is not None:
                        self.scheduler.step(val_dice)
                else:
                    self.scheduler.step()
            
            # Check if this is the best model
            is_best = False
            if val_dice is not None and val_dice > self.best_dice:
                self.best_dice = val_dice
                is_best = True
            
            # Save checkpoint
            self.save_checkpoint(epoch, is_best)
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start_time
            self.logger.info(f'Epoch {epoch+1} completed, time: {epoch_time:.2f}s')
            
            # Early stopping check
            if self._should_early_stop(epoch):
                self.logger.info('Early stopping triggered, stopping training')
                break
        
        # Training completed
        total_time = time.time() - start_time
        self.logger.info(f'Training completed! Total time: {total_time:.2f}s')
        self.logger.info(f'Best Dice score: {self.best_dice:.4f}')
        
        # Save final model weights (if not already saved)
        final_weights_path = self.output_dir / 'model_weights_final.pth'
        torch.save(self.model.state_dict(), final_weights_path)
        self.logger.info(f'Saved final model weights to: {final_weights_path}')
        
        # Close tensorboard writer
        self.writer.close()
        
        # Save training history
        self._save_training_history()
    
    def _should_early_stop(self, epoch):
        """
        Check if early stopping should be triggered
        Standard early stopping: stop if no significant improvement for 'patience' consecutive epochs
        
        Args:
            epoch: Current epoch number
            
        Returns:
            bool: True if training should stop, False otherwise
        """
        early_stop_config = self.config['training'].get('early_stopping', {})
        
        if not early_stop_config.get('enabled', False):
            return False
        
        patience = early_stop_config.get('patience', 10)
        min_delta = early_stop_config.get('min_delta', 0.001)
        
        # Need at least patience+1 epochs to check for early stopping
        if len(self.val_dices) <= patience:
            return False
        
        # Get the best score from the last patience epochs
        recent_scores = self.val_dices[-patience:]
        best_recent = max(recent_scores)
        
        # Get the best score from epochs before the patience window
        historical_scores = self.val_dices[:-patience]
        if len(historical_scores) == 0:
            return False
        best_historical = max(historical_scores)
        
        # Calculate improvement: positive means recent performance is better
        improvement = best_recent - best_historical
        
        # Also track the overall best score and when it occurred
        overall_best = max(self.val_dices)
        overall_best_epoch = self.val_dices.index(overall_best)
        epochs_since_overall_best = len(self.val_dices) - 1 - overall_best_epoch
        
        # Current score
        current_score = self.val_dices[-1]
        
        self.logger.info(
            f'Early stopping check - '
            f'Overall best: {overall_best:.6f} (epoch {overall_best_epoch+1}), '
            f'Current: {current_score:.6f}, '
            f'Best recent ({patience} epochs): {best_recent:.6f}, '
            f'Best historical: {best_historical:.6f}, '
            f'Improvement: {improvement:.6f}, '
            f'Min delta: {min_delta:.6f}, '
            f'Epochs since overall best: {epochs_since_overall_best}, '
            f'Patience: {patience}'
        )
        
        # Trigger early stopping if:
        # 1. No significant improvement in the last patience epochs compared to historical best
        # 2. AND we've waited at least patience epochs since the overall best
        should_stop = (improvement < min_delta) and (epochs_since_overall_best >= patience)
        
        if should_stop:
            self.logger.info(
                f'Early stopping triggered: '
                f'improvement ({improvement:.6f}) < min_delta ({min_delta:.6f}) '
                f'and {epochs_since_overall_best} epochs since overall best >= patience ({patience})'
            )
        
        return should_stop
    
    def _save_training_history(self):
        """
        Save training history
        """
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_dices': self.val_dices,
            'best_dice': self.best_dice,
            'config': self.config
        }
        
        history_path = self.output_dir / 'training_history.json'
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f'Training history saved to: {history_path}')


def main():
    parser = argparse.ArgumentParser(description='Train baby head shape segmentation model')
    parser.add_argument('--config', type=str, required=True, help='Configuration file path')
    parser.add_argument('--resume', type=str, help='Checkpoint path to resume training')
    parser.add_argument('--gpu', type=int, help='Specify GPU device ID')
    
    args = parser.parse_args()
    
    # Set GPU
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    # Load configuration
    config = load_config(args.config)
    
    # Create trainer and start training
    trainer = Trainer(config, resume_from=args.resume)
    trainer.train()


if __name__ == '__main__':
    main()