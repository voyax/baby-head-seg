#!/usr/bin/env python3
"""
Dataset loader
"""

import os
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class BabyHeadDataset(Dataset):
    """
    Baby head segmentation dataset
    """
    
    def __init__(self, 
                 source_dir,
                 mask_dir,
                 image_ids,
                 image_size=(512, 512),
                 transforms=None,
                 mode='train'):
        """
        Args:
            source_dir: Source image directory
            mask_dir: Mask directory
            image_ids: List of image IDs
            image_size: Target image size (height, width)
            transforms: Data augmentation transforms
            mode: Mode ('train', 'val', 'test')
        """
        self.source_dir = Path(source_dir)
        self.mask_dir = Path(mask_dir)
        self.image_ids = image_ids
        self.image_size = image_size
        self.mode = mode
        
        # Set transforms
        if transforms is not None:
            self.transforms = transforms
        else:
            self.transforms = self.get_default_transforms()
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        
        # Load image
        image = self.load_image(image_id)
        mask = self.load_mask(image_id)
        
        # Apply transforms
        if self.transforms:
            transformed = self.transforms(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
            
            # If transforms are used, data is already in tensor format
            # Ensure mask is binary
            mask = (mask > 0.5).float()
            
            # Ensure mask has correct dimensions (add channel dimension)
            if len(mask.shape) == 2:
                mask = mask.unsqueeze(0)  # Add channel dimension [H, W] -> [1, H, W]
        else:
            # If transforms are not used, process manually
            # Ensure mask is in correct format
            if len(mask.shape) == 3:
                mask = mask[:, :, 0]  # Take first channel
            
            # Convert to tensor
            if not isinstance(image, torch.Tensor):
                image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            
            if not isinstance(mask, torch.Tensor):
                mask = torch.from_numpy(mask) / 255.0
                mask = mask.float()
            
            # Ensure mask is binary
            mask = torch.tensor(mask > 0.5, dtype=torch.float32)
            
            # Ensure mask has correct dimensions (add channel dimension)
            if len(mask.shape) == 2:
                mask = mask.unsqueeze(0)  # Add channel dimension [H, W] -> [1, H, W]
        
        return {
            'image': image,
            'mask': mask,
            'image_id': image_id
        }
    
    def load_image(self, image_id):
        """
        Load image
        """
        # Find image file
        image_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            candidate = self.source_dir / f"{image_id}{ext}"
            if candidate.exists():
                image_path = candidate
                break
        
        if image_path is None:
            raise FileNotFoundError(f"Image file not found: {image_id}")
        
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        # Convert color space
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        return image
    
    def load_mask(self, image_id):
        """
        Load mask
        """
        mask_path = self.mask_dir / f"{image_id}_mask.png"
        
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask file not found: {mask_path}")
        
        # Read mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Cannot read mask: {mask_path}")
        
        return mask
    
    def get_default_transforms(self):
        """
        Get default data transforms
        """
        if self.mode == 'train':
            return A.Compose([
                A.Resize(height=self.image_size[0], width=self.image_size[1]),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    translate_percent=0.1,
                    scale=(0.9, 1.1),
                    rotate=(-15, 15),
                    p=0.5
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=10,
                    sat_shift_limit=20,
                    val_shift_limit=10,
                    p=0.3
                ),
                A.GaussianBlur(blur_limit=3, p=0.2),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Resize(height=self.image_size[0], width=self.image_size[1]),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])


def create_transforms_from_config(config, mode='train'):
    """
    Create data augmentation transforms from config file
    """
    from typing import Any, List
    
    image_size = tuple(config['model']['image_size'])
    
    # Check data augmentation config location
    augmentation_config = config.get('training', {}).get('augmentation') or config.get('augmentation')
    
    if mode == 'train' and augmentation_config and augmentation_config['train']['enabled']:
        transforms_list: List[Any] = [A.Resize(height=image_size[0], width=image_size[1])]
        
        # Read transforms from config
        for transform_config in augmentation_config['train']['transforms']:
            transform_name = transform_config['name']
            transform_params = transform_config.get('params', {})
            
            # Create corresponding transform based on name
            if transform_name == 'HorizontalFlip':
                transforms_list.append(A.HorizontalFlip(**transform_params))
            elif transform_name == 'VerticalFlip':
                transforms_list.append(A.VerticalFlip(**transform_params))
            elif transform_name == 'Rotate':
                transforms_list.append(A.Rotate(**transform_params))
            elif transform_name == 'Affine':
                transforms_list.append(A.Affine(**transform_params))
            elif transform_name == 'ShiftScaleRotate':
                transforms_list.append(A.Affine(**transform_params))
            elif transform_name == 'ElasticTransform':
                transforms_list.append(A.ElasticTransform(**transform_params))
            elif transform_name == 'RandomBrightnessContrast':
                transforms_list.append(A.RandomBrightnessContrast(**transform_params))
            elif transform_name == 'HueSaturationValue':
                transforms_list.append(A.HueSaturationValue(**transform_params))
            elif transform_name == 'RandomGamma':
                transforms_list.append(A.RandomGamma(**transform_params))
            elif transform_name == 'CLAHE':
                transforms_list.append(A.CLAHE(**transform_params))
            elif transform_name == 'GaussNoise':
                transforms_list.append(A.GaussNoise(**transform_params))
            elif transform_name == 'GaussianBlur':
                transforms_list.append(A.GaussianBlur(**transform_params))
            elif transform_name == 'MotionBlur':
                transforms_list.append(A.MotionBlur(**transform_params))
            elif transform_name == 'RandomShadow':
                transforms_list.append(A.RandomShadow(**transform_params))
            elif transform_name == 'RandomFog':
                transforms_list.append(A.RandomFog(**transform_params))
            elif transform_name == 'GridDistortion':
                transforms_list.append(A.GridDistortion(**transform_params))
            elif transform_name == 'OpticalDistortion':
                transforms_list.append(A.OpticalDistortion(**transform_params))
        
        # Add normalization and convert to tensor
        transforms_list.extend([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
        
        return A.Compose(transforms_list)
    else:
        # Validation mode or augmentation not enabled
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1]),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])


def create_data_loaders(config):
    """
    Create data loaders
    """
    # Load dataset split
    split_path = Path(config['data']['processed_dir']) / 'data_split.json'
    with open(split_path, 'r', encoding='utf-8') as f:
        split_data = json.load(f)
    
    # Create datasets
    datasets = {}
    data_loaders = {}
    
    for split in ['train', 'val']:
        if split_data[f'{split}_size'] > 0:
            # Create transforms based on config
            transforms = create_transforms_from_config(config, mode=split)
            
            datasets[split] = BabyHeadDataset(
                source_dir=config['data']['source_dir'],
                mask_dir=config['data']['mask_dir'],
                image_ids=split_data[split],
                image_size=tuple(config['model']['image_size']),
                transforms=transforms,
                mode=split
            )
            
            # Get data loading config
            data_loading_config = config.get('data_loading', {})
            
            data_loaders[split] = torch.utils.data.DataLoader(
                datasets[split],
                batch_size=config['training']['batch_size'],
                shuffle=(split == 'train'),
                num_workers=config['training']['num_workers'],
                pin_memory=data_loading_config.get('pin_memory', True),
                drop_last=(split == 'train'),
                persistent_workers=data_loading_config.get('persistent_workers', True) if config['training']['num_workers'] > 0 else False,
                prefetch_factor=data_loading_config.get('prefetch_factor', 2) if config['training']['num_workers'] > 0 else None
            )
    
    return data_loaders, datasets


def test_dataset():
    """
    Test dataset loading
    """
    # Example config
    source_dir = "data/source"
    mask_dir = "data/masks"
    image_ids = ["1", "2", "3"]
    
    dataset = BabyHeadDataset(
        source_dir=source_dir,
        mask_dir=mask_dir,
        image_ids=image_ids,
        image_size=(512, 512),
        mode='train'
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Test loading one sample
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"Image shape: {sample['image'].shape}")
        print(f"Mask shape: {sample['mask'].shape}")
        print(f"Image ID: {sample['image_id']}")
        print(f"Image data type: {sample['image'].dtype}")
        print(f"Mask data type: {sample['mask'].dtype}")
        print(f"Mask value range: {sample['mask'].min():.3f} - {sample['mask'].max():.3f}")


if __name__ == '__main__':
    test_dataset()