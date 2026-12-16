"""
HDR Tone Mapping Dataset

Supports multiple HDR datasets:
1. HDR+ Burst Photography Dataset
2. HDRI Haven
3. Custom HDR-LDR paired datasets

Dataset structure expected:
    datasets/
    ├── hdr/          # HDR images (.hdr, .exr, .dng)
    │   ├── 0001.hdr
    │   └── ...
    └── ldr/          # LDR images (.png, .jpg)
        ├── 0001.png
        └── ...
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
from pathlib import Path
from typing import Optional, Tuple, Dict, List
import rawpy


class ToneMappingDataset(Dataset):
    """
    HDR-LDR paired dataset for tone mapping training
    
    Args:
        hdr_dir: Directory containing HDR images
        ldr_dir: Directory containing LDR images
        transform: Optional transform to apply
        load_size: Size to resize images to (H, W)
        hdr_ext: HDR file extension ('.hdr', '.exr', '.dng')
        ldr_ext: LDR file extension ('.png', '.jpg')
    """
    
    def __init__(
        self,
        hdr_dir: str,
        ldr_dir: str,
        transform: Optional[transforms.Compose] = None,
        load_size: Tuple[int, int] = (512, 512),
        hdr_ext: str = '.hdr',
        ldr_ext: str = '.png',
        augment: bool = True
    ):
        self.hdr_dir = Path(hdr_dir)
        self.ldr_dir = Path(ldr_dir)
        self.load_size = load_size
        self.augment = augment
        
        # Find all HDR-LDR pairs
        self.pairs = self._find_pairs(hdr_ext, ldr_ext)
        
        if len(self.pairs) == 0:
            raise RuntimeError(
                f"No valid HDR-LDR pairs found in {hdr_dir} and {ldr_dir}"
            )
        
        print(f"Found {len(self.pairs)} HDR-LDR pairs")
        
        # Default transform if none provided
        if transform is None:
            self.transform = self._default_transform()
        else:
            self.transform = transform
    
    def _find_pairs(self, hdr_ext: str, ldr_ext: str) -> List[Dict[str, Path]]:
        """Find matching HDR-LDR image pairs"""
        pairs = []
        
        # Get all HDR files
        hdr_files = sorted(self.hdr_dir.glob(f'*{hdr_ext}'))
        
        for hdr_file in hdr_files:
            # Look for matching LDR file
            ldr_file = self.ldr_dir / f"{hdr_file.stem}{ldr_ext}"
            
            if ldr_file.exists():
                pairs.append({
                    'hdr': hdr_file,
                    'ldr': ldr_file,
                    'name': hdr_file.stem
                })
        
        return pairs
    
    def _default_transform(self):
        """Default image transform"""
        return transforms.Compose([
            transforms.ToTensor(),
        ])
    
    def _load_hdr(self, path: Path) -> np.ndarray:
        """
        Load HDR image
        
        Supports:
        - .npy (NumPy array, float32)
        - .hdr (Radiance HDR)
        - .exr (OpenEXR)
        - .dng (RAW, requires rawpy)
        """
        ext = path.suffix.lower()
        
        if ext == '.npy':
            # Load NumPy array (preprocessed float32 HDR)
            img = np.load(str(path))
            if img.dtype != np.float32:
                img = img.astype(np.float32)
            
        elif ext == '.hdr':
            # Load Radiance HDR
            img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
            if img is None:
                raise ValueError(f"Failed to load HDR: {path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
        elif ext == '.exr':
            # Load OpenEXR
            img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
            if img is None:
                raise ValueError(f"Failed to load EXR: {path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
        elif ext == '.dng':
            # Load RAW DNG
            with rawpy.imread(str(path)) as raw:
                img = raw.postprocess(
                    gamma=(1, 1),          # Linear gamma
                    no_auto_bright=True,   # No auto brightness
                    output_bps=16          # 16-bit output
                )
            # Convert to float32 [0, 1]
            img = img.astype(np.float32) / 65535.0
            
        else:
            raise ValueError(f"Unsupported HDR format: {ext}")
        
        return img
    
    def _load_ldr(self, path: Path) -> np.ndarray:
        """Load LDR image"""
        # Use PIL first (better compatibility with various filenames)
        try:
            from PIL import Image
            img = np.array(Image.open(str(path)).convert('RGB'))
            img = img.astype(np.float32) / 255.0
            return img
        except Exception:
            pass
        
        # Fallback to OpenCV
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Failed to load LDR: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        return img
    
    def _resize(self, img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        """Resize image"""
        h, w = size
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        # Clamp to valid range after resize
        img = np.clip(img, 0, 1)
        return img
    
    def _augment(self, hdr: np.ndarray, ldr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random augmentation"""
        if not self.augment:
            return hdr, ldr
        
        # Random horizontal flip
        if random.random() > 0.5:
            hdr = np.fliplr(hdr).copy()
            ldr = np.fliplr(ldr).copy()
        
        # Random vertical flip
        if random.random() > 0.5:
            hdr = np.flipud(hdr).copy()
            ldr = np.flipud(ldr).copy()
        
        # Random rotation (90, 180, 270)
        if random.random() > 0.5:
            k = random.randint(1, 3)
            hdr = np.rot90(hdr, k).copy()
            ldr = np.rot90(ldr, k).copy()
        
        return hdr, ldr
    
    def _normalize_hdr(self, hdr: np.ndarray) -> np.ndarray:
        """
        Normalize HDR image
        
        Strategy: global fixed normalization to [0, 1]
        Using a fixed global max value for consistent dynamic range across all images.
        """
        # Remove negative values (artifacts from raw processing)
        hdr = np.maximum(hdr, 0)

        # 修复: 源 HDR npy 已是 [0,1], 直接 clip, 不做 /2.0 缩放
        # (旧 global_hdr_max=2.0 会让输入整体偏暗 2x, 与教师训练用的 p999 数据 scale 不一致,
        #  引入系统性 scale 偏移; 改为 identity 与修复后的教师训练数据对齐)
        hdr = np.clip(hdr, 0, 1)

        return hdr
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample
        
        Returns:
            dict: {
                'hdr': (3, H, W) HDR image tensor
                'ldr': (3, H, W) LDR image tensor
                'name': str, image name
            }
        """
        pair = self.pairs[idx]
        
        # Load images
        hdr = self._load_hdr(pair['hdr'])
        ldr = self._load_ldr(pair['ldr'])
        
        # Resize
        hdr = self._resize(hdr, self.load_size)
        ldr = self._resize(ldr, self.load_size)
        
        # Normalize HDR
        hdr = self._normalize_hdr(hdr)
        
        # Augment
        hdr, ldr = self._augment(hdr, ldr)
        
        # Convert to tensors (H, W, C) -> (C, H, W)
        hdr = torch.from_numpy(hdr).permute(2, 0, 1).float()
        ldr = torch.from_numpy(ldr).permute(2, 0, 1).float()
        
        return {
            'hdr': hdr,
            'ldr': ldr,
            'name': pair['name']
        }


class HDRPlusDataset(ToneMappingDataset):
    """
    HDR+ Burst Photography Dataset specific loader
    
    Handles the specific structure of HDR+ dataset:
        bursts/
        ├── 0001_20141005_130438_317/
        │   ├── payload_N000.dng
        │   ├── payload_N001.dng
        │   └── ...
        └── ...
    """
    
    def __init__(
        self,
        data_dir: str,
        transform: Optional[transforms.Compose] = None,
        load_size: Tuple[int, int] = (512, 512),
        augment: bool = True,
        use_processed: bool = True
    ):
        """
        Args:
            data_dir: Root directory of HDR+ dataset
            use_processed: If True, look for preprocessed HDR/LDR folders
        """
        self.data_dir = Path(data_dir)
        
        if use_processed:
            # Use preprocessed HDR/LDR folders
            hdr_dir = self.data_dir / 'hdr'
            ldr_dir = self.data_dir / 'ldr'
        else:
            # Use raw bursts folder
            hdr_dir = self.data_dir / 'bursts'
            ldr_dir = self.data_dir / 'bursts'
        
        super().__init__(
            hdr_dir=str(hdr_dir),
            ldr_dir=str(ldr_dir),
            transform=transform,
            load_size=load_size,
            hdr_ext='.npy' if use_processed else '.dng',
            ldr_ext='.png' if use_processed else '.jpg',
            augment=augment
        )


def create_dataloaders(
    train_hdr_dir: str,
    train_ldr_dir: str,
    val_hdr_dir: Optional[str] = None,
    val_ldr_dir: Optional[str] = None,
    batch_size: int = 4,
    num_workers: int = 4,
    load_size: Tuple[int, int] = (512, 512),
    augment_train: bool = True,
    hdr_ext: str = '.npy',
    ldr_ext: str = '.png'
) -> Dict[str, DataLoader]:
    """
    Create training and validation dataloaders
    
    Args:
        train_hdr_dir: Training HDR images directory
        train_ldr_dir: Training LDR images directory
        val_hdr_dir: Validation HDR images directory (optional)
        val_ldr_dir: Validation LDR images directory (optional)
        batch_size: Batch size
        num_workers: Number of data loading workers
        load_size: Size to resize images to
        augment_train: Whether to apply augmentation to training set
    
    Returns:
        dict: {'train': train_loader, 'val': val_loader}
    """
    # Training dataset
    train_dataset = ToneMappingDataset(
        hdr_dir=train_hdr_dir,
        ldr_dir=train_ldr_dir,
        load_size=load_size,
        hdr_ext=hdr_ext,
        ldr_ext=ldr_ext,
        augment=augment_train
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    dataloaders = {'train': train_loader}
    
    # Validation dataset
    if val_hdr_dir is not None and val_ldr_dir is not None:
        val_dataset = ToneMappingDataset(
            hdr_dir=val_hdr_dir,
            ldr_dir=val_ldr_dir,
            load_size=load_size,
            augment=False  # No augmentation for validation
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        dataloaders['val'] = val_loader
    
    return dataloaders


# Test
if __name__ == "__main__":
    # Test with synthetic data
    print("Testing ToneMappingDataset...")
    
    # Create dummy data for testing
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        hdr_dir = Path(tmpdir) / 'hdr'
        ldr_dir = Path(tmpdir) / 'ldr'
        hdr_dir.mkdir()
        ldr_dir.mkdir()
        
        # Create dummy images
        for i in range(5):
            hdr = np.random.rand(256, 256, 3).astype(np.float32)
            ldr = np.random.rand(256, 256, 3).astype(np.float32)
            
            cv2.imwrite(str(hdr_dir / f"{i:04d}.hdr"), hdr)
            cv2.imwrite(str(ldr_dir / f"{i:04d}.png"), (ldr * 255).astype(np.uint8))
        
        # Create dataset
        dataset = ToneMappingDataset(
            hdr_dir=str(hdr_dir),
            ldr_dir=str(ldr_dir),
            load_size=(128, 128)
        )
        
        print(f"Dataset size: {len(dataset)}")
        
        # Test loading
        sample = dataset[0]
        print(f"HDR shape: {sample['hdr'].shape}")
        print(f"LDR shape: {sample['ldr'].shape}")
        print(f"HDR range: [{sample['hdr'].min():.3f}, {sample['hdr'].max():.3f}]")
        print(f"LDR range: [{sample['ldr'].min():.3f}, {sample['ldr'].max():.3f}]")
        
        # Test dataloader
        dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
        batch = next(iter(dataloader))
        
        print(f"\nBatch HDR shape: {batch['hdr'].shape}")
        print(f"Batch LDR shape: {batch['ldr'].shape}")
        
    print("\nTest completed successfully!")
