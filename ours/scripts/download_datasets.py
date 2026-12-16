"""
Dataset Download Script for HDR Tone Mapping Training

This script downloads and prepares datasets for training.
Supports multiple HDR datasets.
"""

import os
import sys
import argparse
import urllib.request
import zipfile
import tarfile
from pathlib import Path
from tqdm import tqdm


class DatasetDownloader:
    """数据集下载器"""
    
    def __init__(self, output_dir="./datasets"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def download_hdr_plus_subset(self):
        """
        下载HDR+ Burst Photography Dataset子集
        
        使用gsutil从Google Cloud Storage下载
        """
        print("=" * 60)
        print("Downloading HDR+ Burst Photography Dataset (Subset)")
        print("=" * 60)
        
        dataset_dir = self.output_dir / "HDR+_subset"
        dataset_dir.mkdir(exist_ok=True)
        
        # 检查gsutil是否安装
        import subprocess
        try:
            result = subprocess.run(['gsutil', '--version'], 
                                  capture_output=True, text=True, check=True)
            print(f"gsutil found: {result.stdout.strip()}")
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("gsutil not found. Installing Google Cloud SDK...")
            print("Please install from: https://cloud.google.com/sdk/docs/install")
            print("Or use alternative download methods.")
            return False
        
        # 下载子集
        cmd = [
            'gsutil', '-m', 'cp', '-r',
            'gs://hdrplusdata/20171106_subset',
            str(dataset_dir)
        ]
        
        print(f"Running: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True)
            print("Download completed!")
            return True
        except subprocess.CalledProcessError as e:
            print(f"Download failed: {e}")
            return False
    
    def download_hdr_plus_full(self):
        """
        下载完整的HDR+数据集
        
        注意：完整数据集非常大 (~100GB)
        """
        print("=" * 60)
        print("Downloading HDR+ Burst Photography Dataset (Full)")
        print("WARNING: This is ~100GB!")
        print("=" * 60)
        
        dataset_dir = self.output_dir / "HDR+_full"
        dataset_dir.mkdir(exist_ok=True)
        
        import subprocess
        cmd = [
            'gsutil', '-m', 'cp', '-r',
            'gs://hdrplusdata/',
            str(dataset_dir)
        ]
        
        print(f"Running: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True)
            print("Download completed!")
            return True
        except subprocess.CalledProcessError as e:
            print(f"Download failed: {e}")
            return False
    
    def download_fivek_dataset(self):
        """
        下载MIT FiveK数据集
        
        需要注册并获取下载链接
        """
        print("=" * 60)
        print("MIT FiveK Dataset")
        print("=" * 60)
        print("""
        MIT FiveK数据集需要手动下载：
        
        1. 访问: https://data.csail.mit.edu/graphics/fivek/
        2. 注册并同意使用协议
        3. 下载DNG原始文件
        4. 解压到: ./datasets/FiveK/
        
        或者使用提供的下载脚本：
        wget https://data.csail.mit.edu/graphics/fivek/fivek_dataset.tar.gz
        """)
        
        dataset_dir = self.output_dir / "FiveK"
        dataset_dir.mkdir(exist_ok=True)
        
        return False
    
    def download_sample_dataset(self):
        """
        下载示例HDR数据集 (用于快速测试)
        
        使用Paul Debevec的经典HDR图像
        """
        print("=" * 60)
        print("Downloading Sample HDR Dataset (for testing)")
        print("=" * 60)
        
        dataset_dir = self.output_dir / "sample_hdr"
        hdr_dir = dataset_dir / "hdr"
        ldr_dir = dataset_dir / "ldr"
        hdr_dir.mkdir(parents=True, exist_ok=True)
        ldr_dir.mkdir(parents=True, exist_ok=True)
        
        # 示例HDR图像URL (Debevec Memorial Hall)
        sample_images = {
            "memorial.hdr": "https://www.pauldebevec.com/Research/HDR/memorial.hdr",
            "rove.hdr": "https://www.pauldebevec.com/Research/HDR/rove.hdr",
        }
        
        for filename, url in sample_images.items():
            output_path = hdr_dir / filename
            if output_path.exists():
                print(f"{filename} already exists, skipping...")
                continue
            
            print(f"Downloading {filename}...")
            try:
                urllib.request.urlretrieve(url, output_path)
                print(f"Downloaded: {output_path}")
            except Exception as e:
                print(f"Failed to download {filename}: {e}")
        
        print("Sample dataset download completed!")
        print(f"Location: {dataset_dir}")
        return True
    
    def create_synthetic_dataset(self, num_samples=100, size=512):
        """
        创建合成HDR-LDR数据集 (用于快速测试)
        
        生成随机HDR图像和对应的LDR图像
        """
        print("=" * 60)
        print(f"Creating Synthetic Dataset ({num_samples} samples)")
        print("=" * 60)
        
        import numpy as np
        import cv2
        
        dataset_dir = self.output_dir / "synthetic_hdr"
        hdr_dir = dataset_dir / "hdr"
        ldr_dir = dataset_dir / "ldr"
        hdr_dir.mkdir(parents=True, exist_ok=True)
        ldr_dir.mkdir(parents=True, exist_ok=True)
        
        for i in tqdm(range(num_samples), desc="Generating samples"):
            # 生成随机HDR图像
            hdr = np.random.rand(size, size, 3).astype(np.float32)
            
            # 添加一些结构 (模拟真实场景)
            x = np.linspace(0, 1, size)
            y = np.linspace(0, 1, size)
            X, Y = np.meshgrid(x, y)
            
            # 添加渐变和纹理
            pattern = np.sin(X * 10) * np.cos(Y * 10) * 0.1
            hdr += pattern[:, :, np.newaxis]
            
            # 确保HDR范围
            hdr = np.clip(hdr, 0, 10)
            
            # 生成对应的LDR (简单色调映射)
            ldr = np.log1p(hdr * 1000) / np.log1p(1000)
            ldr = np.clip(ldr, 0, 1)
            
            # 保存
            hdr_path = hdr_dir / f"{i:04d}.hdr"
            ldr_path = ldr_dir / f"{i:04d}.png"
            
            cv2.imwrite(str(hdr_path), hdr)
            cv2.imwrite(str(ldr_path), (ldr * 255).astype(np.uint8))
        
        print(f"Synthetic dataset created: {dataset_dir}")
        return True


def main():
    parser = argparse.ArgumentParser(description='Download HDR Datasets')
    parser.add_argument('--dataset', type=str, default='sample',
                       choices=['hdr_plus_subset', 'hdr_plus_full', 'fivek', 'sample', 'synthetic'],
                       help='Dataset to download')
    parser.add_argument('--output_dir', type=str, default='./datasets',
                       help='Output directory for datasets')
    parser.add_argument('--num_samples', type=int, default=100,
                       help='Number of samples for synthetic dataset')
    
    args = parser.parse_args()
    
    downloader = DatasetDownloader(args.output_dir)
    
    if args.dataset == 'hdr_plus_subset':
        success = downloader.download_hdr_plus_subset()
    elif args.dataset == 'hdr_plus_full':
        success = downloader.download_hdr_plus_full()
    elif args.dataset == 'fivek':
        success = downloader.download_fivek_dataset()
    elif args.dataset == 'sample':
        success = downloader.download_sample_dataset()
    elif args.dataset == 'synthetic':
        success = downloader.create_synthetic_dataset(args.num_samples)
    
    if success:
        print("\nDataset download/preparation completed!")
        print(f"Dataset location: {downloader.output_dir}")
    else:
        print("\nDataset download failed. Please check the error messages above.")


if __name__ == "__main__":
    main()
