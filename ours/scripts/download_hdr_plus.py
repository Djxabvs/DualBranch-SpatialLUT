"""
HDR+ Burst Photography Dataset 自动下载脚本

由于官网可能无法访问，此脚本提供多种下载方式：
1. 使用gsutil从Google Cloud Storage下载
2. 使用wget/curl直接下载（如果有镜像）
3. 使用学术镜像或代理
"""

import os
import sys
import subprocess
import urllib.request
import zipfile
import tarfile
from pathlib import Path
from tqdm import tqdm
import argparse


class HDRPlusDownloader:
    """HDR+数据集下载器"""
    
    def __init__(self, output_dir="./datasets/HDR+"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Google Cloud Storage URL
        self.gcs_url = "gs://hdrplusdata/20171106_subset"
        
        # 备用下载源（如果有）
        self.mirror_urls = [
            # 可以添加学术镜像
            # "https://mirror.example.com/hdrplus/",
        ]
    
    def check_gsutil(self):
        """检查gsutil是否安装"""
        try:
            result = subprocess.run(
                ['gsutil', '--version'], 
                capture_output=True, 
                text=True, 
                check=True
            )
            print(f"[OK] gsutil已安装: {result.stdout.strip()}")
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("[ERROR] gsutil未安装")
            return False
    
    def install_gsutil(self):
        """安装gsutil"""
        print("\n正在安装gsutil...")
        try:
            subprocess.run([sys.executable, '-m', 'pip', 'install', 'gsutil'], 
                          check=True)
            print("[OK] gsutil安装成功")
            return True
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] gsutil安装失败: {e}")
            print("\n请手动安装Google Cloud SDK:")
            print("1. 访问: https://cloud.google.com/sdk/docs/install")
            print("2. 下载并安装")
            print("3. 重新运行此脚本")
            return False
    
    def download_with_gsutil(self):
        """使用gsutil下载"""
        print("\n" + "="*60)
        print("使用gsutil下载HDR+子集")
        print("="*60)
        
        if not self.check_gsutil():
            if not self.install_gsutil():
                return False
        
        # 下载命令
        cmd = [
            'gsutil', '-m', 'cp', '-r',
            self.gcs_url,
            str(self.output_dir)
        ]
        
        print(f"\n执行命令: {' '.join(cmd)}")
        print("下载大小: ~10GB")
        print("预计时间: 1-3小时（取决于网速）")
        print("\n开始下载...")
        
        try:
            # 使用Popen以便实时显示进度
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True
            )
            
            # 实时输出
            for line in process.stdout:
                print(line, end='')
            
            process.wait()
            
            if process.returncode == 0:
                print("\n[OK] 下载完成！")
                return True
            else:
                print(f"\n[ERROR] 下载失败，返回码: {process.returncode}")
                return False
            
        except Exception as e:
            print(f"\n[ERROR] 下载出错: {e}")
            return False
    
    def download_with_proxy(self, proxy_url):
        """使用代理下载"""
        print(f"\n尝试使用代理: {proxy_url}")
        # 实现代理下载逻辑
        pass
    
    def verify_download(self):
        """验证下载完整性"""
        print("\n" + "="*60)
        print("验证下载完整性")
        print("="*60)
        
        subset_dir = self.output_dir / "20171106_subset"
        
        if not subset_dir.exists():
            print(f"[ERROR] 未找到下载目录: {subset_dir}")
            return False
        
        # 统计文件
        dng_files = list(subset_dir.glob("**/*.dng"))
        jpg_files = list(subset_dir.glob("**/*.jpg"))
        
        print(f"[OK] DNG文件数量: {len(dng_files)}")
        print(f"[OK] JPG文件数量: {len(jpg_files)}")
        
        if len(dng_files) == 0:
            print("[ERROR] 未找到DNG文件，下载可能不完整")
            return False
        
        print("[OK] 下载验证通过")
        return True
    
    def preprocess_dataset(self):
        """预处理数据集"""
        print("\n" + "="*60)
        print("预处理数据集")
        print("="*60)
        
        try:
            import rawpy
        except ImportError:
            print("安装rawpy...")
            subprocess.run([sys.executable, '-m', 'pip', 'install', 'rawpy'], 
                          check=True)
            import rawpy
        
        import cv2
        import numpy as np
        
        input_dir = self.output_dir / "20171106_subset"
        hdr_output = self.output_dir / "hdr"
        ldr_output = self.output_dir / "ldr"
        
        hdr_output.mkdir(exist_ok=True)
        ldr_output.mkdir(exist_ok=True)
        
        # 查找所有DNG文件
        dng_files = list(input_dir.glob("**/*.dng"))
        
        print(f"找到 {len(dng_files)} 个DNG文件")
        print("开始转换为HDR格式...")
        
        for i, dng_file in enumerate(tqdm(dng_files, desc="处理进度")):
            try:
                # 读取DNG
                with rawpy.imread(str(dng_file)) as raw:
                    # 后处理为HDR（线性gamma，不自动调整亮度）
                    rgb = raw.postprocess(
                        gamma=(1, 1),
                        no_auto_bright=True,
                        output_bps=16
                    )
                
                # 转换为float32 HDR
                hdr = rgb.astype(np.float32) / 65535.0
                
                # 保存HDR
                base_name = f"{i:04d}"
                hdr_path = hdr_output / f"{base_name}.hdr"
                cv2.imwrite(str(hdr_path), hdr)
                
                # 生成LDR参考（Reinhard色调映射）
                ldr = hdr / (1 + hdr)
                ldr = np.clip(ldr, 0, 1)
                ldr_uint8 = (ldr * 255).astype(np.uint8)
                
                ldr_path = ldr_output / f"{base_name}.png"
                cv2.imwrite(str(ldr_path), ldr_uint8)
                
            except Exception as e:
                print(f"\n处理 {dng_file.name} 时出错: {e}")
                continue
        
        print(f"\n[OK] 预处理完成")
        print(f"  HDR图像: {len(list(hdr_output.glob('*.hdr')))}")
        print(f"  LDR图像: {len(list(ldr_output.glob('*.png')))}")
        
        return True
    
    def create_train_val_split(self, train_ratio=0.9):
        """创建训练集和验证集划分"""
        print("\n" + "="*60)
        print("创建训练/验证集划分")
        print("="*60)
        
        import shutil
        import random
        
        hdr_dir = self.output_dir / "hdr"
        ldr_dir = self.output_dir / "ldr"
        
        # 创建划分目录
        train_hdr = self.output_dir / "train" / "hdr"
        train_ldr = self.output_dir / "train" / "ldr"
        val_hdr = self.output_dir / "val" / "hdr"
        val_ldr = self.output_dir / "val" / "ldr"
        
        for d in [train_hdr, train_ldr, val_hdr, val_ldr]:
            d.mkdir(parents=True, exist_ok=True)
        
        # 获取所有文件
        hdr_files = sorted(list(hdr_dir.glob("*.hdr")))
        
        # 随机划分
        random.shuffle(hdr_files)
        split_idx = int(len(hdr_files) * train_ratio)
        
        train_files = hdr_files[:split_idx]
        val_files = hdr_files[split_idx:]
        
        # 复制训练集
        for hdr_file in tqdm(train_files, desc="复制训练集"):
            base_name = hdr_file.stem
            ldr_file = ldr_dir / f"{base_name}.png"
            
            shutil.copy2(hdr_file, train_hdr / hdr_file.name)
            if ldr_file.exists():
                shutil.copy2(ldr_file, train_ldr / ldr_file.name)
        
        # 复制验证集
        for hdr_file in tqdm(val_files, desc="复制验证集"):
            base_name = hdr_file.stem
            ldr_file = ldr_dir / f"{base_name}.png"
            
            shutil.copy2(hdr_file, val_hdr / hdr_file.name)
            if ldr_file.exists():
                shutil.copy2(ldr_file, val_ldr / ldr_file.name)
        
        print(f"\n[OK] 划分完成")
        print(f"  训练集: {len(train_files)}")
        print(f"  验证集: {len(val_files)}")
        
        return True


def main():
    parser = argparse.ArgumentParser(description='下载HDR+数据集')
    parser.add_argument('--output_dir', type=str, default='./datasets/HDR+',
                       help='输出目录')
    parser.add_argument('--skip_download', action='store_true',
                       help='跳过下载（如果已经下载）')
    parser.add_argument('--skip_preprocess', action='store_true',
                       help='跳过预处理')
    parser.add_argument('--train_ratio', type=float, default=0.9,
                       help='训练集比例')
    
    args = parser.parse_args()
    
    downloader = HDRPlusDownloader(args.output_dir)
    
    # 1. 下载数据集
    if not args.skip_download:
        success = downloader.download_with_gsutil()
        if not success:
            print("\n下载失败，请尝试以下方法：")
            print("1. 检查网络连接")
            print("2. 使用代理/VPN")
            print("3. 手动从官网下载: http://www.hdrplusdata.org/")
            return
    
    # 2. 验证下载
    if not downloader.verify_download():
        print("\n下载验证失败，请重新下载")
        return
    
    # 3. 预处理
    if not args.skip_preprocess:
        downloader.preprocess_dataset()
    
    # 4. 划分训练/验证集
    downloader.create_train_val_split(args.train_ratio)
    
    print("\n" + "="*60)
    print("数据集准备完成！")
    print("="*60)
    print(f"数据集位置: {args.output_dir}")
    print("\n训练命令:")
    print(f"python training/train_teacher.py --hdr_dir {args.output_dir}/train/hdr --ldr_dir {args.output_dir}/train/ldr")


if __name__ == "__main__":
    main()
