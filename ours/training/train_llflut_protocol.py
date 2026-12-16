# -*- coding: utf-8 -*-
"""LLF-LUT 标准协议重训 DualBranch-SpatialLUT

用 LLF-LUT 官方 HDR+ 480p 数据（uint8 输入）从头训练我们的模型，
使评测结果与 LLF-LUT / DPRNet 论文的 SOTA 数字可直接比较。

数据协议（与 llflut_official/data/dataset.py HDRplus_LDR 完全一致）:
  - input: {root}/middle_480p/{name}.png   uint8, /255.0
  - gt:    {root}/output_480p/{name}.jpg   uint8, /255.0
  - 划分:  {root}/train.txt (675) / valid.txt (13) / test.txt (247)

模型: DualBranchSpatialLUT lut_dim=33 grid=4x5 hf_ch=24 (~400K 参数)

用法:
  python -u train_llflut_protocol.py --epochs 60 --lr 1e-4
"""

import os
import sys
import argparse
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_OURS = os.path.join(_ROOT, "ours")
for _p in (_ROOT, _OURS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

Image.MAX_IMAGE_PIXELS = None


def _read_split(root, split):
    """读取 train/valid/test.txt 的文件名列表（无扩展名）"""
    txt = os.path.join(root, f"{split}.txt")
    with open(txt, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


class LLFLUTDataset(Dataset):
    """LLF-LUT HDR+ 480p 数据集（uint8 输入，对齐官方协议）"""

    def __init__(self, root, split="train", augment=False, crop_size=480):
        self.root = root
        self.names = _read_split(root, split)
        self.augment = augment
        self.crop_size = crop_size

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        inp_path = os.path.join(self.root, "middle_480p", f"{name}.png")
        gt_path = os.path.join(self.root, "output_480p", f"{name}.jpg")

        inp = np.array(Image.open(inp_path).convert("RGB")).astype(np.float32) / 255.0
        gt = np.array(Image.open(gt_path).convert("RGB")).astype(np.float32) / 255.0

        if self.augment:
            # 随机裁剪到统一 cs×cs（HDR+ 有 480×640 与 640×480 两种）
            h, w = inp.shape[:2]
            cs = self.crop_size
            y = np.random.randint(0, h - cs + 1) if h > cs else 0
            x = np.random.randint(0, w - cs + 1) if w > cs else 0
            inp = inp[y:y + cs, x:x + cs]
            gt = gt[y:y + cs, x:x + cs]
            if np.random.rand() < 0.5:  # 水平翻转
                inp = np.ascontiguousarray(inp[:, ::-1])
                gt = np.ascontiguousarray(gt[:, ::-1])
            if np.random.rand() < 0.5:  # 垂直翻转
                inp = np.ascontiguousarray(inp[::-1])
                gt = np.ascontiguousarray(gt[::-1])

        inp = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1)))
        gt = torch.from_numpy(np.ascontiguousarray(gt.transpose(2, 0, 1)))
        return {"hdr": inp, "ldr": gt, "name": name}


def ssim_loss(pred, target):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_p = F.avg_pool2d(pred, 3, 1, 1)
    mu_t = F.avg_pool2d(target, 3, 1, 1)
    sigma_p = F.avg_pool2d(pred * pred, 3, 1, 1) - mu_p ** 2
    sigma_t = F.avg_pool2d(target * target, 3, 1, 1) - mu_t ** 2
    sigma_pt = F.avg_pool2d(pred * target, 3, 1, 1) - mu_p * mu_t
    ssim = ((2 * mu_p * mu_t + C1) * (2 * sigma_pt + C2)) / \
           ((mu_p ** 2 + mu_t ** 2 + C1) * (sigma_p + sigma_t + C2))
    return 1 - ssim.mean()


def build_model(lut_dim=33, grid_h=4, grid_w=5, hf_ch=24, hf_num_down=2):
    """通过 importlib 加载 DualBranchSpatialLUT（与现有训练脚本一致）"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "dualbranch_spatial_lut",
        os.path.join(_OURS, "models", "student", "dualbranch_spatial_lut.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dualbranch_spatial_lut"] = mod
    spec.loader.exec_module(mod)
    return mod.DualBranchSpatialLUT(
        lut_dim=lut_dim, grid_h=grid_h, grid_w=grid_w,
        hf_ch=hf_ch, hf_num_down=hf_num_down)


@torch.no_grad()
def evaluate_psnr_ssim(model, device, dataset, max_n=None):
    """在指定数据集上算 PSNR/SSIM（float 域，用于训练中监控）"""
    model.eval()
    psnrs, ssims = [], []
    n = len(dataset) if max_n is None else min(max_n, len(dataset))
    for i in range(n):
        s = dataset[i]
        hdr = s["hdr"].unsqueeze(0).to(device)
        gt = s["ldr"].unsqueeze(0).to(device)
        pred = model(hdr).clamp(0, 1)
        mse = F.mse_loss(pred, gt).item()
        psnrs.append(-10 * np.log10(mse + 1e-8))
        ssims.append(1 - ssim_loss(pred, gt).item())
    model.train()
    return float(np.mean(psnrs)), float(np.mean(ssims))


def main():
    ap = argparse.ArgumentParser(description="LLF-LUT 协议重训 DualBranch-SpatialLUT")
    ap.add_argument("--data_root", type=str,
                    default=r"C:\gongzuo\migrate_pack\第三个点\Data\HDR+_480p")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--w_l1", type=float, default=1.0)
    ap.add_argument("--w_ssim", type=float, default=0.5)
    ap.add_argument("--lut_dim", type=int, default=33)
    ap.add_argument("--grid_h", type=int, default=4)
    ap.add_argument("--grid_w", type=int, default=5)
    ap.add_argument("--hf_ch", type=int, default=24)
    ap.add_argument("--hf_num_down", type=int, default=2)
    ap.add_argument("--out_dir", type=str,
                    default=os.path.join(_OURS, "outputs", "llflut_protocol",
                                         "dualbranch_480p"))
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[llflut] device={device} out={args.out_dir}")
    print(f"[llflut] data_root={args.data_root}")

    # 数据集
    train_ds = LLFLUTDataset(args.data_root, split="train", augment=True)
    valid_ds = LLFLUTDataset(args.data_root, split="valid", augment=False)
    test_ds = LLFLUTDataset(args.data_root, split="test", augment=False)
    print(f"[llflut] train={len(train_ds)} valid={len(valid_ds)} test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True)

    # 模型（从头训练：输入分布与旧 16bit ckpt 完全不同）
    model = build_model(args.lut_dim, args.grid_h, args.grid_w,
                        hf_ch=args.hf_ch, hf_num_down=args.hf_num_down).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[llflut] params={n_params:,} (从头训练, uint8 输入)")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    best_psnr = -1.0
    for epoch in range(args.epochs):
        t0 = time.time()
        ep_l1, ep_ssim, nb = 0.0, 0.0, 0

        for batch in train_loader:
            hdr = batch["hdr"].to(device)
            gt = batch["ldr"].to(device).clamp(0, 1)

            pred = model(hdr).clamp(0, 1)
            l1 = F.l1_loss(pred, gt)
            ss = ssim_loss(pred, gt)
            loss = args.w_l1 * l1 + args.w_ssim * ss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ep_l1 += l1.item()
            ep_ssim += ss.item()
            nb += 1
            if nb % 20 == 0:
                print(f"  e{epoch} s{nb} l1={l1.item():.4f} ssim={ss.item():.4f}")

        scheduler.step()
        dt = time.time() - t0
        print(f"[llflut] epoch {epoch} ({dt:.1f}s) "
              f"l1={ep_l1/nb:.4f} ssim={ep_ssim/nb:.4f} "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        # 定期在 valid 上监控
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            vp, vs = evaluate_psnr_ssim(model, device, valid_ds)
            print(f"[llflut]   valid e{epoch}: PSNR={vp:.3f} SSIM={vs:.4f}")
            if vp > best_psnr:
                best_psnr = vp
                torch.save(model.state_dict(),
                           os.path.join(args.out_dir, "student_best.pth"))
                print(f"[llflut]   * new best valid PSNR={vp:.3f}, saved")

        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, f"student_epoch_{epoch+1:03d}.pth"))

    final_path = os.path.join(args.out_dir, "student_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"[llflut] 训练完成 -> {final_path}")

    # 最终在 247 张 test 上的 float PSNR/SSIM（精确四指标由 eval 脚本算）
    tp, ts = evaluate_psnr_ssim(model, device, test_ds)
    print(f"[llflut] test(247) float PSNR={tp:.3f} SSIM={ts:.4f}")

    import json
    with open(os.path.join(args.out_dir, "result.json"), "w") as f:
        json.dump({
            "config": vars(args),
            "best_valid_psnr": best_psnr,
            "test_psnr_float": tp,
            "test_ssim_float": ts,
            "params": n_params,
        }, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
