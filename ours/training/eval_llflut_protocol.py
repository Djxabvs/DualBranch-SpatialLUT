# -*- coding: utf-8 -*-
"""LLF-LUT 官方协议四指标评测（247 张 HDR+ 480p 测试集）

指标严格对齐 llflut_official/utils/average_meter.py:
  - PSNR:  skimage.metrics.peak_signal_noise_ratio(data_range=255)
  - SSIM:  skimage.metrics.structural_similarity(channel_axis=2, data_range=255)
  - LPIPS: lpips.LPIPS(net='alex')，输入映射到 [-1,1]
  - DeltaE: skimage.color.deltaE_ciede94(rgb2lab(pred), rgb2lab(gt))

图像域与官方一致：pred/gt 均转 uint8 [0,255]（tensor2im *255 clip round）。

用法:
  python -u eval_llflut_protocol.py --ckpt "..\outputs\llflut_protocol\dualbranch_480p\student_final.pth"
"""

import os
import sys
import argparse

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_OURS = os.path.join(_ROOT, "ours")
for _p in (_ROOT, _OURS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from PIL import Image
import torch
from skimage.color import rgb2lab, deltaE_cie76
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

Image.MAX_IMAGE_PIXELS = None


def _read_split(root, split):
    with open(os.path.join(root, f"{split}.txt"), "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def _to_uint8(arr01):
    """float [0,1] -> uint8 [0,255]，与官方 tensor2im 一致"""
    return np.clip(np.round(arr01 * 255.0), 0, 255).astype(np.uint8)


def build_model(lut_dim=33, grid_h=4, grid_w=5, hf_ch=24, hf_num_down=2):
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
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str,
                    default=r"C:\gongzuo\migrate_pack\第三个点\Data\HDR+_480p")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--lut_dim", type=int, default=33)
    ap.add_argument("--grid_h", type=int, default=4)
    ap.add_argument("--grid_w", type=int, default=5)
    ap.add_argument("--hf_ch", type=int, default=24)
    ap.add_argument("--out_json", type=str, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval-llflut] device={device} ckpt={args.ckpt}")

    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device)

    model = build_model(args.lut_dim, args.grid_h, args.grid_w,
                        hf_ch=args.hf_ch).to(device)
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    print(f"[eval-llflut] params={sum(p.numel() for p in model.parameters()):,}")

    names = _read_split(args.data_root, args.split)
    print(f"[eval-llflut] {args.split} 共 {len(names)} 张")

    res = {"PSNR": [], "SSIM": [], "LPIPS": [], "DeltaE": []}
    for i, name in enumerate(names):
        inp_path = os.path.join(args.data_root, "middle_480p", f"{name}.png")
        gt_path = os.path.join(args.data_root, "output_480p", f"{name}.jpg")

        inp = np.array(Image.open(inp_path).convert("RGB")).astype(np.float32) / 255.0
        gt01 = np.array(Image.open(gt_path).convert("RGB")).astype(np.float32) / 255.0

        inp_t = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(device)
        pred = model(inp_t).clamp(0, 1)
        pred01 = pred[0].permute(1, 2, 0).cpu().numpy()

        pred_u8 = _to_uint8(pred01)
        gt_u8 = _to_uint8(gt01)

        res["PSNR"].append(peak_signal_noise_ratio(
            gt_u8.astype(np.float64), pred_u8.astype(np.float64), data_range=255))
        res["SSIM"].append(structural_similarity(
            gt_u8.astype(np.float64), pred_u8.astype(np.float64),
            channel_axis=2, data_range=255))
        res["DeltaE"].append(float(deltaE_cie76(
            rgb2lab(gt_u8), rgb2lab(pred_u8)).mean()))

        lp = lpips_fn(pred * 2 - 1,
                      torch.from_numpy(gt01.transpose(2, 0, 1)).unsqueeze(0).to(device) * 2 - 1)
        res["LPIPS"].append(float(lp.item()))

        if (i + 1) % 50 == 0 or i == len(names) - 1:
            print(f"  [{i+1}/{len(names)}] "
                  f"PSNR={np.mean(res['PSNR']):.3f} "
                  f"SSIM={np.mean(res['SSIM']):.4f} "
                  f"LPIPS={np.mean(res['LPIPS']):.4f} "
                  f"DeltaE={np.mean(res['DeltaE']):.4f}")

    summary = {k: float(np.mean(v)) for k, v in res.items()}
    print(f"\n===== LLF-LUT 协议最终结果（{len(names)} 张）=====")
    for k, v in summary.items():
        print(f"  {k:8s}: {v:.4f}")

    out_json = args.out_json or os.path.join(
        os.path.dirname(args.ckpt), "eval_llflut_protocol.json")
    import json
    with open(out_json, "w") as f:
        json.dump({"ckpt": args.ckpt, "split": args.split,
                   "n_images": len(names), "metrics": summary}, f, indent=2)
    print(f"\n[done] -> {out_json}")


if __name__ == "__main__":
    main()
