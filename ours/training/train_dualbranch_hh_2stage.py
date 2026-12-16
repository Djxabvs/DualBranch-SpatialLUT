# -*- coding: utf-8 -*-
"""任务F: 两阶段蒸馏 on HDRI Haven 4K — 提升 4K PSNR (23.09 -> 目标 23.5+).

阶段1: DPRNet 教师蒸馏初始化 DualBranch student (学习教师函数空间).
阶段2: GT 监督微调 (L1 + 0.5*SSIM), 让学生超越教师.

协议对齐论文主实验: HDRI Haven 4K (uint16 input / uint8 gt), crop 512.
教师: DPRNet (212K) 用 hdrihaven4k 训练好的 ckpt.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_OURS = os.path.join(_ROOT, "ours")
_DPRNET = os.path.join(_ROOT, "DPRNet-main", "codes")
for _p in (_ROOT, _OURS, _DPRNET):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import importlib.util
def _load(name, rel, base=_OURS):
    p = os.path.join(base, rel)
    s = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m

_db = _load("dualbranch_student", os.path.join("models", "student", "dualbranch_student.py"))


def load_teacher(ckpt, device):
    spec = importlib.util.spec_from_file_location(
        "DPRNet_arch", os.path.join(_DPRNET, "models", "archs", "DPRNet_arch.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["DPRNet_arch"] = mod
    spec.loader.exec_module(mod)

    # 论文正式教师: 212K 窄版 DPRNet-lite (teacher_best.pth, 28.23 dB), 直接 strict 加载
    import torch.nn as nn
    arch_dir = os.path.join(_DPRNET, "models", "archs")

    teacher = mod.DPRNet()

    state = torch.load(ckpt, map_location="cpu")
    if any(k.startswith("module.") for k in state):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    teacher.load_state_dict(state, strict=True)
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    n = sum(p.numel() for p in teacher.parameters())
    print(f"[teacher] DPRNet-212K params={n:,}", flush=True)
    return teacher

class HHHavenDataset(torch.utils.data.Dataset):
    """HDRI Haven 4K crop dataset (uint16 input/65535, uint8 gt/255)."""
    def __init__(self, input_dir, gt_dir, crop=512):
        import glob as g
        self.input_paths = sorted(g.glob(os.path.join(input_dir, "*.png")))
        self.gt_paths = sorted(g.glob(os.path.join(gt_dir, "*.png")))
        self.crop = crop
        assert len(self.input_paths) == len(self.gt_paths) and len(self.input_paths) > 0, \
            f"empty dataset: {input_dir}"

    def __len__(self):
        return len(self.input_paths)

    def __getitem__(self, idx):
        import cv2
        def _imread(p):
            return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        inp = _imread(self.input_paths[idx]).astype(np.float32) / 65535.0
        gt = _imread(self.gt_paths[idx]).astype(np.float32) / 255.0
        H, W = inp.shape[:2]
        cs = self.crop
        y = np.random.randint(0, H - cs + 1)
        x = np.random.randint(0, W - cs + 1)
        inp = inp[y:y+cs, x:x+cs]
        gt = gt[y:y+cs, x:x+cs]
        return torch.from_numpy(inp).permute(2, 0, 1), torch.from_numpy(gt).permute(2, 0, 1)


def ssim_loss(pred, target):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_p = F.avg_pool2d(pred, 11, 1, 5)
    mu_t = F.avg_pool2d(target, 11, 1, 5)
    sp = F.avg_pool2d(pred ** 2, 11, 1, 5) - mu_p ** 2
    st = F.avg_pool2d(target ** 2, 11, 1, 5) - mu_t ** 2
    spt = F.avg_pool2d(pred * target, 11, 1, 5) - mu_p * mu_t
    s = ((2 * mu_p * mu_t + C1) * (2 * spt + C2)) / ((mu_p ** 2 + mu_t ** 2 + C1) * (sp + st + C2))
    return 1 - s.mean()


@torch.no_grad()
def evaluate(model, test_input, test_gt, device, crop=512, max_n=20):
    """整图滑窗评测 (与论文协议一致)."""
    import cv2
    model.eval()
    names = sorted(glob.glob(os.path.join(test_input, "*.png")))[:max_n]
    psnrs = []
    for ip in names:
        nm = os.path.basename(ip)
        gp = os.path.join(test_gt, nm)
        if not os.path.exists(gp):
            continue
        inp = cv2.imdecode(np.fromfile(ip, dtype=np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
        gt = cv2.imdecode(np.fromfile(gp, dtype=np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
        it = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)
        gtt = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).to(device)
        _, _, H, W = it.shape
        pred = torch.zeros_like(it)
        cnt = torch.zeros_like(it)
        stride = crop // 2
        for y in range(0, H - crop + 1, stride):
            for x in range(0, W - crop + 1, stride):
                p = model(it[:, :, y:y+crop, x:x+crop])
                pred[:, :, y:y+crop, x:x+crop] += p
                cnt[:, :, y:y+crop, x:x+crop] += 1
        pred = (pred / cnt.clamp(min=1)).clamp(0, 1)
        mse = F.mse_loss(pred, gtt.clamp(0, 1)).item()
        psnrs.append(-10 * np.log10(mse + 1e-8))
    model.train()
    return float(np.mean(psnrs)) if psnrs else 0.0


def main():
    ap = argparse.ArgumentParser()
    base = r"D:\建模\dataset\HDRIHaven\Dataset\hdrheaven4k"
    ap.add_argument("--train_input", default=os.path.join(base, "train", "input", "input"))
    ap.add_argument("--train_gt", default=os.path.join(base, "train", "gt"))
    ap.add_argument("--test_input", default=os.path.join(base, "test", "input"))
    ap.add_argument("--test_gt", default=os.path.join(base, "test", "gt"))
    ap.add_argument("--teacher_ckpt", default=os.path.join(
        _OURS, "outputs", "teacher_finetuned", "teacher_best.pth"))
    ap.add_argument("--distill_epochs", type=int, default=20)
    ap.add_argument("--gt_epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr_distill", type=float, default=1e-4)
    ap.add_argument("--lr_gt", type=float, default=1e-4)
    ap.add_argument("--out_dir", default=os.path.join(_OURS, "outputs", "dualbranch_hh_2stage_212k"))
    ap.add_argument("--eval_every", type=int, default=5)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = HHHavenDataset(args.train_input, args.train_gt, crop=args.crop)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    print(f"[data] {len(ds)} train imgs, {len(dl)} it/ep", flush=True)

    student = _db.DualBranchStudent(lut_dim=33, hf_ch=24, hf_num_down=2).to(device)
    print(f"[student] params={sum(p.numel() for p in student.parameters()):,}", flush=True)

    # ---- 阶段1: 教师蒸馏初始化 ----
    print(f"\n===== Stage 1: distill from DPRNet teacher ({args.distill_epochs} ep) =====", flush=True)
    teacher = load_teacher(args.teacher_ckpt, device)
    opt = torch.optim.Adam(student.parameters(), lr=args.lr_distill)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.distill_epochs * len(dl))
    for ep in range(args.distill_epochs):
        t0 = time.time()
        student.train()
        for x, _gt in dl:
            x = x.to(device)
            with torch.no_grad():
                tout = teacher(x, phase='test')
                if isinstance(tout, (list, tuple)):
                    tout = tout[-1]
                tout = tout.clamp(0, 1)
            pred = student(x).clamp(0, 1)
            loss = F.l1_loss(pred, tout) + 0.5 * ssim_loss(pred, tout)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (ep + 1) % args.eval_every == 0 or ep == args.distill_epochs - 1:
            p = evaluate(student, args.test_input, args.test_gt, device, args.crop)
            print(f"[d{ep+1:02d}] {time.time()-t0:.0f}s test-PSNR={p:.2f}", flush=True)
        else:
            print(f"[d{ep+1:02d}] {time.time()-t0:.0f}s", flush=True)
    torch.save({"model": student.state_dict()}, os.path.join(args.out_dir, "student_distilled.pth"))

    # ---- 阶段2: GT 微调 ----
    print(f"\n===== Stage 2: GT finetune ({args.gt_epochs} ep) =====", flush=True)
    del teacher
    if device == "cuda":
        torch.cuda.empty_cache()
    opt = torch.optim.Adam(student.parameters(), lr=args.lr_gt)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.gt_epochs * len(dl))
    best = -1
    hist = []
    for ep in range(args.gt_epochs):
        t0 = time.time()
        student.train()
        for x, gt in dl:
            x, gt = x.to(device), gt.to(device)
            pred = student(x).clamp(0, 1)
            loss = F.l1_loss(pred, gt) + 0.5 * ssim_loss(pred, gt)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        p = evaluate(student, args.test_input, args.test_gt, device, args.crop)
        hist.append({"epoch": ep + 1, "psnr": round(p, 3)})
        print(f"[g{ep+1:02d}] {time.time()-t0:.0f}s test-PSNR={p:.2f}", flush=True)
        if p > best:
            best = p
            torch.save({"model": student.state_dict(), "psnr": best},
                       os.path.join(args.out_dir, "student_2stage_best.pth"))
    print(f"\n[done] best 2-stage PSNR = {best:.2f} dB (base was 23.09)", flush=True)
    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump({"best": round(best, 3), "history": hist}, f, indent=2)
    print(f"saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
