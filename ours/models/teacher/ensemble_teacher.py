# -*- coding: utf-8 -*-
"""Ensemble 教师：DPRNet + 传统 TMO (Reinhard / Drago)

为 Phase 2 蒸馏提供多样性更强的伪标签。
接口兼容 DPRNet teacher：forward(hdr, phase="test") -> [B,3,H,W] in [0,1]

融合权重（和为 1）：
    DPRNet   : 0.50  (数据驱动强基线，HDR+ 上 ~21.8 dB)
    Reinhard : 0.25  (全局摄影 TMO，保整体对比度)
    Drago    : 0.25  (自适应对数 TMO，保局部细节)
"""

import os
import sys

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
_DPRNET = os.path.join(_ROOT, "DPRNet-main", "codes")
for _p in (_ROOT, _DPRNET):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------- 传统 TMO（线性 HDR 域，输入已归一化到 [0,1]） ----------

def _luminance(x):
    """x: [B,3,H,W] in [0,1]，返回 [B,1,H,W]"""
    return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]


def reinhard_tmo(hdr, key=0.18, eps=1e-6):
    """Reinhard 摄影 TMO。hdr: [B,3,H,W] in [0,1]（视为线性 HDR）"""
    # 把 [0,1] 当作相对 HDR 亮度（HDR+ 的 16bit 已线性化）
    L = _luminance(hdr)
    L_mean = L.mean(dim=(2, 3), keepdim=True).clamp_min(eps)
    # 按场景平均亮度缩放到目标 key
    L_scaled = key / L_mean * L
    L_out = L_scaled / (1.0 + L_scaled)
    # 保色彩方向的比例缩放
    ratio = L_out / (L + eps)
    out = (hdr * ratio).clamp(0, 1)
    return out


def drago_tmo(hdr, bias=0.85, max_lum=1.0, eps=1e-6):
    """Drago 自适应对数 TMO。hdr: [B,3,H,W] in [0,1]"""
    L = _luminance(hdr)
    L_max = L.amax(dim=(2, 3), keepdim=True).clamp_min(eps)
    L_wa = L.mean(dim=(2, 3), keepdim=True).clamp_min(eps)
    # 归一化世界亮度
    L_norm = L / L_wa
    # Drago 自适应分母（对数域插值，bias 控制暗部/亮部权衡）
    max_norm = L_max / L_wa
    log_max = torch.log10(max_norm + 1.0).clamp_min(eps)
    # 逐像素自适应压缩
    numerator = torch.log10(L_norm + 1.0)
    denom_inner = (L_norm / max_norm.clamp_min(eps)) ** (torch.log10(torch.tensor(bias, device=hdr.device)) / log_max.clamp_min(eps) * -1.0 + 2.0)
    denom = torch.log10(2.0 + 8.0 * denom_inner.clamp_min(eps))
    L_out = (numerator / denom.clamp_min(eps)) / log_max
    L_out = L_out.clamp(0, 1)
    ratio = L_out / (L / L_max.clamp_min(eps) + eps)
    # 限制 ratio 防溢出
    ratio = ratio.clamp(0, 10.0)
    out = ((hdr / L_max.clamp_min(eps)) * ratio).clamp(0, 1)
    return out


# ---------- Ensemble 教师 ----------

class EnsembleTeacher(nn.Module):
    """DPRNet + Reinhard + Drago 加权融合教师"""

    def __init__(self, dprnet_ckpt=None, device="cuda",
                 w_dprnet=0.5, w_reinhard=0.25, w_drago=0.25):
        super().__init__()
        from models.archs.DPRNet_arch import DPRNet
        if dprnet_ckpt is None:
            dprnet_ckpt = os.path.join(
                _ROOT, "DPRNet-main", "experiments",
                "DPRNet_hdrplus480p_archived_260927-011901",
                "models", "latest_G.pth")
        dprnet = DPRNet()
        state = torch.load(dprnet_ckpt, map_location="cpu")
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
        dprnet.load_state_dict(state, strict=True)
        self.dprnet = dprnet.to(device).eval()
        for p in self.dprnet.parameters():
            p.requires_grad_(False)

        # 归一化融合权重
        total = w_dprnet + w_reinhard + w_drago
        self.w_dprnet = w_dprnet / total
        self.w_reinhard = w_reinhard / total
        self.w_drago = w_drago / total
        print(f"[ensemble] DPRNet loaded, weights: dprnet={self.w_dprnet:.2f} "
              f"reinhard={self.w_reinhard:.2f} drago={self.w_drago:.2f}")

    @torch.no_grad()
    def forward(self, hdr, phase="test"):
        """hdr: [B,3,H,W] in [0,1]，返回融合教师输出 [B,3,H,W] in [0,1]"""
        t_dprnet = self.dprnet(hdr, phase=phase).clamp(0, 1)
        t_reinhard = reinhard_tmo(hdr)
        t_drago = drago_tmo(hdr)
        out = (self.w_dprnet * t_dprnet +
               self.w_reinhard * t_reinhard +
               self.w_drago * t_drago)
        return out.clamp(0, 1)


if __name__ == "__main__":
    # 自测：随机 HDR 输入，验证输出范围与融合权重
    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = EnsembleTeacher(device=device)
    x = torch.rand(2, 3, 64, 96, device=device)
    with torch.no_grad():
        y = teacher(x)
    print(f"[ensemble] input {tuple(x.shape)} -> output {tuple(y.shape)} "
          f"range [{y.min().item():.3f}, {y.max().item():.3f}]")
    assert y.shape == x.shape
    assert 0 <= y.min() and y.max() <= 1
    print("[ensemble] self-test passed")
