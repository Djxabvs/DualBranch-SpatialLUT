# -*- coding: utf-8 -*-
"""任务 3a：Spatial LUT 烘焙/高效推理

原版 SpatialLUTBranch 推理路径：
  feat(x) -> lut_grid [B,3*lut_dim,gh,gw]
       -> interpolate 到 [B,3*lut_dim,H,W]    <- 大内存 + 大算力
       -> 逐像素 gather

烘焙版（BakedSpatialLUTBranch）：
  feat(x) -> lut_grid [B,3*lut_dim,gh,gw]
       -> 在低分辨率下采样输入 x_low = adaptive_avg_pool2d(x, (gh,gw))
       -> 在 grid 上 gather 得到 out_low [B,3,gh,gw]
       -> 双线性上采样 out_low -> [B,3,H,W]

复杂度对比（H=1080, W=1920, lut_dim=33, gh=4, gw=5）：
  原版 lut_full 内存：3*33*H*W ≈ 411M floats
  烘焙版 lut_grid：3*33*4*5 = 1980 floats
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BakedSpatialLUTBranch(nn.Module):
    """烘焙版空间变 LUT：在低分辨率做 gather，再上采样。"""

    def __init__(self, feat, lut_head, lut_dim, grid_h, grid_w):
        super().__init__()
        self.feat = feat
        self.lut_head = lut_head
        self.lut_dim = lut_dim
        self.grid_h = grid_h
        self.grid_w = grid_w

    def forward(self, x):
        B, _, H, W = x.shape
        feat = self.feat(x)
        lut_grid = self.lut_head(feat)  # [B,3*lut_dim,gh,gw]
        lut_grid = lut_grid.view(B, 3, self.lut_dim, self.grid_h, self.grid_w)

        # 下采样输入到 grid 分辨率
        x_low = F.adaptive_avg_pool2d(x, (self.grid_h, self.grid_w))  # [B,3,gh,gw]

        # 在 grid 上做 LUT gather
        out_low = torch.zeros_like(x_low)
        for c in range(3):
            vals = x_low[:, c]  # [B,gh,gw]
            idx = vals * (self.lut_dim - 1)
            idx0 = torch.floor(idx).long().clamp(0, self.lut_dim - 2)
            idx1 = idx0 + 1
            w = idx - idx0.float()
            lut_c = lut_grid[:, c]  # [B,lut_dim,gh,gw]
            v0 = torch.gather(lut_c, 1, idx0.unsqueeze(1)).squeeze(1)
            v1 = torch.gather(lut_c, 1, idx1.unsqueeze(1)).squeeze(1)
            out_low[:, c] = v0 * (1 - w) + v1 * w

        # 上采样结果到全分辨率
        out = F.interpolate(out_low, size=(H, W), mode='bilinear', align_corners=False)
        return out


class BakedDualBranchSpatialLUT(nn.Module):
    """烘焙版 DualBranchSpatialLUT（共享原版权重，仅低频分支推理路径不同）。"""

    def __init__(self):
        super().__init__()
        self.low_freq = None
        self.high_freq = None

    @staticmethod
    def from_original(model):
        """从原版 DualBranchSpatialLUT 构造烘焙版（共享权重，不复制参数）。"""
        new = BakedDualBranchSpatialLUT()
        new.low_freq = BakedSpatialLUTBranch(
            model.low_freq.feat,
            model.low_freq.lut_head,
            model.low_freq.lut_dim,
            model.low_freq.grid_h,
            model.low_freq.grid_w,
        )
        new.high_freq = model.high_freq
        return new

    def forward(self, x):
        low = self.low_freq(x)
        high = self.high_freq(x)
        return low + high
