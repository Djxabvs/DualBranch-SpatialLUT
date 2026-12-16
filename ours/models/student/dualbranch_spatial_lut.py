# -*- coding: utf-8 -*-
"""DualBranch 空间变 LUT 改进版（Phase 2 方向 2）

改进点：低频分支从全局 1D-LUT 改为空间变 LUT 网格
- 原设计：lut_head 输出 [B, 3, lut_dim] 全局 1D-LUT（空间无关）
- 新设计：lut_head 输出 [B, 3, lut_dim, H_g, W_g] 空间变 LUT 网格
  类似 DPRNet 的 LF_mapping 输出（8x11 网格），但分辨率可调

这解决了诊断发现的问题：教师 LUT 虽然空间 std=0，
但高频分支需要空间变残差来补偿局部差异。
空间变 LUT 网格让低频分支也能捕捉局部色调变化。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, down=False):
        super().__init__()
        stride = 2 if down else 1
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride, 1)
        self.norm = nn.GroupNorm(8, out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, 2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class SpatialLUTBranch(nn.Module):
    """空间变 LUT 分支：输出低分辨率 LUT 网格，双线性上采样到全分辨率"""

    def __init__(self, in_ch=3, lut_dim=33, grid_h=8, grid_w=11, feat_ch=64):
        super().__init__()
        self.lut_dim = lut_dim
        self.grid_h = grid_h
        self.grid_w = grid_w

        # 轻量特征提取（保持与原版一致的下采样率）
        self.feat = nn.Sequential(
            ConvBlock(in_ch, 16, down=True),      # H/2
            ConvBlock(16, 32, down=True),         # H/4
            ConvBlock(32, 64, down=True),         # H/8
            ConvBlock(64, feat_ch, down=True),    # H/16
        )

        # 空间变 LUT 预测头：先全局池化，再 reshape 到 grid
        self.lut_head = nn.Sequential(
            ConvBlock(feat_ch, feat_ch),
            nn.AdaptiveAvgPool2d((grid_h, grid_w)),
            nn.Conv2d(feat_ch, 3 * lut_dim, 1),
        )

        # 初始化让 LUT 接近恒等
        self._init_lut()

    def _init_lut(self):
        with torch.no_grad():
            # 最后一层权重和偏置置零，让初始 LUT 接近线性 ramp
            self.lut_head[-1].weight.zero_()
            self.lut_head[-1].bias.zero_()
            # 设置 bias 让输出接近线性 ramp
            dim = self.lut_dim
            for c in range(3):
                start = c * dim
                ramp = torch.linspace(0, 1, dim)
                # bias shape: [3*lut_dim, grid_h, grid_w]
                # 每个通道的 lut_dim 个控制点初始化为线性 ramp
                for i in range(dim):
                    self.lut_head[-1].bias.data[start + i] = ramp[i]

    def forward(self, x):
        """
        x: [B,3,H,W] in [0,1]
        return: [B,3,H,W] LUT 应用后的结果
        """
        B, _, H, W = x.shape
        feat = self.feat(x)  # [B,feat_ch,H/16,W/16]

        # 预测空间变 LUT 网格
        lut_grid = self.lut_head(feat)  # [B, 3*lut_dim, grid_h, grid_w]
        lut_grid = lut_grid.view(B, 3, self.lut_dim, self.grid_h, self.grid_w)

        # 上采样到全分辨率
        lut_full = F.interpolate(
            lut_grid.view(B, 3 * self.lut_dim, self.grid_h, self.grid_w),
            size=(H, W), mode='bilinear', align_corners=False
        ).view(B, 3, self.lut_dim, H, W)

        # 应用 LUT：对每通道做 1D 插值
        out = torch.zeros_like(x)
        for c in range(3):
            vals = x[:, c]  # [B,H,W]
            idx = vals * (self.lut_dim - 1)
            idx0 = torch.floor(idx).long().clamp(0, self.lut_dim - 2)
            idx1 = idx0 + 1
            w = idx - idx0.float()

            # lut_full[:, c] shape: [B, lut_dim, H, W]
            lut_c = lut_full[:, c]  # [B,lut_dim,H,W]
            #  gather: 在 dim=1 上按 idx0/idx1 取
            v0 = torch.gather(lut_c, 1, idx0.unsqueeze(1)).squeeze(1)
            v1 = torch.gather(lut_c, 1, idx1.unsqueeze(1)).squeeze(1)
            out[:, c] = v0 * (1 - w) + v1 * w

        return out


class HighFreqResidualBranch(nn.Module):
    """高频分支：轻量 UNet 残差（与原版一致）"""

    def __init__(self, in_ch=3, ch=24, num_down=2):
        super().__init__()
        self.enc0 = ConvBlock(in_ch, ch)
        self.downs = nn.ModuleList()
        c = ch
        for _ in range(num_down):
            self.downs.append(ConvBlock(c, c * 2, down=True))
            c *= 2
        self.bottleneck = nn.Sequential(ConvBlock(c, c), ConvBlock(c, c))
        self.ups = nn.ModuleList()
        for _ in range(num_down):
            skip_ch = c // 2
            self.ups.append(UpBlock(c, skip_ch, skip_ch))
            c = skip_ch
        self.head = nn.Conv2d(ch, in_ch, 3, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        skips = []
        h = self.enc0(x)
        skips.append(h)
        for down in self.downs:
            h = down(h)
            skips.append(h)
        h = self.bottleneck(h)
        for i, up in enumerate(self.ups):
            skip = skips[-(i + 2)]
            h = up(h, skip)
        return self.head(h)


class DualBranchSpatialLUT(nn.Module):
    """双分支学生：空间变 LUT + 高频残差"""

    def __init__(self, lut_dim=33, grid_h=8, grid_w=11, hf_ch=24, hf_num_down=2):
        super().__init__()
        self.low_freq = SpatialLUTBranch(3, lut_dim, grid_h, grid_w)
        self.high_freq = HighFreqResidualBranch(3, hf_ch, hf_num_down)

    def forward(self, x):
        low = self.low_freq(x)
        high = self.high_freq(x)
        return low + high


def build_dualbranch_spatial_lut(lut_dim=33, grid_h=8, grid_w=11, hf_ch=24, hf_num_down=2):
    return DualBranchSpatialLUT(lut_dim, grid_h, grid_w, hf_ch, hf_num_down)


if __name__ == "__main__":
    model = DualBranchSpatialLUT()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"DualBranchSpatialLUT params: {n_params:,}")

    lf_params = sum(p.numel() for p in model.low_freq.parameters())
    hf_params = sum(p.numel() for p in model.high_freq.parameters())
    print(f"  LowFreq (Spatial LUT): {lf_params:,}")
    print(f"  HighFreq (UNet): {hf_params:,}")

    x = torch.rand(2, 3, 480, 640)
    y = model(x)
    print(f"Input: {x.shape}, Output: {y.shape}")
    print(f"Output range: [{y.min():.3f}, {y.max():.3f}]")

    loss = y.sum()
    loss.backward()
    print("Backward OK")
