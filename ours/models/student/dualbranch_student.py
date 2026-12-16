"""
DualBranch-Student: 低频 LUT + 高频残差的双分支学生网络
针对 4K HDR 色调映射的蒸馏鸿沟问题设计：
- 低频分支：动态 3D LUT 处理全局色调映射（对应教师的 LF 分支）
- 高频分支：轻量 UNet 残差处理局部细节（对应教师的 HF 分支）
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


class LowFreqLUTBranch(nn.Module):
    """低频分支：预测逐图 3D LUT"""
    def __init__(self, in_ch=3, lut_dim=33, feat_ch=64):
        super().__init__()
        self.lut_dim = lut_dim
        # 轻量特征提取
        self.feat = nn.Sequential(
            ConvBlock(in_ch, 16, down=True),      # H/2
            ConvBlock(16, 32, down=True),         # H/4
            ConvBlock(32, 64, down=True),         # H/8
            ConvBlock(64, feat_ch, down=True),    # H/16
            nn.AdaptiveAvgPool2d(1),              # [B,feat_ch,1,1]
        )
        # LUT 参数预测：每个通道一条曲线
        self.lut_head = nn.Sequential(
            nn.Linear(feat_ch, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 3 * lut_dim),  # 每通道 lut_dim 个控制点
        )
        self._init_lut()

    def _init_lut(self):
        # 初始化让 LUT 接近恒等
        with torch.no_grad():
            self.lut_head[-1].weight.zero_()
            self.lut_head[-1].bias.zero_()
            # 设置 bias 让输出接近线性 ramp
            dim = self.lut_dim
            for c in range(3):
                start = c * dim
                self.lut_head[-1].bias[start:start+dim] = torch.linspace(0, 1, dim)

    def forward(self, x):
        """
        x: [B,3,H,W] in [0,1]
        return: [B,3,H,W] LUT 应用后的结果
        """
        B, _, H, W = x.shape
        feat = self.feat(x).flatten(1)  # [B,feat_ch]
        lut_params = self.lut_head(feat)  # [B, 3*lut_dim]
        luts = lut_params.view(B, 3, self.lut_dim)  # [B,3,lut_dim]

        # 应用 LUT：对每通道做 1D 插值
        out = torch.zeros_like(x)
        for c in range(3):
            vals = x[:, c]  # [B,H,W]
            # 映射到 [0, lut_dim-1]
            idx = vals * (self.lut_dim - 1)
            idx0 = torch.floor(idx).long().clamp(0, self.lut_dim-2)
            idx1 = idx0 + 1
            w = idx - idx0.float()

            lut_c = luts[:, c]  # [B,lut_dim]
            v0 = torch.gather(lut_c, 1, idx0.reshape(B, -1)).reshape(B, H, W)
            v1 = torch.gather(lut_c, 1, idx1.reshape(B, -1)).reshape(B, H, W)
            out[:, c] = v0 * (1 - w) + v1 * w

        return out


class HighFreqResidualBranch(nn.Module):
    """高频分支：轻量 UNet 残差"""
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
        # 零初始化输出头，初始时残差为 0
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        inp = x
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
        delta = self.head(h)
        return delta  # 残差，不加回原图


class DualBranchStudent(nn.Module):
    """双分支学生：低频 LUT + 高频残差"""
    def __init__(self, lut_dim=33, hf_ch=24, hf_num_down=2):
        super().__init__()
        self.low_freq = LowFreqLUTBranch(3, lut_dim)
        self.high_freq = HighFreqResidualBranch(3, hf_ch, hf_num_down)

    def forward(self, x):
        """
        x: [B,3,H,W] in [0,1]
        return: [B,3,H,W]
        """
        low = self.low_freq(x)      # 全局色调映射
        high = self.high_freq(x)    # 局部细节残差
        return low + high


def build_dualbranch_student(lut_dim=33, hf_ch=24, hf_num_down=2):
    return DualBranchStudent(lut_dim, hf_ch, hf_num_down)


if __name__ == "__main__":
    model = DualBranchStudent()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"DualBranchStudent params: {n_params:,}")

    # 分解参数
    lf_params = sum(p.numel() for p in model.low_freq.parameters())
    hf_params = sum(p.numel() for p in model.high_freq.parameters())
    print(f"  LowFreq (LUT): {lf_params:,}")
    print(f"  HighFreq (UNet): {hf_params:,}")

    # 测试
    x = torch.rand(2, 3, 256, 256)
    y = model(x)
    print(f"Input: {x.shape}, Output: {y.shape}")
    print(f"Output range: [{y.min():.3f}, {y.max():.3f}]")

    # 测试梯度
    loss = y.sum()
    loss.backward()
    print("Backward OK")
