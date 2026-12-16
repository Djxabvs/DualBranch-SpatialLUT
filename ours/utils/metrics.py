"""
Evaluation Metrics for Tone Mapping

Includes PSNR, SSIM, NLPD, TMQI and other perceptual metrics
"""

import torch
import torch.nn.functional as F
import numpy as np
from math import log10


def calculate_psnr(pred, target, max_val=1.0):
    """
    Calculate PSNR between prediction and target
    
    Args:
        pred: (B, C, H, W) or (C, H, W)
        target: (B, C, H, W) or (C, H, W)
        max_val: maximum pixel value
    
    Returns:
        psnr: float
    """
    mse = F.mse_loss(pred, target)
    if mse < 1e-10:
        return 100.0
    return 20 * log10(max_val) - 10 * torch.log10(mse).item()


def calculate_ssim(pred, target, window_size=11, max_val=1.0):
    """
    Calculate SSIM between prediction and target
    
    Args:
        pred: (B, C, H, W) or (C, H, W)
        target: (B, C, H, W) or (C, H, W)
        window_size: size of Gaussian window
        max_val: maximum pixel value
    
    Returns:
        ssim: float
    """
    # Constants
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2
    
    # Create Gaussian window
    sigma = 1.5
    gauss = torch.Tensor([
        np.exp(-(x - window_size//2)**2 / (2 * sigma**2))
        for x in range(window_size)
    ])
    gauss = gauss / gauss.sum()
    
    # 2D Gaussian window
    window_2d = gauss.unsqueeze(0) * gauss.unsqueeze(1)
    window = window_2d.unsqueeze(0).unsqueeze(0).to(pred.device)
    window = window.repeat(pred.shape[1], 1, 1, 1)
    
    # Calculate means
    mu1 = F.conv2d(pred, window, padding=window_size//2, groups=pred.shape[1])
    mu2 = F.conv2d(target, window, padding=window_size//2, groups=target.shape[1])
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    # Calculate variances and covariance
    sigma1_sq = F.conv2d(pred**2, window, padding=window_size//2, groups=pred.shape[1]) - mu1_sq
    sigma2_sq = F.conv2d(target**2, window, padding=window_size//2, groups=target.shape[1]) - mu2_sq
    sigma12 = F.conv2d(pred*target, window, padding=window_size//2, groups=pred.shape[1]) - mu1_mu2
    
    # SSIM formula
    ssim_map = ((2*mu1_mu2 + C1) * (2*sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean().item()


def calculate_nlpd(pred, target):
    """
    NLPD (Normalized Laplacian Pyramid Distance)
    Cross-dynamic-range perceptual metric
    
    Args:
        pred: (B, C, H, W)
        target: (B, C, H, W)
    
    Returns:
        nlpd: float
    """
    # Simplified NLPD calculation
    # In practice, use the implementation from DPRNet
    
    # Convert to luminance
    pred_lum = 0.2126*pred[:,0:1] + 0.7152*pred[:,1:2] + 0.0722*pred[:,2:3]
    target_lum = 0.2126*target[:,0:1] + 0.7152*target[:,1:2] + 0.0722*target[:,2:3]
    
    # Laplacian pyramid
    levels = 5
    nlpd = 0
    
    for level in range(levels):
        if level > 0:
            pred_lum = F.avg_pool2d(pred_lum, 2)
            target_lum = F.avg_pool2d(target_lum, 2)
        
        # Laplacian
        pred_smooth = F.avg_pool2d(pred_lum, 3, stride=1, padding=1)
        target_smooth = F.avg_pool2d(target_lum, 3, stride=1, padding=1)
        
        pred_lap = pred_lum - pred_smooth
        target_lap = target_lum - target_smooth
        
        # Normalized distance
        nlpd += F.mse_loss(pred_lap, target_lap).item()
    
    return nlpd / levels


def calculate_tmqi(hdr, ldr):
    """
    TMQI (Tone Mapped image Quality Index)
    Full-reference metric for HDR tone mapping
    
    Args:
        hdr: (B, C, H, W) HDR image
        ldr: (B, C, H, W) LDR image
    
    Returns:
        tmqi: float in [0, 1]
    """
    # Simplified TMQI
    # In practice, use the implementation from DPRNet
    
    # Structural fidelity (multi-scale SSIM)
    ssim_val = calculate_ssim(hdr, ldr)
    
    # Statistical naturalness
    # Simplified: check if LDR histogram matches natural image statistics
    ldr_lum = 0.2126*ldr[:,0:1] + 0.7152*ldr[:,1:2] + 0.0722*ldr[:,2:3]
    
    # Natural image statistics: mean ~ 0.5, std ~ 0.2
    mean_natural = 0.5
    std_natural = 0.2
    
    mean_ldr = ldr_lum.mean().item()
    std_ldr = ldr_lum.std().item()
    
    naturalness = np.exp(-((mean_ldr - mean_natural)**2 / (2 * 0.1**2) + 
                           (std_ldr - std_natural)**2 / (2 * 0.1**2)))
    
    # TMQI = a * S^alpha + (1-a) * N^beta
    a = 0.8012
    alpha = 0.3046
    beta = 0.7088
    
    tmqi = a * (ssim_val ** alpha) + (1 - a) * (naturalness ** beta)
    
    return tmqi


def evaluate_tone_mapping(pred, target, hdr=None):
    """
    Comprehensive evaluation
    
    Args:
        pred: (B, C, H, W) predicted LDR
        target: (B, C, H, W) target LDR
        hdr: (B, C, H, W) original HDR (for TMQI)
    
    Returns:
        dict of metrics
    """
    metrics = {
        'psnr': calculate_psnr(pred, target),
        'ssim': calculate_ssim(pred, target),
        'nlpd': calculate_nlpd(pred, target),
    }
    
    if hdr is not None:
        metrics['tmqi'] = calculate_tmqi(hdr, pred)
    
    return metrics


if __name__ == "__main__":
    # Test
    pred = torch.rand(2, 3, 256, 256)
    target = torch.rand(2, 3, 256, 256)
    hdr = torch.rand(2, 3, 256, 256) * 10
    
    metrics = evaluate_tone_mapping(pred, target, hdr)
    
    print("Metrics Test:")
    for name, value in metrics.items():
        print(f"  {name.upper()}: {value:.4f}")
