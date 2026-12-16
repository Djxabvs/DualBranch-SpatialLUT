"""
Visualization Utilities for Tone Mapping Results
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def tensor_to_numpy(tensor):
    """Convert torch tensor to numpy array for visualization"""
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()
    
    # Handle batch dimension
    if tensor.dim() == 4:
        tensor = tensor[0]  # Take first image in batch
    
    # Convert from CHW to HWC
    if tensor.dim() == 3:
        tensor = tensor.permute(1, 2, 0)
    
    return tensor.numpy()


def visualize_results(hdr, ldr_target, ldr_pred, save_path=None, 
                     tone_params=None, structure=None):
    """
    Visualize tone mapping results
    
    Args:
        hdr: (B, 3, H, W) HDR image
        ldr_target: (B, 3, H, W) target LDR
        ldr_pred: (B, 3, H, W) predicted LDR
        save_path: path to save figure
        tone_params: (B, P, H, W) tone curve parameters (optional)
        structure: (B, 3, H, W) MSCN structure (optional)
    """
    # Convert to numpy
    hdr_np = tensor_to_numpy(hdr)
    target_np = tensor_to_numpy(ldr_target)
    pred_np = tensor_to_numpy(ldr_pred)
    
    # Tone map HDR for visualization
    hdr_vis = np.log1p(hdr_np * 1000) / np.log1p(1000)
    hdr_vis = np.clip(hdr_vis, 0, 1)
    
    # Create figure
    num_rows = 2
    num_cols = 3
    
    if tone_params is not None:
        num_rows += 1
    if structure is not None:
        num_rows += 1
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 5 * num_rows))
    if num_rows == 1:
        axes = axes.reshape(1, -1)
    
    # Row 1: Images
    axes[0, 0].imshow(np.clip(hdr_vis, 0, 1))
    axes[0, 0].set_title('HDR (log compressed)')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(np.clip(target_np, 0, 1))
    axes[0, 1].set_title('Target LDR')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(np.clip(pred_np, 0, 1))
    axes[0, 2].set_title('Predicted LDR')
    axes[0, 2].axis('off')
    
    # Row 2: Differences
    diff = np.abs(pred_np - target_np)
    axes[1, 0].imshow(diff.mean(axis=-1), cmap='hot')
    axes[1, 0].set_title(f'Absolute Difference (max={diff.max():.3f})')
    axes[1, 0].axis('off')
    
    # Error map
    error = ((pred_np - target_np) ** 2).mean(axis=-1)
    axes[1, 1].imshow(error, cmap='jet')
    axes[1, 1].set_title(f'Squared Error (mean={error.mean():.4f})')
    axes[1, 1].axis('off')
    
    # Histogram comparison
    axes[1, 2].hist(target_np.flatten(), bins=50, alpha=0.5, label='Target', density=True)
    axes[1, 2].hist(pred_np.flatten(), bins=50, alpha=0.5, label='Predicted', density=True)
    axes[1, 2].set_title('Histogram Comparison')
    axes[1, 2].legend()
    
    # Row 3: Tone parameters (if provided)
    if tone_params is not None:
        params_np = tensor_to_numpy(tone_params)
        
        param_names = ['lum_scale', 'lum_offset', 'gamma', 'sat_scale',
                      'contrast', 'shadows', 'highlights', 'local_boost']
        
        for i, name in enumerate(param_names[:min(len(param_names), 3)]):
            if i < params_np.shape[-1] if params_np.ndim == 3 else i < params_np.shape[0]:
                if params_np.ndim == 3:
                    param_vis = params_np[:, :, i]
                else:
                    param_vis = params_np[i]
                
                axes[2, i].imshow(param_vis, cmap='viridis')
                axes[2, i].set_title(f'{name}')
                axes[2, i].axis('off')
    
    # Row 4: Structure (if provided)
    if structure is not None:
        struct_np = tensor_to_numpy(structure)
        
        axes[-1, 0].imshow(struct_np.mean(axis=-1), cmap='gray')
        axes[-1, 0].set_title('MSCN Structure (mean)')
        axes[-1, 0].axis('off')
        
        axes[-1, 1].imshow(struct_np[:, :, 0], cmap='gray')
        axes[-1, 1].set_title('MSCN Structure (R)')
        axes[-1, 1].axis('off')
        
        axes[-1, 2].hist(struct_np.flatten(), bins=50)
        axes[-1, 2].set_title('Structure Distribution')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_multi_exposure(exposures, save_path=None):
    """
    Visualize multiple exposure brackets
    
    Args:
        exposures: (B, num_exp, C, H, W) or list of (B, C, H, W)
        save_path: path to save figure
    """
    if isinstance(exposures, torch.Tensor):
        exposures = [exposures[:, i] for i in range(exposures.shape[1])]
    
    num_exp = len(exposures)
    fig, axes = plt.subplots(1, num_exp, figsize=(5 * num_exp, 5))
    
    if num_exp == 1:
        axes = [axes]
    
    for i, exp in enumerate(exposures):
        exp_np = tensor_to_numpy(exp)
        axes[i].imshow(np.clip(exp_np, 0, 1))
        axes[i].set_title(f'Exposure {i+1}')
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_training_curves(log_file, save_path=None):
    """
    Plot training curves from log file
    
    Args:
        log_file: path to training log
        save_path: path to save figure
    """
    # Parse log file
    epochs = []
    train_losses = []
    val_psnrs = []
    val_ssims = []
    
    with open(log_file, 'r') as f:
        for line in f:
            if 'Epoch' in line and 'Loss' in line:
                # Parse training loss
                parts = line.split(',')
                for part in parts:
                    if 'Loss' in part:
                        loss = float(part.split(':')[1].strip())
                        train_losses.append(loss)
            elif 'Val PSNR' in line:
                # Parse validation metrics
                psnr = float(line.split('PSNR:')[1].split(',')[0].strip())
                ssim = float(line.split('SSIM:')[1].strip())
                val_psnrs.append(psnr)
                val_ssims.append(ssim)
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].plot(train_losses)
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True)
    
    axes[1].plot(val_psnrs)
    axes[1].set_title('Validation PSNR')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('PSNR (dB)')
    axes[1].grid(True)
    
    axes[2].plot(val_ssims)
    axes[2].set_title('Validation SSIM')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('SSIM')
    axes[2].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


if __name__ == "__main__":
    # Test visualization
    hdr = torch.randn(1, 3, 256, 256) * 10
    target = torch.rand(1, 3, 256, 256)
    pred = torch.rand(1, 3, 256, 256)
    params = torch.randn(1, 8, 64, 64)
    structure = torch.randn(1, 3, 256, 256)
    
    visualize_results(hdr, target, pred, 
                     save_path='test_visualization.png',
                     tone_params=params, 
                     structure=structure)
    
    print("Visualization test completed!")
