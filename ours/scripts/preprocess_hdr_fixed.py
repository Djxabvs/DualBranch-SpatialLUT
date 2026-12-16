"""
HDR+ Dataset Preprocessing Script

Dataset structure:
  bursts/{scene_id}/payload_N*.dng    - Raw burst frames
  results_20171023/{scene_id}/
    - final.jpg                       - LDR ground truth (tone mapped by HDR+)
    - merged.dng                      - HDR ground truth (merged linear DNG)
    - reference_frame.txt             - Reference frame index

This script extracts the ground truth pairs from results/ directory.
"""

import os
import sys
from pathlib import Path
from tqdm import tqdm
import numpy as np
import cv2
import rawpy
import imageio


def extract_ground_truth(input_dir, output_dir, target_size=(512, 512)):
    """
    Extract HDR/LDR ground truth pairs from HDR+ dataset
    
    Args:
        input_dir: Input directory with results/ subfolder
        output_dir: Output directory for processed HDR/LDR images
        target_size: Resize target (H, W), set to None to keep original
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Find results directory
    results_dirs = [
        input_path / "results_20171023",
        input_path / "results_20161014",
    ]
    results_dir = None
    for d in results_dirs:
        if d.exists():
            results_dir = d
            break
    
    if results_dir is None:
        print("ERROR: No results directory found!")
        return False
    
    print(f"Using results directory: {results_dir}")
    
    hdr_output = output_path / "hdr"
    ldr_output = output_path / "ldr"
    hdr_output.mkdir(parents=True, exist_ok=True)
    ldr_output.mkdir(parents=True, exist_ok=True)
    
    # Find all scene directories
    scene_dirs = [d for d in results_dir.iterdir() if d.is_dir()]
    print(f"Found {len(scene_dirs)} scenes")
    
    if len(scene_dirs) == 0:
        print("ERROR: No scenes found!")
        return False
    
    print("Extracting ground truth pairs...")
    success_count = 0
    
    for i, scene_dir in enumerate(tqdm(scene_dirs, desc="Processing")):
        try:
            scene_id = scene_dir.name
            
            # Paths to ground truth files
            final_jpg = scene_dir / "final.jpg"
            merged_dng = scene_dir / "merged.dng"
            
            if not final_jpg.exists() or not merged_dng.exists():
                print(f"\nSkipping {scene_id}: missing files")
                continue
            
            # Read LDR ground truth (final.jpg)
            ldr = cv2.imread(str(final_jpg))
            if ldr is None:
                print(f"\nFailed to read {final_jpg}")
                continue
            
            # Read HDR ground truth (merged.dng)
            with rawpy.imread(str(merged_dng)) as raw:
                # Post-process to get linear HDR
                rgb = raw.postprocess(
                    gamma=(1, 1),          # Linear gamma
                    no_auto_bright=True,   # No auto brightness
                    output_bps=16,         # 16-bit output
                    use_camera_wb=True,    # Use camera white balance
                    bright=1.0             # Brightness multiplier
                )
            
            # Convert to float32 HDR [0, +inf)
            hdr = rgb.astype(np.float32) / 65535.0
            
            # Save HDR as numpy array (most reliable format)
            base_name = f"{i:04d}"
            hdr_path = hdr_output / f"{base_name}.npy"
            np.save(str(hdr_path), hdr)
            
            # Save LDR as PNG (keep original resolution)
            ldr_path = ldr_output / f"{base_name}.png"
            cv2.imwrite(str(ldr_path), ldr)
            
            success_count += 1
            
            # Print sample info for first few images
            if i < 3:
                print(f"\nSample {i} ({scene_id}):")
                print(f"  HDR range: [{hdr.min():.4f}, {hdr.max():.4f}]")
                print(f"  HDR mean: {hdr.mean():.4f}")
                print(f"  LDR range: [{ldr.min()}, {ldr.max()}]")
                print(f"  LDR mean: {ldr.mean():.1f}")
            
        except Exception as e:
            import traceback
            print(f"\nError processing {scene_dir.name}: {e}")
            traceback.print_exc()
            continue
    
    print(f"\n[OK] Extraction complete")
    print(f"  Successfully processed: {success_count}/{len(scene_dirs)}")
    print(f"  HDR images: {len(list(hdr_output.glob('*.npy')))}")
    print(f"  LDR images: {len(list(ldr_output.glob('*.png')))}")
    
    return True


def verify_preprocessing(output_dir):
    """
    Verify preprocessing results
    """
    output_path = Path(output_dir)
    hdr_dir = output_path / "hdr"
    ldr_dir = output_path / "ldr"
    
    print("\n" + "="*60)
    print("Verification")
    print("="*60)
    
    # Check HDR files
    hdr_files = list(hdr_dir.glob("*.npy"))
    print(f"HDR files: {len(hdr_files)}")
    
    if len(hdr_files) > 0:
        sample_hdr = hdr_files[0]
        try:
            hdr = np.load(str(sample_hdr))
            print(f"  Sample HDR shape: {hdr.shape}")
            print(f"  Sample HDR dtype: {hdr.dtype}")
            print(f"  Sample HDR range: [{hdr.min():.4f}, {hdr.max():.4f}]")
        except Exception as e:
            print(f"  ERROR reading HDR: {e}")
    
    # Check LDR files
    ldr_files = list(ldr_dir.glob("*.png"))
    print(f"LDR files: {len(ldr_files)}")
    
    if len(ldr_files) > 0:
        sample_ldr = ldr_files[0]
        ldr = cv2.imread(str(sample_ldr))
        if ldr is not None:
            print(f"  Sample LDR shape: {ldr.shape}")
            print(f"  Sample LDR dtype: {ldr.dtype}")
            print(f"  Sample LDR range: [{ldr.min()}, {ldr.max()}]")
            print(f"  Sample LDR mean: {ldr.mean():.1f}")
        else:
            print("  ERROR: Cannot read LDR file")
    
    print("\n[OK] Verification complete")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess HDR+ Dataset')
    parser.add_argument('--input_dir', type=str, 
                       default='./datasets/HDR+/20171106_subset',
                       help='Input directory with HDR+ dataset')
    parser.add_argument('--output_dir', type=str, 
                       default='./datasets/HDR+',
                       help='Output directory')
    parser.add_argument('--target_size', type=int, nargs=2, 
                       default=[512, 512],
                       help='Target size (H W), set to 0 0 to keep original')
    parser.add_argument('--verify', action='store_true',
                       help='Verify preprocessing results')
    
    args = parser.parse_args()
    
    print("HDR+ Dataset Preprocessing")
    print("="*60)
    
    # Parse target size
    target_size = tuple(args.target_size) if args.target_size[0] > 0 else None
    
    # Extract ground truth
    success = extract_ground_truth(args.input_dir, args.output_dir, target_size)
    
    if success and args.verify:
        verify_preprocessing(args.output_dir)
    
    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == "__main__":
    main()
