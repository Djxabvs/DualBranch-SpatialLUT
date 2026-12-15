# DualBranch-SpatialLUT

**Efficient HDR Tone Mapping via a Spatially-Varying LUT and a High-Frequency Residual Branch**

Official code release for the Neurocomputing paper. This repository contains the **core model, training, and evaluation scripts** needed to reproduce the results of the proposed dual-branch student network for HDR tone mapping.

> 中文摘要：本仓库整理了论文对应的核心代码，包含双分支学生网络 **DualBranch-SpatialLUT**（空间变 LUT 低频分支 + 高频残差分支）、LLF-LUT 标准协议训练脚本、两阶段蒸馏脚本，以及四指标评测脚本。权重与数据集不包含在仓库内，README 给出了下载与准备方式。

---

## Method overview

The proposed student network, `DualBranchSpatialLUT`, has two branches:

1. **Spatial LUT branch (low frequency)** — predicts a spatially-varying per-channel tone LUT grid and applies it to the HDR input to perform the global/regional tone mapping.
2. **High-frequency residual branch** — a lightweight U-Net that predicts a residual to recover local detail lost by the low-frequency mapping.

The final output is the sum of the two branches. The network has ≈ **0.4M parameters** (`lut_dim=33`, `4×5` LUT grid, `hf_ch=24`), making it far lighter than pixel-level diffusion/teacher models.

Training follows a **two-stage distillation** recipe:
- **Stage 1** — distill a teacher (DPRNet-lite, ~212K params) to initialize the student.
- **Stage 2** — fine-tune against ground truth with `L1 + 0.5 * SSIM`.

For the leaderboard-comparable numbers, the model is trained from scratch on the **LLF-LUT HDR+ protocol** (uint8 input, 675/13/247 split).

---

## Repository structure

```
DualBranch-SpatialLUT/
├── ours/
│   ├── models/
│   │   ├── student/
│   │   │   ├── dualbranch_spatial_lut.py        # main model: DualBranchSpatialLUT
│   │   │   ├── dualbranch_student.py            # earlier global-LUT dual-branch student
│   │   │   └── dualbranch_spatial_lut_baked.py  # baked (fast) inference variant
│   │   └── teacher/
│   │       └── ensemble_teacher.py              # DPRNet + Reinhard + Drago ensemble teacher
│   ├── training/
│   │   ├── train_llflut_protocol.py             # main training (LLF-LUT HDR+ protocol)
│   │   ├── train_dualbranch_hh_2stage.py        # two-stage distillation (HDRI Haven 4K)
│   │   └── eval_llflut_protocol.py              # PSNR / SSIM / LPIPS / ΔE evaluation
│   ├── data/
│   │   └── hdr_dataset.py                       # generic HDR-LDR dataset loaders
│   ├── utils/
│   │   ├── metrics.py                           # PSNR / SSIM / NLPD / TMQI helpers
│   │   └── visualization.py                     # tone-mapping visualization helpers
│   └── scripts/
│       ├── download_hdr_plus.py                 # HDR+ download + preprocessing
│       ├── download_datasets.py                 # sample / synthetic / HDR+ / FiveK downloader
│       └── preprocess_hdr_fixed.py              # extract HDR/LDR ground-truth pairs
└── DPRNet-main/
    └── codes/
        └── models/
            └── archs/                            # third-party DPRNet teacher (loading only)
                ├── DPRNet_arch.py
                ├── arch_util.py
                └── CSRNet_arch.py
```

> The `ours/` and `DPRNet-main/` directory names are **intentionally preserved** so the scripts' internal relative-path resolution (`_ROOT`, `_OURS`, `_DPRNET`) keeps working without modifying the original code.

---

## Requirements

```bash
pip install -r requirements.txt
```

Minimal environment: Python 3.9+, PyTorch 2.0+ with CUDA (the DPRNet teacher network hardcodes a CUDA tensor, so **GPU is required** for the two-stage distillation script; the main LLF-LUT training/eval scripts run on CPU or GPU).

---

## Data preparation

### 1. LLF-LUT HDR+ protocol (main experiments)

The main training/eval scripts follow the official **LLF-LUT** HDR+ 480p protocol. Prepare a directory with this layout:

```
HDR+_480p/
├── middle_480p/      # input HDR images (uint8 .png, values /255)
├── output_480p/      # ground-truth LDR images (uint8 .jpg, values /255)
├── train.txt         # 675 image names (no extension)
├── valid.txt         # 13 image names
└── test.txt          # 247 image names
```

These 480p images and the `train/valid/test` split files come from the **LLF-LUT** project. Download the HDR+ burst dataset (for the raw `.dng` files) and follow the LLF-LUT preprocessing to produce the 480p middle/output pairs and split files.

- HDR+ dataset: `gsutil -m cp -r gs://hdrplusdata/20171106_subset ./datasets/HDR+`
- LLF-LUT reference: https://github.com/zhangyongqin/LLF-LUT (data split & preprocessing protocol)

You can also use `scripts/download_hdr_plus.py` and `scripts/preprocess_hdr_fixed.py` to help download and preprocess the raw HDR+ bursts.

### 2. HDRI Haven 4K (two-stage distillation)

The two-stage script expects HDRI Haven 4K pairs:

```
hdrheaven4k/
├── train/input/input/   # uint16 HDR .png (values /65535)
├── train/gt/            # uint8 LDR .png (values /255)
├── test/input/          # uint16 HDR .png
└── test/gt/             # uint8 LDR .png
```

---

## Training

### Main protocol — LLF-LUT HDR+ 480p

```bash
cd ours
python -u training/train_llflut_protocol.py \
    --data_root /path/to/HDR+_480p \
    --epochs 60 \
    --lr 1e-4 \
    --batch_size 8
```

Key options: `--lut_dim 33 --grid_h 4 --grid_w 5 --hf_ch 24`, loss `L1 + 0.5 * SSIM`, Adam with cosine annealing. Checkpoints are written to `--out_dir`.

### Two-stage distillation — HDRI Haven 4K

```bash
cd ours
python -u training/train_dualbranch_hh_2stage.py \
    --train_input /path/to/hdrheaven4k/train/input/input \
    --train_gt    /path/to/hdrheaven4k/train/gt \
    --test_input  /path/to/hdrheaven4k/test/input \
    --test_gt     /path/to/hdrheaven4k/test/gt \
    --teacher_ckpt /path/to/DPRNet_teacher.pth
```

- **Stage 1** distills a DPRNet-lite (212K) teacher into the student.
- **Stage 2** fine-tunes against ground truth with `L1 + 0.5 * SSIM`.

The DPRNet teacher checkpoint is **not included**; download it from the DPRNet project and pass it via `--teacher_ckpt`.

---

## Evaluation

```bash
cd ours
python -u training/eval_llflut_protocol.py \
    --data_root /path/to/HDR+_480p \
    --ckpt /path/to/student_final.pth \
    --split test
```

The script computes the four official LLF-LUT metrics on the 247-image test split (uint8 domain, `data_range=255`):

- **PSNR** — `skimage.metrics.peak_signal_noise_ratio`
- **SSIM** — `skimage.metrics.structural_similarity` (`channel_axis=2`)
- **LPIPS** — `lpips.LPIPS(net='alex')` (input mapped to `[-1, 1]`)
- **ΔE** — `skimage.color.deltaE_ciede76` on `rgb2lab`

Results are saved to `--out_json`.

---

## Pretrained weights

Model weights and datasets are **not stored in this repository**. To reproduce:

- **Student weights** — produced by the training scripts above.
- **DPRNet teacher weights** — download from the DPRNet project (needed only for the two-stage distillation script).

---

## Notes & known limitations

- Several scripts carry **machine-specific default paths** (e.g., `--data_root`, `--train_input`, `--teacher_ckpt`). Always override them with your own paths via the CLI arguments shown above.
- The DPRNet teacher (`DPRNet-main/codes/models/archs/DPRNet_arch.py`) hardcodes a CUDA tensor in `LF_Net.gauss_kernel`, so the two-stage distillation requires a GPU.
- `models/__init__.py` files are intentionally kept **empty** in this release to avoid importing the legacy diffusion-based teacher that is not part of the published method.

---

## Citation

If you use this code, please cite the corresponding Neurocomputing paper.

```bibtex
@article{dualbranch_spatiallut,
  title   = {DualBranch-SpatialLUT: Efficient HDR Tone Mapping via a Spatially-Varying LUT and a High-Frequency Residual Branch},
  author  = {},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Replace with the exact title/authors/DOI of the published paper.}
}
```

---

## License

Our code is released under the **MIT License** (see `LICENSE`). The files under `DPRNet-main/codes/models/archs/` are third-party (DPRNet / Samsung LTM) and retain their original licenses; see the "Third-party notice" in `LICENSE` for details.
