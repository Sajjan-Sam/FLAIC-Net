# FLAIC-Net

Official training and evaluation code for **FLAIC-Net: Lightweight Structure-Aware NIR-to-RGB Colorization for Adverse-Weather Driving**, together with the pretrained checkpoints for IDD-AW and RANUS.

## Repository Structure

```text
flaicnet/
  model.py           FLAICNet architecture, EMA helper, and checkpoint loading
  preprocessing.py   LIME + CLAHE enhancement, Haar detail maps, and input variants
  data.py            paired dataset loader, augmentations, and split handling
  losses.py          three-scale SSIM loss and VGG-based LPIPS loss
  metrics.py         PSNR and three-scale SSIM evaluation metrics
  utils.py           random seeding and learning-rate schedule
train.py             training script for the full model and all ablations
evaluate.py          checkpoint evaluation script
prepare_iddaw.py     organizes paired IDD-AW folders from the official dataset release
scripts/             shell scripts for full models, ablations, and the five-seed study
splits/              IDD-AW pair manifest and RANUS sequence manifest
weights/             pretrained IDD-AW and RANUS checkpoints
```

Run all commands below from the repository root.

## Setup

```bash
conda create -n flaicnet python=3.12
conda activate flaicnet
pip install -r requirements.txt
```

The package versions in `requirements.txt` match our environment (CUDA 11.8). Install the PyTorch build that matches your local CUDA version. On the first run, PyTorch automatically downloads the ImageNet VGG-16 weights used by LPIPS.

Create a `weights/` directory at the repository root and place `flaicnet_iddaw.pth` and `flaicnet_ranus.pth` there. Download both files from the [review release](https://github.com/Sajjan-Sam/FLAIC-Net/releases/tag/review-v1). If you are using the submission archive, the files are already included under `FLAIC-Net/weights/`. Both store the final-epoch (epoch 200) EMA weights reported in the paper. Obtain the datasets separately using the instructions below.

## Datasets and Folder Preparation

### IDD-AW

The official IDD-AW dataset contains **5,000** paired NIR and RGB driving frames across four adverse-weather conditions (fog, rain, low light, and snow), divided into three sequence-disjoint splits:

* **Official training split:** 3,430 pairs across 143 sequences (1,062 rain, 1,033 fog, 684 low light, 651 snow)
* **Official validation split:** 475 pairs across 18 unseen sequences (120 rain, 154 fog, 100 low light, 101 snow)
* **Official test split:** 1,095 pairs (318 rain, 313 fog, 216 low light, 248 snow)

The evaluation protocol uses 3,430 official training pairs, 475 official validation pairs for validation, and 1,095 official test pairs for final testing. The test evaluation requires all 1,095 pairs.

To organize the official IDD-AW download into the folder layout expected by our code, run:

```bash
python prepare_iddaw.py --iddaw_root /path/to/IDD-AW --out /path/to/idd_aw_paired
```

The script copies training and validation pairs listed in `splits/iddaw_pairs.csv` and discovers the official test pairs from the dataset's `test/` directory. It checks that the test split contains 1,095 matched NIR/RGB pairs before copying them into the following layout:

```text
idd_aw_paired/
  trainA/  FOG_101_00000000_nir.png ...   (NIR)
  trainB/  FOG_101_00000000_rgb.png ...   (RGB)
  valA/    ...
  valB/    ...
  testA/   ...
  testB/   ...
```

Files follow the naming format `<CONDITION>_<sequence>_<frame>_{nir,rgb}.png`, and the dataloader matches NIR and RGB pairs by filename.

### RANUS

The manifest `splits/ranus_manifest.csv` expects `NIR/<seq>/xxxx_nir.png` and `RGB/<seq>/xxxx_rgb.png` under your RANUS root folder. It divides the 4,000 paired frames by sequence:

* **Train:** 2,816 frames (35 sequences)
* **Val:** 520 frames (7 sequences, not used during fixed-epoch training)
* **Test:** 664 frames (8 unseen sequences: 35, 37, 39, 41, 45, 46, 47, and 50)

### Environment Variables

All shell scripts read dataset locations from two environment variables (defaulting to `data/idd_aw_paired` and `data/RANUS` inside the repo). Set them using absolute paths:

```bash
export IDDAW=/path/to/idd_aw_paired
export RANUS=/path/to/RANUS
```

## Evaluating the Pretrained Checkpoints

Run the evaluation script for both datasets:

```bash
bash scripts/evaluate_pretrained.sh
```

This saves per-image scores and summary averages in `eval_results/iddaw/` and `eval_results/ranus/`. Both evaluations target the official test splits. The following are the reported reference scores; compare the generated `summary.csv` with these values:

* **IDD-AW:** PSNR `21.258 dB`, SSIM `0.7175`, LPIPS `0.2153`
* **RANUS:** PSNR `19.673 dB`, SSIM `0.5924`, LPIPS `0.346`

The original supplied IDD-AW manifest contains training and validation pairs only, and the earlier evaluation script selected validation. The updated script evaluates the official test split; the supplied files do not include original test-set evaluation logs, so the reference scores on the 1,095 test pairs require verification against those logs or a new evaluation.

To save the generated RGB images, pass `--save_images` when calling `evaluate.py` directly.

### Metric Computation

Both NIR inputs and RGB targets are resized to `256 x 256` using Lanczos interpolation before inference and scoring. Metrics are computed per image and then averaged across the split:

* **PSNR:** Computed on tensors in `[-1, 1]` with peak-to-peak range `2.0`.
* **SSIM:** Three-scale weighted arithmetic mean of SSIM across full, 1/2, and 1/4 resolutions (weights `0.25`, `0.5`, and `1.0`; `11 x 11` Gaussian window, `sigma = 1.5`) evaluated on `[-1, 1]` tensors with `C1 = 0.01^2` and `C2 = 0.03^2`, as implemented in `flaicnet/losses.py`. This differs from standard multiplicative MS-SSIM; the structural training loss is `1 - score`.
* **LPIPS:** Computed using the VGG-16 backbone.

## Training

Use the provided shell scripts to train the full models, ablations, and five-seed repeatability runs:

```bash
bash scripts/train_iddaw.sh                # Full FLAIC-Net on IDD-AW
bash scripts/train_ranus.sh                # Full FLAIC-Net on RANUS
bash scripts/train_component_ablations.sh  # Component ablations (EMA, LIME/CLAHE, Haar)
bash scripts/train_input_ablations.sh      # Input-enrichment variants
bash scripts/train_loss_ablations.sh       # Loss-function combinations
bash scripts/train_haar_seeds.sh           # With vs. without Haar maps (5 seeds each)
```

Each training run saves the following outputs to its run directory:

* `args.json` and `train_log.csv` (configuration and training logs)
* `samples/` (visual preview images saved every 10 epochs)
* `checkpoints/` (saved every 50 epochs, plus `checkpoints/final.pth`)
* Final test evaluation files (`test/per_image.csv` and `test/summary.csv` for both datasets with default settings)

All models train for a fixed 200 epochs, and final scores use the epoch-200 EMA weights directly. For monitoring, the script logs evaluation metrics every 6 epochs and at the final epoch (validation for IDD-AW by default). These logs are not used for early stopping or checkpoint selection. The updated training script evaluates the final IDD-AW checkpoint on the official test split separately.

### Default Training Settings (`train.py`)

| Setting | Value |
| :--- | :--- |
| Input tensor | 8 channels: raw NIR, LIME + CLAHE enhanced NIR, and Haar LH/HL/HH of both |
| Resolution | `256 x 256` (Lanczos resize) |
| Augmentations | Horizontal flip (`p = 0.5`), rotation within `±5°` (`p = 0.5`), random square crop of 85% to 100% resized to `256 x 256` (`p = 0.6`) |
| LIME | `alpha = 0.6`, `gamma = 2.2`, 30 iterations |
| CLAHE | Clip limit `2.5`, `8 x 8` tile grid |
| Architecture | 64 base channels, 2 downsampling stages, 12 residual blocks, PixelShuffle upsampling (16.1 M parameters) |
| Loss | Three-scale SSIM loss + VGG-LPIPS, equal weight (`1.0` each) |
| Optimizer | Adam, `lr = 2e-4`, `betas = (0.5, 0.999)` |
| LR schedule | 10-epoch linear warm-up followed by cosine decay (stepped per epoch) |
| Batch size | 32 (incomplete final batch dropped) |
| Epochs | 200 (fixed) |
| EMA decay | `0.993` |
| Default seed | `42` |

The RANUS model uses the exact same settings with cuDNN disabled (`--disable_cudnn`).

### Ablation Flags

The ablation scripts pass flags to `train.py` to modify the loss, input channels, pre-enhancement, or EMA. During evaluation, `evaluate.py` reads the input configuration automatically from the saved checkpoint.

| CLI Flag | Configuration |
| :--- | :--- |
| `--loss lpips` | LPIPS loss only (no multi-scale SSIM loss) |
| `--loss ms_ssim` | Multi-scale SSIM loss only (no LPIPS loss) |
| `--loss l1+ms_ssim`, `l1+lpips`, `l1+ms_ssim+lpips` | Alternative loss combinations with L1 |
| `--no_ema` | Disable EMA weight averaging |
| `--no_enhancement` | Disable LIME + CLAHE (raw NIR replaces the enhanced channel) |
| `--input nir` | Raw NIR only (1 channel) |
| `--input none` | Raw NIR + enhanced NIR, without Haar maps (2 channels) |
| `--input sobel` | Raw NIR + enhanced NIR + Sobel magnitude (3 channels) |
| `--input laplacian` | Raw NIR + enhanced NIR + absolute Laplacian (3 channels) |
| `--input haar_ll` | Full 8-channel input plus Haar LL bands (10 channels) |
| `--input haar2` | Full 8-channel input plus level-2 Haar detail bands (14 channels) |

## Five-Seed Study and Reproducibility Notes

Seed `42` is used for the main experiments and single-run ablations. For the five-seed Haar repeatability study (`scripts/train_haar_seeds.sh`), both the 8-channel and 2-channel models are trained with seeds `42`, `123`, `777`, `2024`, and `3407`.

Reported five-seed IDD-AW results (mean ± SD):

* **Full FLAIC-Net (8 channels):** PSNR `21.198 ± 0.042 dB`, SSIM `0.7163 ± 0.0010`, LPIPS `0.2157 ± 0.0008`
* **Without Haar maps (2 channels):** PSNR `21.137 ± 0.031 dB`, SSIM `0.7150 ± 0.0008`, LPIPS `0.2170 ± 0.0005`

**Note on minor run-to-run differences:** `set_seed` fixes Python, NumPy, and PyTorch seeds and enables deterministic cuDNN settings, though exact bit-for-bit reproduction can still vary slightly across GPUs, CUDA versions, and PyTorch releases. In addition, the original ablation runs did not draw preview batches or run intermediate evaluation loops, and the original five-seed runs used cached resizing and gradient accumulation. Retrained runs may therefore differ slightly within normal seed variance (\~0.03 to 0.04 dB PSNR). The two released `.pth` checkpoints in `weights/` are the exact single-run final-epoch models evaluated in Tables 2 and 3 of the paper.

## Dataset References

Please follow the official license terms of each dataset when downloading or using the data:

* **IDD-AW:** F. A. Shaik et al., *"IDD-AW: A Benchmark for Safe and Robust Segmentation of Drive Scenes in Unstructured Traffic and Adverse Weather,"* IEEE/CVF WACV, 2024. https://idd.insaan.iiit.ac.in/
* **RANUS:** G. Choe et al., *"RANUS: RGB and NIR Urban Scene Dataset for Deep Scene Parsing,"* IEEE Robotics and Automation Letters, 3(3), 2018.