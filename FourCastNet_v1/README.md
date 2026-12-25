# FourCastNet v1 (`AFNONet`, 20 Channels, 12 Blocks) — Pruning, KD, & Pure-FP16 Pipeline

This directory contains the complete compression and evaluation pipeline for **FourCastNet v1** (`720 × 1440` global $0.25^\circ$ grid, 20 atmospheric variables, 12 AFNO blocks), including an extension for **2-step autoregressive (`AR-2Step`) recovery** on the CRA5 archive (`ar_2step/`).

---

## Directory Organization

```text
FourCastNet_v1/
├── config/
│   ├── AFNO.yaml                        # Standard 20-channel AFNO backbone configuration
│   └── AFNO_pruned.yaml                 # Pruned model configuration template
├── networks/
│   ├── afnonet.py                       # Standard AFNONet (used for FP32 training & evaluation)
│   └── afnonet1.py                      # Modified AFNONet with localized FP32 FFT/spectral upcasting for Pure-FP16 rollouts
├── utils/                               # YParams, data loaders, PeriodicPad2d, & latitude-weighted RMSE/ACC
├── data/stats/                          # Precomputed ERA5 global_means.npy, global_stds.npy, latitude.npy, longitude.npy
├── data_process/                        # Upstream ERA5 HDF5 preparation & normalization scripts
├── find_redundant_arshad.py             # Step 1: Layer-wise Representational Similarity Analysis (RSA)
├── prune_arshad.py                      # Step 2: Structural AFNO block pruning (1L..6L schedules)
├── fine-tune1_arshad.py                 # Step 3a: Post-pruning Fine-Tuning (FT) with latitude-weighted MSE
├── knowledge_distill.py                 # Step 3b: Teacher-Student Knowledge Distillation (KD, alpha = 0.7)
├── evaluate.py                          # Per-epoch validation & CUDA-event latency benchmark helper
├── evaluate_full_pipeline.py            # Step 4a: 7-day (28-step) 2018 rollout evaluator (FP32 & AMP FP16) + hardware profiler
├── evaluate_pure_fp16_pipeline.py       # Step 4b: 7-day (28-step) 2018 rollout evaluator (Pure FP16) + hardware profiler
├── profile_models.py                    # Standalone parameter, latency, & peak VRAM profiler across depths
├── plotting/                            # Figure generation scripts reading from results/
│   ├── plot_final_2_year.py
│   ├── plot_final_4_year.py
│   ├── plot_quantization_comparison.py
│   └── plot_ft_comparison.py
├── ar_2step/                            # 2-Step Autoregressive (AR-2Step) KD/FT extension on CRA5
│   ├── ar_finetune_v1.py                # 2-step AR trainer & evaluator (with 37-level sp-masked hydrostatic TCWV)
│   ├── slurm/                           # Dual-A100 SLURM job scripts for 3L & 6L AR-2Step
│   └── results/                         # Verified 9-model CRA5 2018 rollout CSVs & summary plots
├── logs/                                # Complete raw training & evaluation logs (KD_4y_7alpha_20_epoch.log, fine_tune1_arshad.log, ...)
├── results/
│   ├── rsa/                             # 12x12 cosine similarity matrix (.csv, .npy) & heatmap (.png)
│   ├── final_results/                   # 2_year/ & 4_year/ rollout CSVs, hardware_profile.csv, plots_2y/, plots_4y/
│   └── precision_study/                 # fp32/, fp16/ (AMP), pure_fp16/ rollout CSVs, hardware_profile.csv, plots/
└── upstream_baseline/                   # Original NVIDIA FourCastNet pretraining & inference reference scripts
```

---

## Step-by-Step Verification & Reproduction

### 1. Required External Assets (Excluded from Git due to Size)
Place the official FourCastNet v1 assets (from the [FourCastNet Globus archive](https://github.com/NVlabs/FourCastNet)) at:
* `weights/backbone.ckpt` (`~896 MB` pretrained 12-layer AFNO checkpoint)
* `data/stats/time_means.npy` (`~166 MB` 2D per-gridpoint climatology for ACC)
* `data/out_of_sample/2018.h5` (`~127 GB` held-out 2018 ERA5 test set; 6-hourly `[1460, 20, 721, 1440]`)
* Training HDF5 files (`2010.h5`, `2015.h5`, `2017.h5`, `2019.h5`) if re-running FT or KD from scratch.

### 2. Run Pipeline Stages (from `FourCastNet_v1/`)

```bash
# Step 1: Compute 12x12 AFNO block cosine similarity matrix (RSA)
python find_redundant_arshad.py

# Step 2: Structurally prune AFNO blocks
#   3_layer drops [1, 3, 5] -> Depth 9 (59.62M params)
#   6_layer drops [1, 3, 4, 6, 8, 10] -> Depth 6 (44.55M params)
python prune_arshad.py

# Step 3a / 3b: Recover pruned models via Fine-Tuning or Knowledge Distillation
#   KD uses L_total = alpha * L_KD(student, teacher) + (1 - alpha) * L_GT(student, ERA5) with alpha = 0.7
python fine-tune1_arshad.py
python knowledge_distill.py

# Step 4: Run 7-day (28-step = 168h, stride=2 -> 716 initial conditions) 2018 evaluation & A100 profiling
python evaluate_full_pipeline.py
python evaluate_pure_fp16_pipeline.py

# Step 5: Regenerate comparison plots directly from CSVs (no GPU required)
python plotting/plot_final_4_year.py
python plotting/plot_final_2_year.py
python plotting/plot_ft_comparison.py
```

### 3. Optional 2-Step Autoregressive (`AR-2Step`) Extension (`ar_2step/`)
Runs 5 epochs of 2-step autoregressive KD/FT (`lr=1e-5`, $\alpha=0.85$) using the compressed 5-year CRA5 archive with 37-level surface-pressure-masked hydrostatic `tcwv`:
```bash
cd ar_2step
sbatch slurm/submit_a100_v1_ar_3l.sh
sbatch slurm/submit_a100_v1_ar_6l.sh
```

---

## Summary of Verified v1 Results

### A. Full-Year Lossless `2018.h5` (`716` Initial Conditions, Day 7 / Step 28 = `168h`)
*(Sources: `results/final_results/4_year/fp32/*.csv`, `results/precision_study/pure_fp16/*.csv`, `results/final_results/hardware_profile.csv`)*

| Model Variant | Depth | Params | A100 Latency (`FP32` $\to$ `Pure FP16`) | Peak VRAM (`FP32` $\to$ `Pure FP16`) | Day-7 `Z500` RMSE / ACC (`FP32`) | Day-7 `T850` RMSE / ACC (`FP32`) | Day-7 `T2M` RMSE / ACC (`FP32`) | Day-7 `Z500` RMSE / ACC (`Pure FP16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Backbone** | 12 | 74.69 M | `142.0 ms` $\to$ **`46.7 ms`** | `0.878 GB` $\to$ `0.517 GB` | `690.93` / `0.759` | `3.29 K` / `0.777` | `2.56 K` / `0.879` | `694.53` / `0.759` |
| **3L Pruned (4yr KD)** | **9** | **59.62 M** | `107.5 ms` $\to$ **`35.3 ms`** | `0.821 GB` $\to$ **`0.489 GB`** | **`717.76` / `0.743`** | **`3.44 K` / `0.764`** | **`3.42 K` / `0.824`** | **`720.60` / `0.743`** |
| **3L Pruned (4yr FT)** | 9 | 59.62 M | `107.5 ms` $\to$ `35.4 ms` | `0.820 GB` $\to$ `0.488 GB` | `775.69` / `0.692` | `6.33 K` / `0.534` | `17.20 K` / `0.310` | `775.48` / `0.693` |
| **6L Pruned (4yr KD)** | 6 | 44.55 M | `72.8 ms` $\to$ `24.0 ms` | `0.765 GB` $\to$ `0.461 GB` | `1141.14` / `0.412` | `43.80 K` / `0.073` | `101.69 K` / `0.050` | `1140.67` / `0.412` |
| **6L Pruned (4yr FT)** | 6 | 44.55 M | `72.9 ms` $\to$ `24.0 ms` | `0.764 GB` $\to$ `0.460 GB` | `1062.93` / `0.467` | `35.23 K` / `0.097` | `77.54 K` / `0.068` | `1068.93` / `0.466` |

### B. `AR-2Step` Ablation on CRA5 `2018` (`12` Seasonal Initial Dates, Day 7 = `168h`)
*(Source: `ar_2step/results/eval_v1_ar_all9_fixed/rollout_metrics_v1_ar.csv`)*
* Cross-verifies CRA5 decoding against lossless `2018.h5` within `~1.3%` (`Backbone_12L` Day-7 `Z500 = 682.01 / 0.759`, `3L_KD_1Step = 704.56 / 0.752`).
* Adding `AR-2Step` reduces 50%-pruned `6L` Day-7 `Z500` error by **`-119.1 m²/s²`** (`1151.77 → 1032.63` for KD; `1049.66 → 1000.26` for FT), though 6 flat-FFT AFNO blocks still hit a boundary-layer capacity cliff (`T2M > 80 K`) after ~72h.
