# FourCastNet v3 (`nvidia/fourcastnet3` / Probabilistic SFNO + DISCO, 72 + 12 Channels, 10 Blocks)

This directory extends our structural pruning and distillation pipeline to **FourCastNet v3 (`nvidia/fourcastnet3`)** — NVIDIA's 10-block probabilistic Spherical Neural Operator (`2` Global SFNO blocks + `8` Local DISCO convolution blocks, `72` ERA5 weather channels + `12` dynamic/stochastic/static auxiliary channels).

---

## Directory Organization

```text
FourCastNet_v3/
├── container/
│   └── apptainer_fcnv3.def              # Reproducible container (PyTorch 2.5.1, NVIDIA Makani, torch-harmonics>=0.7.3)
├── networks/
│   └── fcn3_loader.py                   # Instantiates Makani AtmoSphericNeuralOperatorNet for 10L, Keep-6, & Keep-4
├── utils/
│   ├── channels_and_metrics_v3.py       # 72-ch ordering, Paired-Noise KD, fair Spatial & Spectral CRPS, Spread, SSR
│   ├── data_backends_v3.py              # Makani hybrid z-score + minmax water normalizer & CRA5 72-ch loader
│   └── spherical_aux.py                 # Spencer solar zenith (xzen), spherical diffusion noise (xnoise0..7), static aux
├── weights/                             # Official lightweight config & stats (backbone_v3.tar fetched via script)
│   ├── config.json & metadata.json
│   ├── global_means.npy, global_stds.npy, mins.npy, maxs.npy
│   └── orography.nc & land_mask.nc
├── prepare_weights_v3.py                # Downloads official nvidia/fourcastnet3 checkpoint (backbone_v3.tar) from HF
├── predecode_cra5_v3_cache.py           # Optional multi-GPU CRA5 -> 72-ch normalized FP16 cache pre-decoder
├── diag_channels_v3.py                  # Diagnostic verifying CRA5 channel alignment & hybrid water normalization
├── verify_backbone_v3.py                # Fast 7-day Backbone_10L rollout sanity check
├── find_redundant_v3.py                 # Step 1: RSA across Global SFNO (B0, B5) and Local DISCO blocks
├── prune_v3.py                          # Step 2: Protected-Global Local-DISCO pruning (Keep-6 & Keep-4)
├── train_ft_kd_v3.py                    # Step 3: Paired-Noise KD (E=1) + Spatial/Spectral CRPS + 2-Step AR-CRPS
├── evaluate_and_profile_v3.py           # Step 4: 8-member probabilistic ensemble evaluator & H100 profiler
├── slurm/
│   ├── submit_verify_backbone_v3.sh
│   ├── submit_h100_keep6.sh             # Stage 1 (15-ep Paired-Noise KD) + Stage 2 (5-ep MSE AR-2Step)
│   ├── submit_h100_keep6_crps.sh        # Stage 3 (2-ep Spatial+Spectral CRPS E=4 + 2-ep AR-CRPS E=2)
│   ├── submit_h100_keep4.sh             # Follow-up Keep-4 (2G + 2L) Joint KD + AR-CRPS pipeline
│   ├── submit_h100_eval_unified.sh      # Unified 5-model evaluation (Backbone + Keep-6 + Keep-4 with 2D-Climatology ACC)
│   └── submit_a100_keep6.sh             # Dual-A100-40GB 8-bit AdamW variant
└── results/
    ├── rsa_v3/                          # 10x10 Global/Local RSA similarity heatmap
    ├── eval_keep6_full/                 # Backbone_10L vs Keep6_Raw vs Keep6_KD_Best vs Keep6_KD_AR CSVs & plots
    ├── eval_keep6_crps/                 # Backbone_10L vs Keep6_KD_AR vs Keep6_CRPS_1Step vs Keep6_CRPS_AR2 CSVs & plots
    └── eval_keep4_unified/              # Unified 5-model evaluation (Backbone + Keep-6 + Keep-4) with 2D-Climatology ACC & plots
```

---

## Core Scientific & Engineering Design

1. **Protecting Global SFNO Anchors While Pruning Local DISCO (`prune_v3.py`):**
   * FCN v3 alternates **2 Global SFNO blocks (`blocks.0, 5`)** (~93% of parameters, planetary teleconnections) with **8 Local DISCO blocks (`blocks.1..4, 6..9`)** (~75–80% of spatial FLOPs).
   * `prune_v3.py` strictly protects `{0, 5}` and deletes symmetric Local DISCO blocks while updating `num_layers` and `sfno_block_frequency` so stock NVIDIA Makani loads pruned models natively:
     * **Keep-6 (`2G + 4L`):** Drops `[2, 4, 7, 9]` $\to$ `num_layers=6, sfno_block_frequency=3` (**`1.61×` H100 speedup**: `1157.7 ms → 717.0 ms/step`, `-38%` latency).
     * **Keep-4 (`2G + 2L`):** Drops `[2, 3, 4, 7, 8, 9]` $\to$ `num_layers=4, sfno_block_frequency=2` (**`2.32×` H100 speedup**: `1157.7 ms → 498.3 ms/step`, `-57%` latency).
2. **Paired-Noise KD $\to$ 2-Step AR Spatial+Spectral CRPS (`train_ft_kd_v3.py`):**
   * **Paired-Noise KD ($E=1$):** Feeds identical spherical diffusion noise draws $z_n$ into frozen teacher and pruned student ($\alpha = 0.85$), transferring spatial sharpness at $4\times$ lower cost than $E=4$ CRPS.
   * **Probabilistic Calibration (`--ar-crps`):** Polishing with unbiased fair **Spatial CRPS + $0.1 \times$ Spectral CRPS** (`RealSHT`) across 2-step autoregressive rollouts restores ensemble dispersion (`SSR` jumps from `0.35–0.39` under MSE-AR to **`0.621–0.708`**, reaching **93–98%** of `Backbone_10L`'s calibration).

---

## Step-by-Step Verification & Reproduction

### Prerequisites
Install PyTorch $\ge 2.4$, `torch-harmonics>=0.7.3` (compiled with `FORCE_CUDA_EXTENSION=1` for CUDA DISCO kernels), [NVIDIA Makani](https://github.com/NVIDIA/makani), and [CRA5](https://github.com/taohan10200/CRA5) (or build `container/apptainer_fcnv3.def`).

```bash
# 1. Download official nvidia/fourcastnet3 checkpoint (weights/backbone_v3.tar, ~2.84 GB)
python prepare_weights_v3.py --out-dir weights

# 2. Sanity-check 72-channel hybrid normalization & 7-day Backbone_10L forecast on CRA5
python diag_channels_v3.py
python verify_backbone_v3.py

# 3. Run RSA & create structurally pruned Keep-6 / Keep-4 checkpoints
python find_redundant_v3.py --ckpt weights/backbone_v3.tar --config weights/config.json --output-dir results/rsa_v3
python prune_v3.py --input-ckpt weights/backbone_v3.tar --config weights/config.json --out-dir weights/pruned --preset both

# 4a. Stage 1 & 2: 15-epoch Paired-Noise KD (stride=2 -> 2,920 pairs/ep) + 5-epoch AR-2Step
python train_ft_kd_v3.py \
    --mode kd --backend cra5 --no-cache --data-path data/CRA5 --stats-dir weights \
    --teacher-ckpt weights/backbone_v3.tar --config weights/config.json \
    --student-ckpt weights/pruned/pruned_keep6_local_alt.ckpt \
    --student-config weights/pruned/pruned_keep6_local_alt_config.json \
    --train-years 2010 2015 2017 2019 --val-year 2018 --stride 2 \
    --epochs 15 --crps-epochs 0 --ar-epochs 5 --lr 2e-5 --alpha 0.85 \
    --run-name KD_keep6_4yr --output-dir results

# 4b. Stage 3: 2-epoch Spatial+Spectral CRPS (E=4) + 2-epoch 2-Step AR-CRPS (E=2)
python train_ft_kd_v3.py \
    --mode ft --backend cra5 --no-cache --data-path data/CRA5 --stats-dir weights \
    --config weights/config.json \
    --student-ckpt results/KD_keep6_4yr/KD_keep6_4yr_ar_final.ckpt \
    --student-config weights/pruned/pruned_keep6_local_alt_config.json \
    --train-years 2010 2015 2017 2019 --val-year 2018 --stride 2 \
    --epochs 0 --crps-epochs 2 --crps-ensemble-size 4 --spectral-crps-weight 0.1 \
    --ar-epochs 2 --ar-crps --ar-ensemble-size 2 --lr 1e-5 \
    --run-name Keep6_CRPS_Polish --output-dir results

# 5. Evaluate 7-day (28-step = 168h) 8-member ensembles across 8 seasonal 2018 dates & profile H100 latency
python evaluate_and_profile_v3.py \
    --backend cra5 --data-path data/CRA5 --stats-dir weights --config weights/config.json \
    --models "Backbone_10L:weights/backbone_v3.tar:weights/config.json" \
             "Keep6_CRPS_AR2:results/Keep6_CRPS_Polish/Keep6_CRPS_Polish_ar_final.ckpt:weights/pruned/pruned_keep6_local_alt_config.json" \
    --rollout-steps 28 --num-init-dates 8 --ensemble-size 8 --output-dir results/eval_keep6_crps
```

---

## Summary of Verified v3 Results (`E = 8` Members, `8` Seasonal 2018 Init Dates, Day 7 = `168h`)

*(Sources: `results/eval_keep4_unified/rollout_metrics_v3.csv` [unified 5-model run with 2D-climatology ACC], `results/eval_keep6_full/rollout_metrics_v3.csv`, `results/eval_keep6_crps/rollout_metrics_v3.csv`, and `hardware_profile_v3.csv`.)*  
*(Note: `params_m` in `hardware_profile_v3.csv` reports PyTorch `p.numel()` [`380.87M` $\to$ `357.22M` (Keep-6) $\to$ `345.40M` (Keep-4)], where `complex64` spectral weights count 1 complex element = 2 real floats [`~710.9M` real scalars in Backbone].)*

### A. Unified 5-Model Comparison (With 2D-Climatology ACC, `results/eval_keep4_unified/`)

| Model | Blocks | H100 Latency / Speedup | Day-7 `Z500` RMSE / ACC | Day-7 `Z500` CRPS / SSR | Day-7 `T850` RMSE / ACC / SSR | Day-7 `T2M` RMSE / ACC / SSR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Backbone_10L`** | `2G + 8L` | `1157.7 ms` (`1.00×`) | **`516.88` / `0.868`** | **`220.74` / `0.752`** | **`2.52` / `0.873` / `0.760`** | **`2.13` / `0.922` / `0.725`** |
| **`Keep6_CRPS_AR2`** *(Optimal Pareto)* | **`2G + 4L`** | **`717.0 ms` (`1.61×`)** | **`696.50` / `0.760`** | **`312.61` / `0.621`** | **`3.05` / `0.818` / `0.708`** | **`2.58` / `0.887` / `0.708`** |
| `Keep4_Raw` *(Zero-Shot, -75% DISCO)* | `2G + 2L` | `505.8 ms` (`2.29×`) | `2729.79` / `0.028` | `2269.11` / `0.002` | `12.25` / `0.028` / `0.015` | `15.12` / `0.030` / `0.054` |
| `Keep4_KD_Best` *(12-ep 1-Step KD)* | `2G + 2L` | `499.2 ms` (`2.32×`) | `2759.47` / `0.055` | `2441.58` / `0.019` | `13.34` / `0.078` / `0.033` | `17.43` / `0.045` / `0.062` |
| **`Keep4_Joint_AR`** *(+ 4-ep Joint AR-CRPS+KD)* | `2G + 2L` | **`498.3 ms` (`2.32×`)** | **`1198.05` / `0.553`** | **`867.54` / `0.387`** | **`5.92` / `0.545` / `0.432`** | **`6.23` / `0.631` / `0.392`** |

### B. Keep-6 Recovery Stage Progression (`results/eval_keep6_full/` & `results/eval_keep6_crps/`)

| Model Stage | Blocks | H100 Latency / Speedup | Day-7 `Z500` RMSE | Day-7 `Z500` CRPS | Day-7 `Z500` Spread / SSR | Day-7 `T850` RMSE / CRPS / SSR | Day-7 `T2M` RMSE / CRPS / SSR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Backbone_10L`** | `2G + 8L` | `1152.1 ms` (`1.00×`) | **516.9** | **220.7** | `381.0` / **`0.752`** | **2.52** / **1.19** / **`0.760`** | **2.13** / **0.95** / **`0.725`** |
| `Keep6_Raw` *(Zero-Shot)* | `2G + 4L` | `722.3 ms` (`1.60×`) | 2729.7 | 2275.0 | `7.2` / `0.003` | `12.28` / `9.97` / `0.018` | `14.66` / `10.93` / `0.069` |
| `Keep6_KD_Best` *(15-ep 1-Step KD)* | `2G + 4L` | `716.6 ms` (`1.62×`) | 1464.4 | 1232.1 | `154.9` / `0.111` | `6.44` / `5.05` / `0.173` | `6.19` / `4.80` / `0.152` |
| `Keep6_KD_AR` *(+ 5-ep MSE AR-2Step)* | `2G + 4L` | `723.0 ms` (`1.59×`) | 806.6 | 509.3 | `277.9` / `0.345` | `3.68` / `2.26` / `0.388` | `3.05` / `1.69` / `0.366` |
| `Keep6_CRPS_1Step` *(+ 2-ep CRPS E=4)* | `2G + 4L` | `716.3 ms` (`1.61×`) | 843.8 | 559.6 | `367.2` / `0.441` | `3.74` / `2.30` / `0.524` | `3.32` / `1.99` / `0.505` |
| **`Keep6_CRPS_AR2`** *(+ 2-ep AR-CRPS E=2)* | **`2G + 4L`** | **`715.2 ms` (`1.61×`)** | **696.5** | **312.6** | **`427.8` / `0.621`** | **3.05** / **1.50** / **`0.708`** | **2.58** / **1.19** / **`0.708`** |
