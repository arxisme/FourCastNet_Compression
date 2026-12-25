# FourCastNet v2 (`fcnv2_sm` / Spherical FNO, 73 Channels, 12 Blocks)

This directory contains the end-to-end compression, Knowledge Distillation (`KD+AR`), Fine-Tuning (`FT+AR`), and `Spectral-FP32` half-precision pipeline for **FourCastNet v2 Small (`fcnv2_sm`)** (`721 × 1440` global $0.25^\circ$ grid including poles, 73 atmospheric variables across 13 pressure levels, 12 Spherical Fourier Neural Operator blocks).

---

## Directory Organization

```text
FourCastNet_v2/
├── container/
│   └── apptainer_fcnv2.def              # Reproducible container (PyTorch 2.4, torch-harmonics, CRA5, earth2studio)
├── networks/
│   ├── sfnonet.py                       # Model loader + SpectralFP32UpcastWrapper (prevents 1e5 SHT FP16 overflow)
│   └── fourcastnetv2/                   # Official FourierNeuralOperatorNet architecture & spherical harmonic layers
├── utils/
│   ├── channels_and_metrics.py          # Canonical 73-ch ordering, hydrostatic TCWV, latitude-weighted RMSE/ACC, KD loss
│   └── data_backends.py                 # CRA5 (.bin -> cached FP16 .npy), ARCO-ERA5 (.h5), & synthetic backends
├── prepare_data_and_weights.py          # Downloads official NGC fcnv2_sm weights & 5-year 6-hourly CRA5 archive
├── predecode_cra5_cache.py              # Multi-GPU pre-decoder writing normalized FP16 tensors to fast local NVMe
├── verify_cra5_to_fcnv2.py              # 1-step (6h) forecast & channel-alignment sanity check on CRA5
├── find_redundant_v2.py                 # Step 1: RSA cosine similarity across prunable intermediate blocks B1..B10
├── prune_v2.py                          # Step 2: Structural SFNO pruning (protects grid projections B0 & B11)
├── train_ft_kd_v2.py                    # Step 3: Unified 20-epoch 1-Step + 5-epoch 2-Step Autoregressive KD / FT
├── evaluate_and_profile_v2.py           # Step 4: 7-day (168h) 2018 rollout (2D training climatology ACC) & hardware profiler
├── slurm/                               # SLURM batch scripts used for all reported A100 / H100 runs
│   ├── submit_a100_3l_full.sh           # 3-Layer [3, 5, 7] KD+AR
│   ├── submit_a100_3l_ft.sh             # 3-Layer [3, 5, 7] FT+AR + 3L KD vs FT evaluation
│   ├── submit_a100_5l_full.sh           # 5-Layer [2, 4, 6, 8, 9] Phase-1 KD + Raw baseline evaluation
│   ├── submit_a100_5l_ar_and_ft.sh      # 5-Layer [2, 4, 6, 8, 9] Phase-2 KD AR + Full FT+AR + 5L evaluation
│   └── submit_h100_fix2_clim.sh         # Computes 4-year training-only 2D climatology (time_means_eval.npy)
└── results/
    ├── rsa/                             # B1..B10 cosine similarity matrix (.csv, .npy) & heatmap (.png)
    ├── training_logs/                   # Per-epoch loss & validation CSV logs across all 25 epochs (KD & FT)
    ├── precision_study_3l_kd_vs_ft/     # Final 3L [3,5,7] KD+AR vs FT+AR vs Backbone CSV & rollout plots
    ├── precision_study_5l_kd_vs_ft/     # Final 5L [2,4,6,8,9] KD+AR vs FT+AR vs Backbone CSV & rollout plots
    └── precision_study_final_paper/     # Raw zero-shot pruned baselines + combined 3L/5L comparison plots
```

---

## Architectural & Pruning Design

* **Protected Boundary Blocks:** In `fcnv2_sm`, `blocks.0` downsamples the $721 \times 1440$ equiangular grid onto a $120 \times 240$ Legendre–Gauss spherical grid (`trans_down`), and `blocks.11` upsamples back (`itrans_up`). Only the **10 intermediate blocks (`blocks.1`–`blocks.10`)** share the uniform $120 \times 240$ latent grid.
* **RSA-Guided Middle-Plateau Schedules:** RSA (`results/rsa/fcnv2_layer_similarity.csv`) shows lower similarity at the transition boundaries (`B1→B2 = 0.940`, `B9→B10 = 0.909`) and high redundancy across the middle plateau (`B2..B9 = 0.980–0.994`):
  * **3L Pruned (`[3, 5, 7]`):** Depth `9` (**30%** of prunable intermediate blocks removed).
  * **5L Pruned (`[2, 4, 6, 8, 9]`):** Depth `7` (**50%** of prunable intermediate blocks removed — exact structural analog of 6L pruning in FCN v1).
* **`Pure FP16 (Spectral-FP32)` Stability:** `fcnv2_sm`'s Legendre–Gauss SHT quadrature weights are scaled by $10^5$, overflowing IEEE-754 `float16` (`max 65,504`). `SpectralFP32UpcastWrapper` (`networks/sfnonet.py`) keeps SHT buffers and `filter_layer` in `float32` while running spatial encoders/MLPs/decoders in `float16`, achieving `< 0.11%` Day-7 RMSE difference with `0 NaN`s.

---

## Step-by-Step Verification & Reproduction

```bash
# 1. Download official NVIDIA fcnv2_sm weights/stats + 5-year 6-hourly CRA5 archive (2010, 2015, 2017, 2018, 2019)
python prepare_data_and_weights.py --mode cra5 --years 2010 2015 2017 2018 2019

# 2. Verify CRA5 -> 73-channel decoding & 6h teacher forecast
python verify_cra5_to_fcnv2.py

# 3. Run RSA similarity analysis & generate pruned checkpoints (pruned_3_layer_mid.ckpt, pruned_5_layer_mid.ckpt)
python find_redundant_v2.py --ckpt weights/backbone_v2.ckpt --config weights/config.json --output-dir results/rsa
python prune_v2.py --input-ckpt weights/backbone_v2.ckpt --config weights/config.json --out-dir weights/pruned

# 4. Train 20 epochs 1-Step + 5 epochs AR-2Step (identical protocol for --mode kd and --mode ft)
python train_ft_kd_v2.py \
    --mode kd --backend cra5 --data-path data/CRA5 --val-data-path data/CRA5 \
    --teacher-ckpt weights/backbone_v2.ckpt --config weights/config.json \
    --student-ckpts weights/pruned/pruned_5_layer_mid.ckpt \
    --train-years 2010 2015 2017 2019 --val-year 2018 \
    --epochs 20 --ar-epochs 5 --lr 1e-4 --scheduler cosine --alpha 0.85

# 5. Evaluate 7-day (28-step = 168h, 12 seasonal 2018 dates) rollouts & profile FP32 vs Pure-FP16
python evaluate_and_profile_v2.py \
    --backend cra5 --data-path data/CRA5 --stats-dir data/stats --config weights/config.json \
    --clim-years 2010 2015 2017 2019 --clim-stride 8 \
    --models "Backbone:weights/backbone_v2.ckpt" \
             "Pruned_5L_Mid_KD_AR:results/KD_pruned_5_layer_mid_kd_4yr/pruned_5_layer_mid_kd_4yr_ar_final.ckpt" \
    --rollout-steps 28 --num-init-dates 12
```

---

## Summary of Verified v2 Results (2018 Out-of-Sample, Day 7 = `168h`, 2D Climatology ACC)

> **CSV Mapping Note:**
> * Final `3L [3,5,7]` KD+AR vs. FT+AR metrics: `results/precision_study_3l_kd_vs_ft/rollout_metrics_v2.csv`
> * Final `5L [2,4,6,8,9]` KD+AR vs. FT+AR metrics (after Epochs 21–25 AR completed): `results/precision_study_5l_kd_vs_ft/rollout_metrics_v2.csv`
> * Zero-shot `Raw` pruned baselines (`3L Raw`, `5L Raw`) & combined plots: `results/precision_study_final_paper/rollout_metrics_v2.csv` *(note: the `Pruned_5L_Mid_KD_AR` row in `precision_study_final_paper` was recorded at Epoch 20 pre-AR [`Z500 = 726.04`] before Phase-2 AR reduced it to `696.31` in `precision_study_5l_kd_vs_ft`)*.

| Model | Depth | A100 Latency (`FP32` / `Spectral-FP32 FP16`) | Speedup vs. Backbone FP32 | Day-3 `Z500` RMSE / ACC | Day-5 `Z500` RMSE / ACC | Day-7 `Z500` RMSE / ACC | Day-7 `T850` RMSE / ACC | Day-7 `T2M` RMSE / ACC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Backbone (12L)** | 12 | `151.92 ms` | `1.00×` | `170.21` / `0.986` | `344.28` / `0.940` | **`550.32` / `0.843`** | **`2.73 K` / `0.848`** | **`2.21 K` / `0.923`** |
| `3L [3,5,7]` Raw *(Zero-Shot)* | 9 | `124.36` / `120.05 ms` | `1.27×` | `772.06` / `0.695` | `980.19` / `0.501` | `1116.16` / `0.377` | `5.65 K` / `0.461` | `5.95 K` / `0.488` |
| `3L [3,5,7]` FT+AR | 9 | `124.36` / `120.05 ms` | `1.27×` | `236.10` / `0.973` | `474.40` / `0.889` | `700.78` / `0.756` | `3.34 K` / `0.778` | `2.69 K` / `0.890` |
| **`3L [3,5,7]` KD+AR** | **9** | `124.36` / **`120.05 ms`** | **`1.27×` (`-21.0%`)** | **`206.78` / `0.979`** | **`423.15` / `0.907`** | **`667.59` / `0.773`** | **`3.24 K` / `0.788`** | **`2.57 K` / `0.897`** |
| `5L [2,4,6,8,9]` Raw *(Zero-Shot)* | 7 | `105.75` / `101.61 ms` | `1.50×` | `1214.45` / `0.334` | `1421.30` / `0.195` | `1474.22` / `0.154` | `8.13 K` / `0.186` | `11.97 K` / `0.176` |
| `5L [2,4,6,8,9]` FT+AR | 7 | `105.75` / `101.61 ms` | `1.50×` | `248.15` / `0.970` | `477.58` / `0.887` | `710.14` / `0.748` | `3.39 K` / `0.773` | `2.80 K` / `0.875` |
| **`5L [2,4,6,8,9]` KD+AR** | **7** | `105.75` / **`101.61 ms`** | **`1.50×` (`-33.1%`)** | **`229.03` / `0.975`** | **`447.44` / `0.901`** | **`696.31` / `0.762`** | **`3.32 K` / `0.785`** | **`2.67 K` / `0.890`** |
