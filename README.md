# Structural Pruning, Knowledge Distillation & Precision Optimization Across FourCastNet v1, v2, and v3

This repository contains the complete, reproducible implementation and experimental results for **structural block pruning**, **Knowledge Distillation (KD) vs. Fine-Tuning (FT)**, **2-step autoregressive (`AR-2Step`) recovery**, and **spectral-safe half-precision (`Pure FP16` / `BF16`) acceleration** across all three generations of NVIDIA's global neural weather forecasting models:

1. **[`FourCastNet_v1/`](./FourCastNet_v1)** — **FourCastNet v1 (`AFNONet`)**: 12-block 2D Patch Adaptive Fourier Neural Operator (`20` ERA5 channels, $720 \times 1440$ at $0.25^\circ$).
2. **[`FourCastNet_v2/`](./FourCastNet_v2)** — **FourCastNet v2 (`fcnv2_sm` / `SFNO`)**: 12-block Spherical Fourier Neural Operator (`73` ERA5 channels, $721 \times 1440$ at $0.25^\circ$).
3. **[`FourCastNet_v3/`](./FourCastNet_v3)** — **FourCastNet v3 (`nvidia/fourcastnet3`)**: 10-block Probabilistic Hybrid Spherical Neural Operator (`2` Global SFNO + `8` Local DISCO blocks, `72` weather + `12` auxiliary/noise channels, $E=8$ stochastic ensembles).

---

## Repository Layout

Each FourCastNet generation is organized in its own self-contained folder with identical pipeline stages (**RSA Redundancy Analysis $\to$ Structural Block Pruning $\to$ KD / FT + AR-2Step Recovery $\to$ 7-Day Out-of-Sample 2018 Rollout & Hardware Profiling**) and precomputed verification CSVs/plots under `results/`:

```text
.
├── FourCastNet_v1/               # Generation 1: 2D Patch AFNO (20 channels, 12 blocks)
│   ├── config/                   # AFNO.yaml & AFNO_pruned.yaml
│   ├── networks/                 # afnonet.py (FP32) & afnonet1.py (Spectral-FP32 upcast for Pure FP16)
│   ├── utils/                    # Data loaders, YParams, latitude-weighted RMSE & ACC
│   ├── plotting/                 # Figure reproduction scripts (2-year, 4-year, FP32 vs Pure-FP16)
│   ├── ar_2step/                 # 2-Step Autoregressive recovery on CRA5 (37-lvl sp-masked TCWV)
│   ├── logs/                     # Full 20-epoch 4-year KD & FT training/evaluation logs
│   ├── results/                  # Verified CSV tables, hardware profiles, RSA matrices, & figures
│   └── *.py                      # Step-by-step RSA, pruning, FT, KD, & 7-day rollout evaluators
│
├── FourCastNet_v2/               # Generation 2: Spherical FNO (73 channels, 12 blocks)
│   ├── networks/                 # sfnonet.py (SpectralFP32UpcastWrapper) & fourcastnetv2/
│   ├── utils/                    # 73-channel metrics, KD loss, & CRA5 / ARCO-ERA5 data backends
│   ├── container/                # Apptainer definition (PyTorch 2.4 + torch-harmonics + CRA5)
│   ├── slurm/                    # Reproducible Dual-A100 / H100 SLURM job scripts
│   ├── results/                  # RSA matrices, per-epoch training logs, 7-day rollout CSVs, & plots
│   └── *.py                      # Data prefetch, RSA, pruning, 1-step + AR-2Step KD/FT, & evaluator
│
└── FourCastNet_v3/               # Generation 3: Probabilistic SFNO + DISCO (72 + 12 channels, 10 blocks)
    ├── networks/                 # Makani AtmoSphericNeuralOperatorNet loader (10L, Keep-6, Keep-4)
    ├── utils/                    # Hybrid z-score/minmax stats, spherical diffusion noise, fair CRPS/SSR
    ├── weights/                  # Official config.json, normalization stats, & static orography/landmask
    ├── container/                # Apptainer definition (PyTorch 2.5 + NVIDIA Makani + torch-harmonics)
    ├── slurm/                    # H100 / A100 SLURM pipelines (Paired-Noise KD, CRPS, & AR-CRPS)
    ├── results/                  # RSA heatmap, H100 hardware profiles, & 8-member ensemble CSVs/plots
    └── *.py                      # Weight prep, channel diagnostics, RSA, Local-DISCO pruning, KD/CRPS, & eval
```

---

## Experimental Protocol (Unified Across Generations)

* **Temporal Split (Zero Test-Year Leakage):**
  * **4-Year Non-Consecutive Training Set:** `2010, 2015, 2017, 2019` (`6`-hourly ERA5 / CRA5 states; `2015, 2017` used for the 2-year v1 ablation).
  * **Out-of-Sample Test Set:** `2018` (`28` autoregressive 6-hourly steps = **`168 hours` / 7 days**).
* **Evaluation Metrics:**
  * **Deterministic (`v1`, `v2`):** Latitude-weighted **RMSE** ($\cos(\text{lat})$ area weighting) and **Anomaly Correlation Coefficient (ACC)** against 2D per-gridpoint climatology for `Z500` ($\text{m}^2/\text{s}^2$), `T850` ($\text{K}$), `T2M` ($\text{K}$), `U10`, and `V10`.
  * **Probabilistic (`v3`, $E=8$ ensemble):** Latitude-weighted **Ensemble-Mean RMSE**, unbiased fair skill–spread **Spatial CRPS**, **Ensemble Spread**, and **Spread–Skill Ratio ($\text{SSR} = \text{Spread} / \text{RMSE}$)**.

---

## Cross-Generation Summary of Verified Results (2018 Out-of-Sample, Day 7 / `168h`)

| Generation | Architecture | Best Compressed Config | Measured Speedup | Backbone Day-7 `Z500` | Compressed Day-7 `Z500` | Compressed Day-7 `T2M` | Key Takeaway |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **FCN v1** | 2D Patch AFNO (`20 ch`, `12L`) | **3L Pruned (`9L`, `-25%`) + 4yr KD + Pure FP16** | **`4.02×`** *(A100 Pure FP16 vs FP32)* / `1.32×` *(same prec.)* | `690.9` (`ACC 0.759`) | **`717.8`** (`ACC 0.743`) | **`3.42 K`** (`ACC 0.824`) | KD prevents Day 4–7 FT drift (`17.2 K` $\to$ `3.42 K`); hard capacity cliff at 50% pruning (`6L`). |
| **FCN v2** | Spherical SFNO (`73 ch`, `12L`) | **3L (`[3,5,7]`, `9L`) & 5L (`[2,4,6,8,9]`, `7L`) + KD+AR** | **`1.27×`** (`3L`) / **`1.50×`** (`5L`, *A100 Spectral-FP32*) | `550.3` (`ACC 0.843`) | **`667.6`** (`3L`, `ACC 0.773`) / **`696.3`** (`5L`, `ACC 0.762`) | **`2.57 K`** (`3L`) / **`2.67 K`** (`5L`) | Native spherical harmonics survive 50% intermediate block pruning stably; **`5L KD+AR` beats `3L FT+AR` (`700.8`)**. |
| **FCN v3** | Probabilistic SFNO+DISCO (`72+12 ch`, `10L`) | **Keep-6 (`2G + 4L`) + KD + AR-CRPS** *(Keep-4 `2G+2L` at `2.32×` also evaluated)* | **`1.61×`** (`Keep-6`) / **`2.32×`** (`Keep-4`, *H100 BF16*) | `516.9` (`ACC 0.868`, `CRPS 220.7`, `SSR 0.752`) | **`696.5`** (`ACC 0.760`, `CRPS 312.6`, `SSR 0.621`) | **`2.58 K`** (`ACC 0.887`, `CRPS 1.19`, `SSR 0.708`) | Protecting both Global SFNO anchors while pruning 50% of Local DISCO (`Keep-6`) yields `1.61×` H100 speedup with 93–98% of teacher calibration; cutting 75% (`Keep-4`, `2.32×`) hits the Day-7 skill limit (`Z500 = 1198.1`, `ACC 0.553`). |

---

## Quick Verification Guide

* **Inspect Precomputed Results & Regenerate Plots Immediately (No GPU / Multi-TB ERA5 Required):**
  * **v1 CSVs & Plots:** See [`FourCastNet_v1/results/`](./FourCastNet_v1/results) and run `python FourCastNet_v1/plotting/plot_final_4_year.py`.
  * **v2 CSVs, Per-Epoch Logs & Plots:** See [`FourCastNet_v2/results/`](./FourCastNet_v2/results).
  * **v3 Ensemble CSVs & Hardware Profiles:** See [`FourCastNet_v3/results/`](./FourCastNet_v3/results).
* **Full GPU Training & Rollout Reproduction:** Follow the step-by-step instructions in:
  * [`FourCastNet_v1/README.md`](./FourCastNet_v1/README.md)
  * [`FourCastNet_v2/README.md`](./FourCastNet_v2/README.md)
  * [`FourCastNet_v3/README.md`](./FourCastNet_v3/README.md)

## License

Released under the BSD 3-Clause License (see [`LICENSE`](./LICENSE)), consistent with upstream NVIDIA FourCastNet and Makani.
