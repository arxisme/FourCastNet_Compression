"""
evaluate_and_profile_v2.py
==========================
End-to-End 14-Day Autoregressive Rollout Evaluation & Hardware Profiling for FourCastNet v2.

Replicates the exact FCNv1 evaluation and precision study (`evaluate_pure_fp16_pipeline.py`
and `profile_models.py`) on FourCastNet v2:
  1. Hardware Efficiency Profiling:
     - Parameter count (Millions)
     - Inference latency per step (ms) averaged over 30 warmup+timed steps
     - Peak GPU VRAM allocation (GB) in both Standard FP32 and Pure FP16 (with Spectral FP32 Upcasting)
  2. Multi-Step Autoregressive Rollout (up to 28 or 56 steps = 14 days) on Out-of-Sample 2018:
     - Tracks Latitude-Weighted RMSE and ACC for Z500, T850, T2M, U10M, and V10M.
     - Saves publication-ready CSV tables and time-series comparison plots to `./results/`.
"""

import argparse
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from networks.sfnonet import load_fcnv2_model
from utils.channels_and_metrics import (
    EVAL_VAR_INDICES,
    EVAL_VARIABLES,
    compute_weighted_acc,
    compute_weighted_rmse,
)
from utils.data_backends import ERA5v2Dataset, load_normalization_stats


def profile_hardware_v2(ckpt_path: str, config_path: str, model_label: str, pure_fp16: bool, num_runs: int = 30):
    """
    Measures parameter count (M), single-step latency (ms), and peak GPU VRAM (GB).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_fcnv2_model(
        ckpt_path=ckpt_path,
        config_path=config_path,
        device=device,
        is_teacher=True,
        pure_fp16=pure_fp16,
        spectral_fp32_upcast=True,
    )

    param_count_m = sum(p.numel() for p in model.parameters()) / 1e6
    dtype = torch.float16 if pure_fp16 else torch.float32
    dummy_input = torch.randn(1, 73, 721, 1440, device=device, dtype=dtype)

    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy_input)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    else:
        peak_vram_gb = 0.0

    avg_latency_ms = ((time.time() - t0) / num_runs) * 1000.0
    num_blocks = len(model.blocks)

    del model, dummy_input
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "Model": model_label,
        "Depth (Blocks)": num_blocks,
        "Precision": "Pure FP16 (Spectral FP32)" if pure_fp16 else "Standard FP32",
        "Parameters (M)": round(param_count_m, 2),
        "Latency (ms)": round(avg_latency_ms, 2),
        "Peak VRAM (GB)": round(peak_vram_gb, 3),
    }


@torch.no_grad()
def load_or_compute_2d_climatology(stats_dir: str, data_path: str, backend: str, device, clim_years=(2010, 2015, 2017, 2019), stride: int = 8):
    """
    Loads or computes a 2D per-gridpoint climatological mean map (5, 721, 1440) in physical
    units for EVAL_VARIABLES (z500, t850, t2m, u10m, v10m) across multi-year ERA5/CRA5 data.
    This replaces the scalar global_means fallback so ACC matches standard meteorological convention.
    """
    clim_path = os.path.join(stats_dir, "time_means_eval.npy")
    if os.path.exists(clim_path):
        clim = np.load(clim_path).astype(np.float32)
        if clim.shape[0] == len(EVAL_VARIABLES) and clim.ndim == 3:
            print(f"[ACC Climatology] Loaded 2D per-gridpoint climatology from {clim_path} {clim.shape}")
            return torch.from_numpy(clim).to(device).float()

    print(f"[ACC Climatology] Computing 2D per-gridpoint climatology across years {list(clim_years)} (stride={stride})...")
    clim_ds = ERA5v2Dataset(
        backend=backend,
        data_paths=data_path,
        years=list(clim_years),
        stats_dir=stats_dir,
        stride=stride,
    )
    means, stds = load_normalization_stats(stats_dir)
    eval_idxs = [EVAL_VAR_INDICES[v] for v in EVAL_VARIABLES]
    means_eval = means[eval_idxs]  # (5, 1, 1)
    stds_eval = stds[eval_idxs]    # (5, 1, 1)

    acc_sum = None
    count = 0
    for i in range(len(clim_ds)):
        x_norm, _ = clim_ds[i]
        x_eval_phys = x_norm[eval_idxs].numpy().astype(np.float32) * stds_eval + means_eval
        if acc_sum is None:
            acc_sum = x_eval_phys.astype(np.float64)
        else:
            acc_sum += x_eval_phys
        count += 1
        if count % 100 == 0 or count == len(clim_ds):
            print(f"  [ACC Climatology] Accumulated {count}/{len(clim_ds)} states...", flush=True)

    clim_2d = (acc_sum / max(1, count)).astype(np.float32)
    os.makedirs(stats_dir, exist_ok=True)
    np.save(clim_path, clim_2d)
    print(f"[ACC Climatology] Saved 2D climatology ({clim_2d.nbytes / 1e6:.1f} MB) -> {clim_path}")
    return torch.from_numpy(clim_2d).to(device).float()


@torch.no_grad()
def evaluate_autoregressive_rollout(
    ckpt_path: str,
    config_path: str,
    model_label: str,
    dataset: ERA5v2Dataset,
    stats_dir: str,
    rollout_steps: int = 28,
    num_init_dates: int = 12,
    pure_fp16: bool = False,
    clim_2d: torch.Tensor = None,
):
    """
    Runs autoregressive multi-step rollouts on out-of-sample 2018 data and records
    step-by-step RMSE and ACC for Z500, T850, T2M, U10M, and V10M.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_fcnv2_model(
        ckpt_path=ckpt_path,
        config_path=config_path,
        device=device,
        is_teacher=True,
        pure_fp16=pure_fp16,
        spectral_fp32_upcast=True,
    )
    dtype = torch.float16 if pure_fp16 else torch.float32

    means, stds = load_normalization_stats(stats_dir)
    means_t = torch.from_numpy(means).to(device).float()
    stds_t = torch.from_numpy(stds).to(device).float()

    max_start = len(dataset) - rollout_steps - 1
    if max_start <= 0:
        rollout_steps = max(1, len(dataset) - 1)
        init_indices = [0]
    else:
        init_indices = np.linspace(0, max_start, num=min(num_init_dates, max_start + 1), dtype=int)

    records = []
    for step in range(1, rollout_steps + 1):
        records.append({
            "step": step,
            "lead_hours": step * 6,
            **{f"{v}_rmse": [] for v in EVAL_VARIABLES},
            **{f"{v}_acc": [] for v in EVAL_VARIABLES},
        })

    for start_idx in init_indices:
        x_init, _ = dataset[start_idx]
        curr_state = x_init.unsqueeze(0).to(device, dtype=dtype)

        for step_idx in range(rollout_steps):
            pred_state = model(curr_state)
            curr_state = pred_state

            # Ground truth at t + step_idx + 1
            _, true_state = dataset[start_idx + step_idx]
            true_state = true_state.unsqueeze(0).to(device).float()

            pred_phys = pred_state.float() * stds_t + means_t
            true_phys = true_state * stds_t + means_t

            for var_i, var_name in enumerate(EVAL_VARIABLES):
                ch_idx = EVAL_VAR_INDICES[var_name]
                # Use 2D per-gridpoint climatology map (H, W) when available
                clim_phys = clim_2d[var_i] if clim_2d is not None else means_t[ch_idx]
                rmse_val = compute_weighted_rmse(pred_phys[:, ch_idx], true_phys[:, ch_idx])
                acc_val = compute_weighted_acc(pred_phys[:, ch_idx], true_phys[:, ch_idx], clim_phys)
                records[step_idx][f"{var_name}_rmse"].append(rmse_val)
                records[step_idx][f"{var_name}_acc"].append(acc_val)

    summary_rows = []
    for rec in records:
        row = {
            "Model": model_label,
            "Precision": "Pure_FP16" if pure_fp16 else "FP32",
            "Step": rec["step"],
            "Lead_Hours": rec["lead_hours"],
        }
        for var_name in EVAL_VARIABLES:
            row[f"{var_name}_RMSE"] = float(np.mean(rec[f"{var_name}_rmse"]))
            row[f"{var_name}_ACC"] = float(np.mean(rec[f"{var_name}_acc"]))
        summary_rows.append(row)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return pd.DataFrame(summary_rows)


def plot_rollout_comparisons(df_all: pd.DataFrame, output_dir: str):
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    for var_name in EVAL_VARIABLES:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
        sns.lineplot(
            data=df_all, x="Lead_Hours", y=f"{var_name}_RMSE",
            hue="Model", style="Precision", markers=True, ax=axes[0]
        )
        axes[0].set_title(f"FourCastNet v2: {var_name.upper()} Latitude-Weighted RMSE")
        axes[0].set_xlabel("Forecast Lead Time (Hours)")
        axes[0].set_ylabel("RMSE")

        sns.lineplot(
            data=df_all, x="Lead_Hours", y=f"{var_name}_ACC",
            hue="Model", style="Precision", markers=True, ax=axes[1]
        )
        axes[1].set_title(f"FourCastNet v2: {var_name.upper()} Anomaly Correlation Coefficient (ACC)")
        axes[1].set_xlabel("Forecast Lead Time (Hours)")
        axes[1].set_ylabel("ACC")

        plt.tight_layout()
        fig.savefig(os.path.join(plots_dir, f"fcnv2_{var_name}_rollout.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate and Profile FourCastNet v2 Models")
    parser.add_argument("--backend", choices=["cra5", "h5", "synthetic"], default="cra5")
    parser.add_argument("--data-path", default="data/CRA5")
    parser.add_argument("--stats-dir", default="data/stats")
    parser.add_argument("--config", default="weights/config.json")
    parser.add_argument("--models", nargs="+", default=[
        "Backbone:weights/backbone_v2.ckpt",
    ], help="List of Label:CheckpointPath pairs")
    parser.add_argument("--rollout-steps", type=int, default=28)
    parser.add_argument("--num-init-dates", type=int, default=12)
    parser.add_argument("--clim-years", nargs="+", type=int, default=[2010, 2015, 2017, 2019])
    parser.add_argument("--clim-stride", type=int, default=8, help="Stride in 6h steps for 2D climatology (8 = every 48h)")
    parser.add_argument("--output-dir", default="results/precision_study")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clim_2d = None
    if args.backend != "synthetic":
        clim_2d = load_or_compute_2d_climatology(
            stats_dir=args.stats_dir,
            data_path=args.data_path,
            backend=args.backend,
            device=device,
            clim_years=args.clim_years,
            stride=args.clim_stride,
        )

    dataset = ERA5v2Dataset(
        backend=args.backend,
        data_paths=args.data_path,
        years=[2018],
        stats_dir=args.stats_dir,
        stride=1,
    )

    hw_rows = []
    rollout_dfs = []

    for item in args.models:
        label, ckpt_path = item.split(":", 1) if ":" in item else (os.path.basename(item), item)
        for pure_fp16 in (False, True):
            prec_tag = "Pure FP16" if pure_fp16 else "FP32"
            print(f"[Eval v2] Profiling & Evaluating {label} ({prec_tag})...")
            hw_rows.append(profile_hardware_v2(ckpt_path, args.config, label, pure_fp16=pure_fp16))
            df_ro = evaluate_autoregressive_rollout(
                ckpt_path=ckpt_path,
                config_path=args.config,
                model_label=label,
                dataset=dataset,
                stats_dir=args.stats_dir,
                rollout_steps=args.rollout_steps,
                num_init_dates=args.num_init_dates,
                pure_fp16=pure_fp16,
                clim_2d=clim_2d,
            )
            rollout_dfs.append(df_ro)

    df_hw = pd.DataFrame(hw_rows)
    hw_csv = os.path.join(args.output_dir, "hardware_profile_v2.csv")
    df_hw.to_csv(hw_csv, index=False)
    print("\n=== FourCastNet v2 Hardware Profile ===")
    print(df_hw.to_string(index=False))

    if rollout_dfs:
        df_all = pd.concat(rollout_dfs, ignore_index=True)
        ro_csv = os.path.join(args.output_dir, "rollout_metrics_v2.csv")
        df_all.to_csv(ro_csv, index=False)
        plot_rollout_comparisons(df_all, args.output_dir)
        print(f"\n[Eval v2] Saved rollout metrics and plots to {args.output_dir}")
