"""
evaluate_and_profile_v3.py
==========================
Hardware profiler and 7-day (28-step = 168h) probabilistic ensemble evaluator
for FourCastNet v3 (Backbone 10L vs. Keep-6 vs. Keep-4).

Outputs:
  - `hardware_profile_v3.csv`: Params (M), latency (ms/step), peak VRAM (GB), speedup.
  - `rollout_metrics_v3.csv`: Per-lead-time Ensemble-Mean RMSE, ACC, Spread, SSR, and CRPS
    for `z500`, `t850`, `t2m`, `u10m`, `v10m` across out-of-sample 2018 initial dates.
"""

import argparse
import json
import os
import time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import torch

from networks.fcn3_loader import load_fcn3_model
from utils.channels_and_metrics_v3 import (
    EVAL_VAR_INDICES,
    EVAL_VARIABLES,
    compute_ensemble_metrics,
)
from utils.data_backends_v3 import ERA5v3Dataset, load_fcn3_normalization_stats
from utils.spherical_aux import (
    SphericalDiffusionNoiseSampler,
    assemble_fcn3_input,
    compute_cos_zenith_angle,
    load_static_aux_channels,
)


def parse_model_spec(spec: str, default_config: str):
    parts = spec.split(":")
    if len(parts) == 2:
        return parts[0], parts[1], default_config
    elif len(parts) >= 3:
        return parts[0], parts[1], ":".join(parts[2:])
    raise ValueError(f"Invalid --models spec `{spec}`. Expected `Label:ckpt_path` or `Label:ckpt_path:config_path`.")


@torch.no_grad()
def profile_model(model, device, amp_dtype, static_3, noise_sampler, warmup=3, iters=10):
    model.eval()
    x_dummy = torch.randn(1, 72, 721, 1440, device=device)
    cos_z = compute_cos_zenith_angle(datetime(2018, 6, 1, 0, 0), device=str(device))
    noise_8 = noise_sampler.sample(batch_size=1)
    x_in = assemble_fcn3_input(x_dummy, cos_z, noise_8, static_3)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            _ = model(x_in)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            _ = model(x_in)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    return {
        "depth": len(model.blocks),
        "params_m": round(params_m, 2),
        "latency_ms": round(elapsed_ms, 2),
        "peak_vram_gb": round(peak_gb, 3),
    }


@torch.no_grad()
def evaluate_ensemble_rollout(
    model,
    dataset,
    means,
    stds,
    clim_2d,
    static_3,
    noise_sampler,
    device,
    amp_dtype,
    rollout_steps: int,
    num_init_dates: int,
    ensemble_size: int,
):
    model.eval()
    means_t = torch.from_numpy(means).to(device)  # (72, 1, 1)
    stds_t = torch.from_numpy(stds).to(device)    # (72, 1, 1)

    total_seqs = len(dataset)
    if total_seqs == 0:
        raise ValueError("Evaluation dataset has 0 valid rollout sequences.")
    init_indices = np.linspace(0, total_seqs - 1, min(num_init_dates, total_seqs), dtype=int)

    # Accumulate metrics per (step, var)
    accum = {
        (step, var): {"rmse": [], "acc": [], "spread": [], "ssr": [], "crps": []}
        for step in range(1, rollout_steps + 1)
        for var in EVAL_VARIABLES
    }

    for date_idx, ds_i in enumerate(init_indices):
        x0_norm, y_seq_norm, ts_seq = dataset[int(ds_i)]
        x0_norm = x0_norm.to(device)          # (72, H, W)
        y_seq_norm = y_seq_norm.to(device)    # (T, 72, H, W)
        dt0 = datetime.fromisoformat(ts_seq[0] if isinstance(ts_seq, (list, tuple)) else ts_seq)

        # Track E ensemble trajectories on CPU/GPU; run sequentially per member to keep VRAM low
        # Store only the 5 evaluated variables across steps for memory efficiency
        ens_store = {
            (step, var): []
            for step in range(1, rollout_steps + 1)
            for var in EVAL_VARIABLES
        }

        for m in range(ensemble_size):
            curr = x0_norm.unsqueeze(0)  # (1, 72, H, W)
            for step in range(1, rollout_steps + 1):
                cur_dt = dt0 + timedelta(hours=6 * (step - 1))
                cos_z = compute_cos_zenith_angle(cur_dt, device=str(device))
                gen = torch.Generator(device=device).manual_seed(100000 * date_idx + 1000 * m + step)
                noise_8 = noise_sampler.sample(batch_size=1, generator=gen)
                x_in = assemble_fcn3_input(curr, cos_z, noise_8, static_3)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    nxt = model(x_in)
                curr = nxt.float()

                pred_phys = curr.squeeze(0) * stds_t + means_t
                for var in EVAL_VARIABLES:
                    v_idx = EVAL_VAR_INDICES[var]
                    ens_store[(step, var)].append(pred_phys[v_idx].cpu())

        # Compute ensemble metrics at each step against ground truth
        for step in range(1, rollout_steps + 1):
            tgt_phys = y_seq_norm[step - 1] * stds_t + means_t
            for var_i, var in enumerate(EVAL_VARIABLES):
                v_idx = EVAL_VAR_INDICES[var]
                ens_var = torch.stack(ens_store[(step, var)], dim=0).to(device)  # (E, H, W)
                c_var = None
                if clim_2d is not None:
                    if clim_2d.shape[0] == len(EVAL_VARIABLES):
                        c_var = clim_2d[var_i].to(device)
                    elif v_idx < clim_2d.shape[0]:
                        c_var = clim_2d[v_idx].to(device)
                m_dict = compute_ensemble_metrics(ens_var, tgt_phys[v_idx], clim_phys=c_var)
                for k in accum[(step, var)]:
                    accum[(step, var)][k].append(m_dict[k])

        print(f"  [Eval] Finished init date {date_idx + 1}/{len(init_indices)} ({dt0.isoformat()})")

    rows = []
    for step in range(1, rollout_steps + 1):
        for var in EVAL_VARIABLES:
            d = accum[(step, var)]
            rows.append(
                {
                    "step": step,
                    "lead_hours": step * 6,
                    "variable": var,
                    "rmse": float(np.nanmean(d["rmse"])),
                    "acc": float(np.nanmean(d["acc"])),
                    "spread": float(np.nanmean(d["spread"])),
                    "ssr": float(np.nanmean(d["ssr"])),
                    "crps": float(np.nanmean(d["crps"])),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate & Profile FourCastNet v3 Models")
    parser.add_argument("--backend", choices=["cra5", "synthetic"], default="cra5")
    parser.add_argument("--data-path", default="data/CRA5")
    parser.add_argument("--stats-dir", default="weights")
    parser.add_argument("--config", default="weights/config.json")
    parser.add_argument("--clim-path", default=None, help="Optional 2D climatology .npy of shape (72, 721, 1440)")
    parser.add_argument("--models", nargs="+", required=True, help="List of `Label:ckpt_path[:config_path]`")
    parser.add_argument("--val-year", type=int, default=2018)
    parser.add_argument("--rollout-steps", type=int, default=28)
    parser.add_argument("--num-init-dates", type=int, default=12)
    parser.add_argument("--ensemble-size", type=int, default=16)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--output-dir", default="results/eval_v3")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    with open(args.config, "r") as f:
        base_cfg = json.load(f)

    means, stds = load_fcn3_normalization_stats(args.stats_dir, config_path=args.config)
    static_3 = load_static_aux_channels(args.stats_dir).to(device)
    kT_list = base_cfg.get("input_noise", {}).get("kT", None)
    noise_sampler = SphericalDiffusionNoiseSampler(kT_list=kT_list, device=str(device))

    clim_2d = None
    clim_candidates = [
        args.clim_path,
        os.path.join(args.stats_dir, "time_means_eval.npy"),
        os.path.join(args.stats_dir, "time_means.npy"),
        os.path.expanduser("~/projects/FourCastNetv2/data/stats/time_means_eval.npy"),
    ]
    for cp in clim_candidates:
        if cp and os.path.exists(cp):
            arr = np.load(cp).astype(np.float32)
            if arr.ndim == 4:
                arr = arr[0]
            clim_2d = torch.from_numpy(arr)
            print(f"[Eval v3] Loaded 2D climatology {tuple(clim_2d.shape)} from {cp}")
            break

    dataset = None
    if not args.profile_only:
        dataset = ERA5v3Dataset(
            backend=args.backend,
            data_paths=args.data_path,
            years=[args.val_year],
            stats_dir=args.stats_dir,
            config_path=args.config,
            num_steps=args.rollout_steps,
        )

    profile_rows = []
    metric_rows = []
    baseline_ms = None

    for spec in args.models:
        label, ckpt_path, cfg_path = parse_model_spec(spec, args.config)
        print(f"\n=== Evaluating & Profiling: {label} ({ckpt_path}) ===")
        model = load_fcn3_model(ckpt_path=ckpt_path, config_path=cfg_path, device=device, is_teacher=True)

        prof = profile_model(model, device, amp_dtype, static_3, noise_sampler)
        if baseline_ms is None:
            baseline_ms = prof["latency_ms"]
        prof["model"] = label
        prof["speedup"] = round(baseline_ms / max(prof["latency_ms"], 1e-6), 3)
        profile_rows.append(prof)
        print(
            f"[Profile] {label} | Depth={prof['depth']} | Params={prof['params_m']}M | "
            f"Latency={prof['latency_ms']} ms/step | Speedup={prof['speedup']}x | PeakVRAM={prof['peak_vram_gb']} GB"
        )

        if not args.profile_only:
            rows = evaluate_ensemble_rollout(
                model=model,
                dataset=dataset,
                means=means,
                stds=stds,
                clim_2d=clim_2d,
                static_3=static_3,
                noise_sampler=noise_sampler,
                device=device,
                amp_dtype=amp_dtype,
                rollout_steps=args.rollout_steps,
                num_init_dates=args.num_init_dates,
                ensemble_size=args.ensemble_size,
            )
            for r in rows:
                r["model"] = label
                metric_rows.append(r)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    prof_df = pd.DataFrame(profile_rows)
    prof_csv = os.path.join(args.output_dir, "hardware_profile_v3.csv")
    prof_df.to_csv(prof_csv, index=False)
    print(f"\n[Saved] Hardware profile -> {prof_csv}")
    print(prof_df.to_string(index=False))

    if metric_rows:
        met_df = pd.DataFrame(metric_rows)
        met_csv = os.path.join(args.output_dir, "rollout_metrics_v3.csv")
        met_df.to_csv(met_csv, index=False)
        print(f"\n[Saved] Ensemble rollout metrics -> {met_csv}")
        day7 = met_df[(met_df["lead_hours"] == 168) & (met_df["variable"].isin(["z500", "t850", "t2m"]))]
        if not day7.empty:
            print("\n=== Day 7 (168h) Summary ===")
            print(day7[["model", "variable", "rmse", "acc", "ssr", "crps"]].to_string(index=False))


if __name__ == "__main__":
    main()
