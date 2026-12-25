"""
verify_backbone_v3.py
=====================
Fast 5-minute GPU sanity gate for FourCastNet v3 (`Backbone_10L`).
Runs 1-step Lat-MSE + a 7-day (28-step) rollout on `2018-01-01T00:00:00.bin`
and prints Day 1, Day 3, Day 5, and Day 7 RMSE for `z500`, `t850`, `t2m`, `u10m`, `v10m`.
MUST pass (Day 7 Z500 RMSE ~ 450-700 m^2/s^2, 1-step Lat-MSE < 0.2) before launching
any multi-day Keep-6 / Keep-4 training job!
"""

import json
import os
from datetime import datetime, timedelta
import torch

from networks.fcn3_loader import load_fcn3_model
from utils.channels_and_metrics_v3 import (
    EVAL_VAR_INDICES,
    EVAL_VARIABLES,
    compute_weighted_rmse,
    latitude_weighted_mse,
)
from utils.data_backends_v3 import ERA5v3Dataset, load_fcn3_normalization_stats
from utils.spherical_aux import (
    SphericalDiffusionNoiseSampler,
    assemble_fcn3_input,
    compute_cos_zenith_angle,
    load_static_aux_channels,
)


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    cfg = json.load(open("weights/config.json"))
    means, stds = load_fcn3_normalization_stats("weights", config_path="weights/config.json")
    means_t = torch.from_numpy(means).to(device)
    stds_t = torch.from_numpy(stds).to(device)

    static_3 = load_static_aux_channels("weights").to(device)
    noise_sampler = SphericalDiffusionNoiseSampler(kT_list=cfg["input_noise"]["kT"], device=str(device))

    ds = ERA5v3Dataset(
        backend="cra5",
        data_paths="data/CRA5",
        years=[2018],
        stats_dir="weights",
        config_path="weights/config.json",
        num_steps=28,
        use_cache=False,
    )
    x0, y_seq, ts_seq = ds[0]
    x0 = x0.to(device)
    y_seq = y_seq.to(device)
    dt0 = datetime.fromisoformat(ts_seq[0])

    model = load_fcn3_model("weights/backbone_v3.tar", "weights/config.json", device=device, is_teacher=True)

    curr = x0.unsqueeze(0)
    print(f"\n=== Backbone_10L 7-Day Verification from {dt0.isoformat()} (device={device}) ===")
    for step in range(1, 29):
        cur_dt = dt0 + timedelta(hours=6 * (step - 1))
        cos_z = compute_cos_zenith_angle(cur_dt, device=str(device))
        gen = torch.Generator(device=device).manual_seed(42 + step)
        noise_8 = noise_sampler.sample(batch_size=1, generator=gen)
        x_in = assemble_fcn3_input(curr, cos_z, noise_8, static_3)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            nxt = model(x_in)
        curr = nxt.float()

        if step == 1:
            mse1 = latitude_weighted_mse(curr, y_seq[0].unsqueeze(0)).item()
            print(f"[Step 1 / 6h] 1-Step Lat-MSE = {mse1:.5f}")

        if step in (4, 12, 20, 28):
            pred_phys = curr.squeeze(0) * stds_t + means_t
            tgt_phys = y_seq[step - 1] * stds_t + means_t
            metrics = {v: compute_weighted_rmse(pred_phys[EVAL_VAR_INDICES[v]], tgt_phys[EVAL_VAR_INDICES[v]]) for v in EVAL_VARIABLES}
            print(
                f"[Day {step//4} / {step*6:3d}h] "
                + " | ".join(f"{v}={metrics[v]:.2f}" for v in EVAL_VARIABLES)
            )


if __name__ == "__main__":
    main()
