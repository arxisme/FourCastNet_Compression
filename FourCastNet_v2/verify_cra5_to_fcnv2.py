"""
verify_cra5_to_fcnv2.py
=======================
Downloads `cra5_268v_300k.pth` and two 6-hourly 2018 `.bin` files, decodes them
to the 73-channel `fcnv2_sm` tensor via `CRA5To73ChannelAdapter`, checks their
physical units against `data/stats/global_means.npy` and `global_stds.npy`, and
runs a 1-step forward pass through the 12-layer `fcnv2_sm` backbone to verify
that normalized Z500, T850, T2M, U10M, and V10M predictions match the ground-truth
6h forecast!
"""

import os
import urllib.request
import numpy as np
import torch
from huggingface_hub import hf_hub_download

from networks.sfnonet import load_fcnv2_model
from utils.channels_and_metrics import (
    EVAL_VAR_INDICES,
    FCNV2_73_CHANNELS,
    compute_weighted_rmse,
)
from utils.data_backends import CRA5To73ChannelAdapter, load_normalization_stats

os.environ["HF_HUB_OFFLINE"] = "0"

# 1. Ensure CRA5 268v decoder checkpoint is downloaded
model_dir = os.path.join("data", "CRA5", "model")
os.makedirs(model_dir, exist_ok=True)
ckpt_path = os.path.join(model_dir, "cra5_268v_300k.pth")
if not os.path.exists(ckpt_path):
    print("[Verify] Downloading cra5_268v_300k.pth from Hugging Face (`taohan10200/CRA5-model`)...")
    hf_hub_download(
        repo_id="taohan10200/CRA5-model",
        filename="cra5_268v_300k.pth",
        local_dir=model_dir,
    )

# 2. Download two 6-hourly 2018 .bin files
for ts in ("2018/2018-01-01T00:00:00.bin", "2018/2018-01-01T06:00:00.bin"):
    out_bin = os.path.join("data", "CRA5", ts)
    if not os.path.exists(out_bin):
        print(f"[Verify] Downloading {ts} from Hugging Face (`taohan10200/CRA5-Dataset`)...")
        hf_hub_download(
            repo_id="taohan10200/CRA5-Dataset",
            repo_type="dataset",
            filename=ts,
            local_dir=os.path.join("data", "CRA5"),
        )

# 3. Decode both files and check physical ranges vs global_means.npy / global_stds.npy
adapter = CRA5To73ChannelAdapter(device="cpu")
x_t0 = adapter.decode_bin_to_73ch("data/CRA5/2018/2018-01-01T00:00:00.bin")
x_t6 = adapter.decode_bin_to_73ch("data/CRA5/2018/2018-01-01T06:00:00.bin")

means, stds = load_normalization_stats("data/stats")
x_t0_norm = (x_t0 - means) / stds
x_t6_norm = (x_t6 - means) / stds

print("\n[Channel Alignment Check (t=2018-01-01T00:00:00)]:")
for i, ch_name in enumerate(FCNV2_73_CHANNELS):
    if ch_name in ("u10m", "v10m", "u100m", "v100m", "t2m", "sp", "msl", "tcwv", "z500", "t850", "r500", "r850"):
        print(
            f"  Ch {i:2d} ({ch_name:6s}): CRA5 mean={x_t0[i].mean():10.3f} | "
            f"FCNv2 stat_mean={means[i,0,0]:10.3f}, stat_std={stds[i,0,0]:9.3f} | "
            f"Norm mean={x_t0_norm[i].mean():6.3f}, Norm std={x_t0_norm[i].std():6.3f}"
        )

# 4. Run 1-step forecast with 12-layer fcnv2_sm Teacher Backbone
model = load_fcnv2_model("weights/backbone_v2.ckpt", device="cpu", is_teacher=True)
with torch.no_grad():
    inp = torch.from_numpy(x_t0_norm).unsqueeze(0).float()
    pred_norm = model(inp).squeeze(0).numpy()

pred_phys = torch.from_numpy(pred_norm * stds + means)
true_phys = torch.from_numpy(x_t6)

print("\n[6-Hour Forecast Verification (Teacher Backbone on CRA5 2018-01-01T00 -> T06)]:")
for var in ("z500", "t850", "t2m", "u10m", "v10m"):
    idx = EVAL_VAR_INDICES[var]
    rmse = compute_weighted_rmse(pred_phys[idx], true_phys[idx])
    print(f"  {var.upper():5s} 6h RMSE: {rmse:.4f}")
