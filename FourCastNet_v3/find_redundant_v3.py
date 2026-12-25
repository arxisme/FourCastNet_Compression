"""
find_redundant_v3.py
====================
Layer-wise Representational Similarity Analysis (RSA) for FourCastNet v3.
Hooks all 10 processor blocks (`blocks.0`..`blocks.9`), highlighting the two
protected Global SFNO blocks (`B0`, `B5`) and identifying the most redundant
Local DISCO blocks inside Stage 1 (`B1..B4`) and Stage 2 (`B6..B9`) for
Keep-6 (drop 2 Local per stage) and Keep-4 (drop 3 Local per stage) pruning.
"""

import argparse
import json
import os
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F

from networks.fcn3_loader import load_fcn3_model
from utils.data_backends_v3 import ERA5v3Dataset
from utils.spherical_aux import (
    SphericalDiffusionNoiseSampler,
    assemble_fcn3_input,
    compute_cos_zenith_angle,
    load_static_aux_channels,
)


def run_rsa_v3(
    ckpt_path: str,
    config_path: str,
    backend: str = "cra5",
    data_path: str = "data/CRA5",
    stats_dir: str = "weights",
    output_dir: str = "results/rsa_v3",
    num_samples: int = 4,
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    model = load_fcn3_model(
        ckpt_path=ckpt_path,
        config_path=config_path,
        device=device,
        is_teacher=True,
    )

    static_3 = load_static_aux_channels(stats_dir).to(device)
    kT_list = cfg.get("input_noise", {}).get("kT", None)
    noise_sampler = SphericalDiffusionNoiseSampler(kT_list=kT_list, device=str(device))

    dataset = ERA5v3Dataset(
        backend=backend,
        data_paths=data_path,
        years=[2018],
        stats_dir=stats_dir,
        config_path=config_path,
    )

    num_blocks = len(model.blocks)
    block_labels = [
        f"B{i}({'G' if hasattr(blk, 'global_conv') else 'L'})"
        for i, blk in enumerate(model.blocks)
    ]

    sim_accum = np.zeros((num_blocks, num_blocks), dtype=np.float64)
    used_samples = min(num_samples, len(dataset))

    for s_idx in range(used_samples):
        layer_outputs = []

        def make_hook():
            def hook_fn(module, inp, out):
                t = out[0] if isinstance(out, tuple) else out
                # Subsample spatially by 4x4 so flattening 641x90x180 stays lightweight
                t_sub = t.detach().float()[..., ::4, ::4].flatten(1)
                layer_outputs.append(t_sub)
            return hook_fn

        hooks = [blk.register_forward_hook(make_hook()) for blk in model.blocks]

        sample_x, _, ts_str = dataset[s_idx * max(1, len(dataset) // used_samples)]
        dt = datetime.fromisoformat(ts_str)
        cos_z = compute_cos_zenith_angle(dt, device=str(device))
        gen = torch.Generator(device=device).manual_seed(42 + s_idx)
        noise_8 = noise_sampler.sample(batch_size=1, generator=gen)
        x_in = assemble_fcn3_input(sample_x.unsqueeze(0).to(device), cos_z, noise_8, static_3)

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = model(x_in)

        for h in hooks:
            h.remove()

        for i in range(num_blocks):
            for j in range(num_blocks):
                sim_accum[i, j] += F.cosine_similarity(layer_outputs[i], layer_outputs[j], dim=1).mean().item()

    sim_matrix = sim_accum / used_samples

    # Save Heatmap, .npy, and .csv
    out_img = os.path.join(output_dir, "fcnv3_layer_similarity.png")
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        sim_matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        xticklabels=block_labels,
        yticklabels=block_labels,
    )
    plt.title("FourCastNet v3 (10 Processor Blocks: G=Global SFNO, L=Local DISCO) RSA")
    plt.xlabel("Processor Block")
    plt.ylabel("Processor Block")
    plt.tight_layout()
    plt.savefig(out_img, dpi=150)
    plt.close()

    np.save(os.path.join(output_dir, "fcnv3_layer_similarity.npy"), sim_matrix)
    np.savetxt(os.path.join(output_dir, "fcnv3_layer_similarity.csv"), sim_matrix, delimiter=",", fmt="%.6f")

    print(f"\n[RSA v3] Saved heatmap & matrices to {output_dir}")
    print("\nAdjacent Block Cosine Similarities (Protected Global SFNO: B0, B5):")
    for i in range(num_blocks - 1):
        print(f"  {block_labels[i]} -> {block_labels[i+1]}: {sim_matrix[i, i+1]:.6f}")

    # Recommend top-2 most redundant Local DISCO blocks in each stage for Keep-6
    stage1_locals = [1, 2, 3, 4]
    stage2_locals = [6, 7, 8, 9]
    s1_ranked = sorted(stage1_locals, key=lambda idx: sim_matrix[idx - 1, idx], reverse=True)
    s2_ranked = sorted(stage2_locals, key=lambda idx: sim_matrix[idx - 1, idx], reverse=True)
    print(f"\n[RSA v3] Stage 1 Local redundancy order (highest sim to prev): {s1_ranked}")
    print(f"[RSA v3] Stage 2 Local redundancy order (highest sim to prev): {s2_ranked}")
    print(f"[RSA v3] Suggested Keep-6 drop list (2 per stage): {sorted(s1_ranked[:2] + s2_ranked[:2])}")
    print(f"[RSA v3] Suggested Keep-4 drop list (3 per stage): {sorted(s1_ranked[:3] + s2_ranked[:3])}")
    return sim_matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Representational Similarity Analysis for FourCastNet v3")
    parser.add_argument("--ckpt", default="weights/backbone_v3.tar")
    parser.add_argument("--config", default="weights/config.json")
    parser.add_argument("--backend", choices=["cra5", "synthetic"], default="cra5")
    parser.add_argument("--data-path", default="data/CRA5")
    parser.add_argument("--stats-dir", default="weights")
    parser.add_argument("--output-dir", default="results/rsa_v3")
    parser.add_argument("--num-samples", type=int, default=4)
    args = parser.parse_args()

    run_rsa_v3(
        ckpt_path=args.ckpt,
        config_path=args.config,
        backend=args.backend,
        data_path=args.data_path,
        stats_dir=args.stats_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
    )
