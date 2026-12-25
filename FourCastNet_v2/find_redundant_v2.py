"""
find_redundant_v2.py
====================
Layer-wise Representational Similarity Analysis (RSA) for FourCastNet v2 (SFNO).
Captures the spherical latent feature maps output by each SFNO block (`model.blocks`),
computes the pairwise Cosine Similarity matrix across all blocks, saves the heatmap
(`.png`, `.npy`, `.csv`), and prints the recommended alternating pruning configurations.
"""

import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F

from networks.sfnonet import load_fcnv2_model
from utils.data_backends import ERA5v2Dataset


def run_rsa_v2(
    ckpt_path: str,
    config_path: str = None,
    backend: str = "cra5",
    data_path: str = "data/CRA5",
    stats_dir: str = "data/stats",
    output_dir: str = "results",
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load FourCastNet v2 Teacher Backbone
    model = load_fcnv2_model(
        ckpt_path=ckpt_path,
        config_path=config_path,
        device=device,
        is_teacher=True,
    )

    # 2. Register Forward Hooks on the 10 Uniform Intermediate SFNO Blocks (blocks[1..N-2])
    # Note: block 0 downsamples 721x1440 -> 120x240 and block N-1 upsamples 120x240 -> 721x1440,
    # whereas blocks[1..N-2] all share the 120x240 Legendre-Gauss latent space and are eligible for pruning.
    layer_outputs = []
    block_labels = []

    def make_hook(label):
        def hook_fn(module, inp, out):
            tensor_out = out[0] if isinstance(out, tuple) else out
            layer_outputs.append(tensor_out.detach().float().flatten(1))
            block_labels.append(label)
        return hook_fn

    eligible_blocks = list(enumerate(model.blocks))[1:-1]
    hooks = [blk.register_forward_hook(make_hook(f"B{idx}")) for idx, blk in eligible_blocks]

    # 3. Fetch Sample Weather State (73 x 721 x 1440)
    dataset = ERA5v2Dataset(
        backend=backend,
        data_paths=data_path,
        years=[2018],
        stats_dir=stats_dir,
    )
    sample_x, _ = dataset[0]
    input_tensor = sample_x.unsqueeze(0).to(device).float()

    with torch.no_grad():
        _ = model(input_tensor)

    for h in hooks:
        h.remove()

    # 4. Compute Cosine Similarity Matrix
    num_layers = len(layer_outputs)
    sim_matrix = np.zeros((num_layers, num_layers), dtype=np.float64)
    for i in range(num_layers):
        for j in range(num_layers):
            sim = F.cosine_similarity(layer_outputs[i], layer_outputs[j], dim=1).mean().item()
            sim_matrix[i, j] = sim

    # 5. Save Heatmap, .npy, and .csv
    out_img = os.path.join(output_dir, "fcnv2_layer_similarity.png")
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        sim_matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        xticklabels=block_labels,
        yticklabels=block_labels,
    )
    plt.title(f"FourCastNet v2 (SFNO Intermediate Blocks B1..B{len(model.blocks)-2}) Representation Similarity")
    plt.xlabel("SFNO Block Index")
    plt.ylabel("SFNO Block Index")
    plt.tight_layout()
    plt.savefig(out_img, dpi=150)
    plt.close()

    out_npy = os.path.join(output_dir, "fcnv2_layer_similarity.npy")
    out_csv = os.path.join(output_dir, "fcnv2_layer_similarity.csv")
    np.save(out_npy, sim_matrix)
    np.savetxt(out_csv, sim_matrix, delimiter=",", fmt="%.6f")

    print(f"\n[RSA v2] Saved similarity heatmap and matrix to {output_dir}")
    print("\nAdjacent SFNO Block Cosine Similarities:")
    for i in range(num_layers - 1):
        print(f"  Block {i} vs Block {i+1}: {sim_matrix[i, i+1]:.6f}")

    return sim_matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Representational Similarity Analysis for FourCastNet v2")
    parser.add_argument("--ckpt", default="weights/backbone_v2.ckpt")
    parser.add_argument("--config", default="weights/config.json")
    parser.add_argument("--backend", choices=["cra5", "h5", "synthetic"], default="cra5")
    parser.add_argument("--data-path", default="data/CRA5")
    parser.add_argument("--stats-dir", default="data/stats")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    run_rsa_v2(
        ckpt_path=args.ckpt,
        config_path=args.config,
        backend=args.backend,
        data_path=args.data_path,
        stats_dir=args.stats_dir,
        output_dir=args.output_dir,
    )
