"""
prune_v2.py
===========
Structural Layer Pruning for FourCastNet v2 (`SphericalFourierNeuralOperatorNet`).
Automatically detects the total number of SFNO blocks in the backbone checkpoint
(e.g., 8 layers in `fcnv2_sm` or 12 layers in larger SFNO configurations), removes
the specified intermediate blocks using an alternating strategy, re-indexes the
remaining `blocks.i` keys sequentially, and writes updated `config.json` files.
"""

import argparse
import json
import os
from collections import OrderedDict
import torch


def detect_total_blocks(state_dict: dict) -> int:
    block_indices = set()
    for k in state_dict.keys():
        clean_k = k[7:] if k.startswith("module.") else k
        if clean_k.startswith("blocks."):
            parts = clean_k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                block_indices.add(int(parts[1]))
    if not block_indices:
        raise ValueError("Could not find any `blocks.<idx>.*` keys in checkpoint state_dict.")
    return max(block_indices) + 1


def prune_fcnv2_layers(input_ckpt: str, output_ckpt: str, layers_to_remove: list, base_config_path: str = None):
    """
    Removes specific SFNO blocks from the checkpoint and re-indexes the remaining blocks.
    """
    checkpoint = torch.load(input_ckpt, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))

    total_original_layers = detect_total_blocks(state_dict)
    new_state_dict = OrderedDict()
    current_new_idx = 0

    print(f"[Prune v2] Original depth: {total_original_layers} blocks | Removing: {layers_to_remove}")

    for i in range(total_original_layers):
        if i in layers_to_remove:
            continue

        old_prefix = f"blocks.{i}."
        new_prefix = f"blocks.{current_new_idx}."

        for key, value in state_dict.items():
            clean_key = key[7:] if key.startswith("module.") else key
            if clean_key.startswith(old_prefix):
                new_key = clean_key.replace(old_prefix, new_prefix, 1)
                new_state_dict[new_key] = value

        current_new_idx += 1

    # Copy non-block weights (encoder, pos_embed, decoder, spherical harmonic buffers)
    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        if not clean_key.startswith("blocks."):
            new_state_dict[clean_key] = value

    os.makedirs(os.path.dirname(os.path.abspath(output_ckpt)), exist_ok=True)
    torch.save({"model_state": new_state_dict, "num_layers": current_new_idx}, output_ckpt)
    print(f"[Prune v2] Saved {current_new_idx}-layer pruned SFNO model -> {output_ckpt}")

    # Save a companion config JSON with updated `num_layers`
    if base_config_path and os.path.exists(base_config_path):
        with open(base_config_path, "r") as f:
            cfg = json.load(f)
        cfg["num_layers"] = current_new_idx
        out_cfg = os.path.splitext(output_ckpt)[0] + "_config.json"
        with open(out_cfg, "w") as f:
            json.dump(cfg, f, indent=2)


def get_default_pruning_configs(total_layers: int) -> dict:
    """
    Returns alternating intermediate layer removal schedules proportional to backbone depth:
      - For 12-layer SFNO: matches FCNv1 paper exactly (1, 3, 6 layers removed -> depths 11, 9, 6).
      - For 8-layer SFNO (`fcnv2_sm` default): 1, 2 (25%), and 4 (50%) layers removed -> depths 7, 6, 4.
    """
    if total_layers == 12:
        return {
            "1_layer": [3],
            "3_layer": [1, 3, 5],
            "3_layer_mid": [3, 5, 7],
            "5_layer_mid": [2, 4, 6, 8, 9],
            "6_layer": [1, 3, 4, 6, 8, 10],
        }
    elif total_layers == 8:
        return {
            "1_layer": [3],            # Depth 7 (12.5% pruned)
            "2_layer": [1, 4],         # Depth 6 (25.0% pruned - equivalent to 3-layer in 12L)
            "4_layer": [1, 3, 5, 6],   # Depth 4 (50.0% pruned - equivalent to 6-layer in 12L)
        }
    else:
        q1 = max(1, total_layers // 4)
        q2 = max(2, total_layers // 2)
        return {
            f"{q1}_layer": list(range(1, min(total_layers - 1, 2 * q1), 2))[:q1],
            f"{q2}_layer": list(range(1, total_layers - 1))[:q2],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Structural Layer Pruning for FourCastNet v2")
    parser.add_argument("--input-ckpt", default="weights/backbone_v2.ckpt")
    parser.add_argument("--config", default="weights/config.json")
    parser.add_argument("--out-dir", default="weights/pruned")
    args = parser.parse_args()

    ckpt = torch.load(args.input_ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
    total_blocks = detect_total_blocks(sd)

    configs = get_default_pruning_configs(total_blocks)
    for name, layers_to_drop in configs.items():
        out_path = os.path.join(args.out_dir, f"pruned_{name}.ckpt")
        prune_fcnv2_layers(args.input_ckpt, out_path, layers_to_drop, base_config_path=args.config)
