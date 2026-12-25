"""
prune_v3.py
===========
Structural Layer Pruning for FourCastNet v3 (`AtmoSphericNeuralOperatorNet`).
Strictly protects the 2 Global SFNO blocks (`blocks.0` and `blocks.5`) and
physically deletes selected Local DISCO blocks (`blocks.1..4`, `blocks.6..9`),
re-indexing the remaining blocks sequentially and updating `num_layers` and
`sfno_block_frequency` so stock NVIDIA Makani loads the pruned model cleanly:
  - Keep-6 (`2G + 4L`): `num_layers=6`, `sfno_block_frequency=3` (default drop `[2, 4, 7, 9]`)
  - Keep-4 (`2G + 2L`): `num_layers=4`, `sfno_block_frequency=2` (default drop `[2, 3, 4, 7, 8, 9]`)
"""

import argparse
import json
import os
from collections import OrderedDict
import torch

from networks.fcn3_loader import _strip_prefix, detect_fcn3_block_layout


PROTECTED_GLOBAL_INDICES = {0, 5}


def prune_fcn3_local_blocks(
    input_ckpt: str,
    output_ckpt: str,
    layers_to_remove: list,
    base_config_path: str,
):
    bad = PROTECTED_GLOBAL_INDICES.intersection(set(layers_to_remove))
    if bad:
        raise ValueError(
            f"Refusing to prune protected Global SFNO block(s): {sorted(bad)}. "
            "Only Local DISCO blocks {1,2,3,4,6,7,8,9} may be pruned."
        )

    checkpoint = torch.load(input_ckpt, map_location="cpu", weights_only=False)
    raw_sd = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))
    state_dict = _strip_prefix(raw_sd)

    total_layers, orig_freq, orig_types = detect_fcn3_block_layout(state_dict)
    kept_indices = [i for i in range(total_layers) if i not in layers_to_remove]
    kept_types = [orig_types[i] for i in kept_indices]

    # Verify periodic global spacing so stock Makani `i % sfno_block_frequency == 0` matches
    new_global_pos = [new_i for new_i, t in enumerate(kept_types) if t == "global"]
    if len(new_global_pos) != 2 or new_global_pos[0] != 0:
        raise ValueError(f"Expected Global SFNO at start of each stage; got positions {new_global_pos}")
    new_sfno_freq = new_global_pos[1] - new_global_pos[0]
    if len(kept_indices) != 2 * new_sfno_freq:
        raise ValueError(
            f"Keep symmetric number of Local blocks per stage for Makani compatibility. "
            f"Got kept_types={kept_types} (stage 1 len={new_sfno_freq}, total={len(kept_indices)})."
        )

    new_state_dict = OrderedDict()
    for new_idx, old_idx in enumerate(kept_indices):
        old_prefix = f"blocks.{old_idx}."
        new_prefix = f"blocks.{new_idx}."
        for k, v in state_dict.items():
            if k.startswith(old_prefix):
                new_state_dict[k.replace(old_prefix, new_prefix, 1)] = v

    # Copy all non-block parameters (atmo/surf/aux encoders, decoders, SHT buffers, water_clamp)
    for k, v in state_dict.items():
        if not k.startswith("blocks."):
            new_state_dict[k] = v

    os.makedirs(os.path.dirname(os.path.abspath(output_ckpt)), exist_ok=True)
    torch.save(
        {
            "model_state": new_state_dict,
            "num_layers": len(kept_indices),
            "sfno_block_frequency": new_sfno_freq,
            "kept_block_indices": kept_indices,
            "removed_block_indices": sorted(layers_to_remove),
            "block_types": kept_types,
        },
        output_ckpt,
    )

    # Save companion config.json with updated `num_layers` & `sfno_block_frequency`
    with open(base_config_path, "r") as f:
        cfg = json.load(f)
    cfg["num_layers"] = len(kept_indices)
    cfg["sfno_block_frequency"] = new_sfno_freq
    out_cfg = os.path.splitext(output_ckpt)[0] + "_config.json"
    with open(out_cfg, "w") as f:
        json.dump(cfg, f, indent=2)

    orig_params = sum(v.numel() for v in state_dict.values()) / 1e6
    new_params = sum(v.numel() for v in new_state_dict.values()) / 1e6
    print(
        f"[Prune v3] {total_layers}L -> {len(kept_indices)}L (sfno_freq: {orig_freq} -> {new_sfno_freq}) | "
        f"Removed: {sorted(layers_to_remove)} | Kept: {kept_indices} ({kept_types}) | "
        f"Params: {orig_params:.2f}M -> {new_params:.2f}M | Saved -> {output_ckpt}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Structural Local DISCO Pruning for FourCastNet v3")
    parser.add_argument("--input-ckpt", default="weights/backbone_v3.tar")
    parser.add_argument("--config", default="weights/config.json")
    parser.add_argument("--out-dir", default="weights/pruned")
    parser.add_argument(
        "--preset",
        choices=["keep6", "keep4", "both", "custom"],
        default="both",
        help="keep6 drops 4 Local blocks (2 per stage); keep4 drops 6 Local blocks (3 per stage).",
    )
    parser.add_argument(
        "--drop-blocks",
        nargs="+",
        type=int,
        default=None,
        help="Custom Local DISCO block indices to drop (used when --preset custom).",
    )
    args = parser.parse_args()

    if args.preset == "custom":
        if not args.drop_blocks:
            raise ValueError("--drop-blocks must be provided when --preset custom")
        out_name = f"pruned_keep{10 - len(args.drop_blocks)}_custom.ckpt"
        prune_fcn3_local_blocks(args.input_ckpt, os.path.join(args.out_dir, out_name), args.drop_blocks, args.config)
    else:
        presets = {
            "keep6": ("pruned_keep6_local_alt.ckpt", [2, 4, 7, 9]),
            "keep4": ("pruned_keep4_local_alt.ckpt", [2, 3, 4, 7, 8, 9]),
        }
        selected = ["keep6", "keep4"] if args.preset == "both" else [args.preset]
        for key in selected:
            fname, drop_list = presets[key]
            prune_fcn3_local_blocks(
                args.input_ckpt,
                os.path.join(args.out_dir, fname),
                drop_list,
                args.config,
            )
