"""
networks/fcn3_loader.py
=======================
Loads NVIDIA FourCastNet v3 (`AtmoSphericNeuralOperatorNet` from `makani`) for both:
  - Full 10-block teacher checkpoints (`nvidia/fourcastnet3/training_checkpoints/best_ckpt_mp0.tar`), and
  - Structurally pruned student checkpoints (Keep-6: `num_layers=6, sfno_block_frequency=3`
    or Keep-4: `num_layers=4, sfno_block_frequency=2`).

Supports native gradient checkpointing (`checkpointing_level=3`) so Keep-6/Keep-4 training
fits comfortably on H100 (80-94 GB) and A100-40GB GPUs.
"""

import json
import os
import torch


def _strip_prefix(state_dict: dict) -> dict:
    """Strips DDP `module.` or Makani wrapper `model.` prefixes from checkpoint keys."""
    cleaned = {}
    for k, v in state_dict.items():
        nk = k
        for prefix in ("module.", "model.", "_orig_mod."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        cleaned[nk] = v
    return cleaned


def detect_fcn3_block_layout(state_dict: dict):
    """
    Inspects `blocks.<idx>.*` keys to determine:
      - `num_layers`: total number of processor blocks
      - `block_types`: list of `"global"` or `"local"` per block index
      - `sfno_block_frequency`: spacing between global blocks (5 for full 10L, 3 for Keep-6, 2 for Keep-4)
    """
    cleaned = _strip_prefix(state_dict)
    block_types_map = {}
    for k in cleaned.keys():
        if k.startswith("blocks."):
            parts = k.split(".")
            if len(parts) > 2 and parts[1].isdigit():
                idx = int(parts[1])
                if parts[2] == "global_conv":
                    block_types_map[idx] = "global"
                elif parts[2] == "local_conv":
                    block_types_map[idx] = "local"
                elif idx not in block_types_map:
                    block_types_map[idx] = "local"

    if not block_types_map:
        raise ValueError("No `blocks.<idx>.*` keys found in FCN3 checkpoint.")

    num_layers = max(block_types_map.keys()) + 1
    block_types = [block_types_map.get(i, "local") for i in range(num_layers)]
    global_indices = [i for i, t in enumerate(block_types) if t == "global"]

    if len(global_indices) >= 2:
        sfno_freq = global_indices[1] - global_indices[0]
    elif len(global_indices) == 1 and global_indices[0] == 0:
        sfno_freq = num_layers
    else:
        sfno_freq = 5

    return num_layers, sfno_freq, block_types


def load_fcn3_model(
    ckpt_path: str,
    config_path: str,
    device="cuda",
    is_teacher: bool = False,
    checkpointing_level: int = 0,
    fused_disco: bool = True,
):
    """
    Instantiates `AtmoSphericNeuralOperatorNet` from `makani.models.networks.fourcastnet3`
    matching `config_path` (automatically adapting `num_layers` and `sfno_block_frequency`
    to the checkpoint's pruned layout) and loads weights cleanly.
    """
    from makani.models.networks.fourcastnet3 import AtmoSphericNeuralOperatorNet

    with open(config_path, "r") as f:
        cfg = json.load(f)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
    sd = _strip_prefix(raw_sd)

    num_layers, sfno_freq, block_types = detect_fcn3_block_layout(sd)
    print(
        f"[FCN3 Loader] Loading {os.path.basename(ckpt_path)} | "
        f"num_layers={num_layers}, sfno_freq={sfno_freq}, layout={block_types}"
    )

    model = AtmoSphericNeuralOperatorNet(
        model_grid_type=cfg.get("model_grid_type", "equiangular"),
        sht_grid_type=cfg.get("sht_grid_type", "legendre-gauss"),
        inp_shape=(cfg.get("img_shape_x", 721), cfg.get("img_shape_y", 1440)),
        out_shape=(cfg.get("img_shape_x", 721), cfg.get("img_shape_y", 1440)),
        kernel_shape=tuple(cfg.get("kernel_shape", [3, 3])),
        filter_basis_type=cfg.get("filter_basis_type", "morlet"),
        filter_basis_norm_mode=cfg.get("filter_basis_norm_mode", "mean"),
        scale_factor=cfg.get("scale_factor", 2),
        encoder_mlp=cfg.get("encoder_mlp", False),
        upsample_sht=cfg.get("upsample_sht", False),
        channel_names=cfg["channel_names"],
        aux_channel_names=cfg["aux_channel_names"],
        n_history=cfg.get("n_history", 0),
        atmo_embed_dim=cfg.get("atmo_embed_dim", 45),
        surf_embed_dim=cfg.get("surf_embed_dim", 56),
        aux_embed_dim=cfg.get("aux_embed_dim", 36),
        num_layers=num_layers,
        num_groups=cfg.get("num_groups", 1),
        use_mlp=cfg.get("use_mlp", True),
        mlp_ratio=cfg.get("mlp_ratio", 2.0),
        activation_function=cfg.get("activation_function", "gelu"),
        layer_scale=cfg.get("layer_scale", True),
        normalization_layer=cfg.get("normalization_layer", "none"),
        hard_thresholding_fraction=cfg.get("hard_thresholding_fraction", 1.0),
        sfno_block_frequency=sfno_freq,
        big_skip=cfg.get("big_skip", False),
        clamp_water=cfg.get("clamp_water", True),
        bias=cfg.get("bias", False),
        checkpointing_level=0 if is_teacher else checkpointing_level,
        fused_disco=fused_disco,
        operator_type=cfg.get("operator_type", "complex-degree"),
    )

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"[FCN3 Loader] Missing keys ({len(missing)}): {missing[:5]}")
    if unexpected:
        print(f"[FCN3 Loader] Unexpected keys ({len(unexpected)}): {unexpected[:5]}")

    model = model.to(device)
    if is_teacher:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model
