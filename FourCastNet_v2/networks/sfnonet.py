"""
networks/sfnonet.py
===================
Model loader and Pure-FP16 Spectral Upcasting for the official NVIDIA / ECMWF
FourCastNet v2 Small (`fcnv2_sm` / `FourierNeuralOperatorNet` with 12 SFNO blocks).

Architecture Highlights of `fcnv2_sm`:
  - `embed_dim = 256`, `scale_factor = 6`, `num_layers = 12` (`blocks.0` .. `blocks.11`)
  - `blocks[0]` downsamples the 721x1440 equiangular grid to a 120x240 Legendre-Gauss spherical grid
    via `RealSHT` (`trans_down`) + 3-layer complex spectral MLP (`SpectralAttentionS2`) + `InverseRealSHT` (`itrans`).
  - `blocks[1..10]` are 10 uniform intermediate SFNO blocks operating on the 120x240 Legendre-Gauss grid.
  - `blocks[11]` upsamples back from 120x240 to the 721x1440 equiangular grid via `itrans_up`.
  - `enable_spectral_fp32_upcast(model)` wraps every block's `filter_layer` in `SpectralFP32UpcastWrapper`
    so Pure FP16 rollouts execute the Legendre-Gauss SHT and complex spectral weights in `float32`.
"""

import json
import os
from collections import OrderedDict
import torch
import torch.nn as nn

from networks.fourcastnetv2.sfnonet import FourierNeuralOperatorNet


class SpectralFP32UpcastWrapper(nn.Module):
    """
    Wraps `block.filter_layer` (`SpectralFilterLayer` / `SpectralAttentionS2`)
    so that when the parent model is cast to `.half()` (Pure FP16), the Spherical
    Harmonic Transform (`RealSHT` / `InverseRealSHT`) and complex spectral weights
    execute in `float32`, casting the output back to `float16`.
    """
    def __init__(self, spectral_module: nn.Module):
        super().__init__()
        self.spectral_module = spectral_module.float()

    def _apply(self, fn):
        test_out = fn(torch.zeros(1, dtype=torch.float32))
        if test_out.dtype == torch.float16:
            target_device = test_out.device
            fp32_fn = lambda t: t.to(device=target_device, dtype=torch.float32) if (t.is_floating_point() or t.is_complex()) else fn(t)
            self.spectral_module._apply(fp32_fn)
        else:
            super()._apply(fn)
        return self

    def forward(self, x, *args, **kwargs):
        orig_dtype = x.dtype
        with torch.amp.autocast("cuda", enabled=False):
            x_fp32 = x.float()
            out = self.spectral_module(x_fp32, *args, **kwargs)
            if isinstance(out, tuple):
                return tuple(o.to(orig_dtype) if torch.is_tensor(o) else o for o in out)
            return out.to(orig_dtype)


def enable_spectral_fp32_upcast(model: nn.Module) -> nn.Module:
    """
    Traverses `FourierNeuralOperatorNet` and ensures:
      1. The top-level Spherical Harmonic Transform modules (`trans_down`, `itrans_up`,
         `trans`, `itrans`)—whose Legendre-Gauss weights are scaled by `1e5`—remain
         strictly in `float32` (since `1e5` overflows IEEE-754 `float16` max 65,504!).
      2. Each SFNO block's `filter_layer` is wrapped in `SpectralFP32UpcastWrapper`.
    """
    for sht_attr in ("trans_down", "itrans_up", "trans", "itrans"):
        if hasattr(model, sht_attr):
            getattr(model, sht_attr).float()

    wrapped_count = 0
    for block in model.blocks:
        if hasattr(block, "filter_layer") and not isinstance(block.filter_layer, SpectralFP32UpcastWrapper):
            block.filter_layer = SpectralFP32UpcastWrapper(block.filter_layer)
            wrapped_count += 1
        elif hasattr(block, "filter_layer") and isinstance(block.filter_layer, SpectralFP32UpcastWrapper):
            block.filter_layer.spectral_module.float()
            wrapped_count += 1
    print(f"[SFNO-FP16] Enabled FP32 spectral & SHT upcasting on {wrapped_count} SFNO blocks.")
    return model


def load_fcnv2_model(
    ckpt_path: str,
    config_path: str = None,
    override_depth: int = None,
    device: str = "cuda",
    is_teacher: bool = False,
    pure_fp16: bool = False,
    spectral_fp32_upcast: bool = True,
):
    """
    Loads the official 12-layer `fcnv2_sm` checkpoint or any structurally pruned
    variant (e.g., 11-layer, 9-layer [3-layer pruned], or 6-layer [6-layer pruned]).
    """
    clean_sd = None
    detected_layers = override_depth

    if ckpt_path and os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))
        clean_sd = OrderedDict()
        block_indices = set()
        drop_vars = {"module.norm.weight", "module.norm.bias", "norm.weight", "norm.bias", "ged", "module.ged"}
        for k, v in state_dict.items():
            if k in drop_vars:
                continue
            clean_k = k[7:] if k.startswith("module.") else k
            if clean_k in drop_vars:
                continue
            clean_sd[clean_k] = v
            if clean_k.startswith("blocks."):
                parts = clean_k.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    block_indices.add(int(parts[1]))
        if detected_layers is None and block_indices:
            detected_layers = max(block_indices) + 1

    num_layers = detected_layers or 12
    model = FourierNeuralOperatorNet(num_layers=num_layers)

    if clean_sd is not None:
        missing, unexpected = model.load_state_dict(clean_sd, strict=False)
        # Filter out non-parameter SHT buffer keys (`trans_down.weights`, `itrans_up.pct`, etc.)
        real_missing = [k for k in missing if not k.startswith(("trans", "itrans"))]
        print(
            f"[SFNO Loader] Loaded {ckpt_path} (num_layers={len(model.blocks)}, "
            f"missing_params={len(real_missing)}, unexpected_keys={len(unexpected)})"
        )

    if pure_fp16:
        if spectral_fp32_upcast:
            model = enable_spectral_fp32_upcast(model)
        model = model.half()
        if spectral_fp32_upcast:
            model = enable_spectral_fp32_upcast(model)

    model = model.to(device)
    if is_teacher:
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

    return model
