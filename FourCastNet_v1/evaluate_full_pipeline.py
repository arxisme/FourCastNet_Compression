"""
evaluate_full_pipeline.py
=========================
Evaluates Backbone + all 4-Year KD models in two precision modes:
  - FP32: Full precision, model weights and activations in float32
  - FP16: Half precision via torch.autocast (weights stay FP32, compute in FP16)

Both run on GPU. Existing FP16 CSVs from arshad_kd_4_year are reused.

Outputs:
  results/precision_study/fp32/results_<model>.csv
  results/precision_study/fp16/results_<model>.csv
  results/precision_study/hardware_profile.csv
"""
import os
import time
import shutil
from collections import OrderedDict

import h5py
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from networks.afnonet1 import AFNONet
from utils.YParams import YParams


# ──────────────────────────── CONFIG ────────────────────────────────────────

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "data", "out_of_sample", "2018.h5")
STATS_ROOT  = os.path.join(BASE_DIR, "data", "stats")
RESULTS_DIR = os.path.join(BASE_DIR, "results", "precision_study")
BATCH_SIZE    = 4
STRIDE        = 2
ROLLOUT_STEPS = 28
PROFILE_RUNS  = 30

MODELS = {
    "backbone": os.path.join(BASE_DIR, "weights", "backbone.ckpt"),
    "pruned_1_layer_kd_epoch_20": os.path.join(
        BASE_DIR, "weights", "arshad", "KD_4y_7alpha_20_epoch",
        "pruned_1_layer_kd", "pruned_1_layer_kd_epoch_20.ckpt"),
    "pruned_3_layer_kd_epoch_20": os.path.join(
        BASE_DIR, "weights", "arshad", "KD_4y_7alpha_20_epoch",
        "pruned_3_layer_kd", "pruned_3_layer_kd_epoch_20.ckpt"),
    "pruned_6_layer_kd_epoch_20": os.path.join(
        BASE_DIR, "weights", "arshad", "KD_4y_7alpha_20_epoch",
        "pruned_6_layer_kd", "pruned_6_layer_kd_epoch_20.ckpt"),
    "pruned_3_layer_ft_epoch_20": os.path.join(
        BASE_DIR, "weights", "arshad", "fine-tuned_four_years",
        "pruned_3_layer", "pruned_3_layer_epoch_20.ckpt"),
    "pruned_6_layer_ft_epoch_20": os.path.join(
        BASE_DIR, "weights", "arshad", "fine-tuned_four_years",
        "pruned_6_layer", "pruned_6_layer_epoch_20.ckpt"),
}

VARIABLES   = ["z500", "t850", "t2m", "u10", "v10"]
VAR_INDICES = {"z500": 14, "t850": 5, "t2m": 2, "u10": 0, "v10": 1}


# ─────────────────────────── HELPERS ────────────────────────────────────────

class ParamsObject:
    def __init__(self, **entries):
        self.__dict__.update(entries)


def get_depth(model_name):
    if "pruned" in model_name:
        try:
            parts = model_name.split("_")
            idx = parts.index("pruned")
            return 12 - int(parts[idx + 1])
        except (ValueError, IndexError):
            return 12
    return 12


def build_params(depth):
    yaml_p = YParams(os.path.join(BASE_DIR, "config", "AFNO.yaml"), "afno_backbone")
    return ParamsObject(
        patch_size=8, embed_dim=768, num_blocks=yaml_p.num_blocks,
        img_size=(720, 1440), in_channels=20, out_channels=20, depth=depth
    )


def load_model(model_path, device):
    name   = os.path.splitext(os.path.basename(model_path))[0]
    params = build_params(get_depth(name))
    model  = AFNONet(params).to(device)

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    sd   = ckpt.get("model_state", ckpt)
    clean = OrderedDict(
        (k[7:] if k.startswith("module.") else k, v)
        for k, v in sd.items() if k != "ged"
    )
    model.load_state_dict(clean, strict=False)
    model.eval()
    return model


def load_stats(device):
    means      = np.load(os.path.join(STATS_ROOT, "global_means.npy"))[:, :20, :, :]
    stds       = np.load(os.path.join(STATS_ROOT, "global_stds.npy"))[:, :20, :, :]
    time_means = np.load(os.path.join(STATS_ROOT, "time_means.npy"))[0, :20, :720, :]
    try:
        lat_1d = np.load(os.path.join(STATS_ROOT, "latitude.npy"))
    except FileNotFoundError:
        lat_1d = np.linspace(90, -90, 721)
    lat_1d  = lat_1d[:720]
    weights = torch.cos(torch.deg2rad(torch.from_numpy(lat_1d).float()))
    weights = (weights / weights.mean()).view(1, 720, 1).to(device)
    means_t = torch.from_numpy(means[:, :, :720, :]).float().to(device)
    stds_t  = torch.from_numpy(stds[:, :, :720, :]).float().to(device)
    clim_t  = torch.from_numpy(time_means).float().to(device)
    return means_t, stds_t, clim_t, weights


def weighted_rmse(pred, target, weights):
    diff = pred - target
    return torch.sqrt((diff * diff * weights).mean(dim=(-2, -1)))


def weighted_acc(pred, target, clim, weights, eps=1e-6):
    pa  = pred   - clim
    ta  = target - clim
    cov = (pa * ta * weights).mean(dim=(-2, -1))
    vp  = (pa * pa * weights).mean(dim=(-2, -1))
    vt  = (ta * ta * weights).mean(dim=(-2, -1))
    return cov / torch.sqrt(vp * vt + eps)


# ──────────────────────── HARDWARE PROFILER ─────────────────────────────────

def profile_hardware(model, model_name, precision, device):
    print(f"  [Profile] {model_name} | {precision}")
    dummy = torch.randn(1, 20, 720, 1440, device=device)
    param_count = sum(p.numel() for p in model.parameters()) / 1e6

    # Warmup
    with torch.no_grad():
        for _ in range(5):
            if precision == "fp16":
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    _ = model(dummy)
            else:
                _ = model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    with torch.no_grad():
        for _ in range(PROFILE_RUNS):
            if precision == "fp16":
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    _ = model(dummy)
            else:
                _ = model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    avg_latency_ms = (time.time() - t0) / PROFILE_RUNS * 1000
    peak_vram_gb   = (torch.cuda.max_memory_allocated() / (1024 ** 3)
                      if device.type == "cuda" else 0.0)

    print(f"    Params: {param_count:.2f}M | Latency: {avg_latency_ms:.1f}ms | Peak VRAM: {peak_vram_gb:.3f}GB")
    return param_count, avg_latency_ms, peak_vram_gb


# ──────────────────────── ACCURACY EVALUATOR ────────────────────────────────

def evaluate_accuracy(model, model_name, precision, results_dir, device):
    out_path = os.path.join(results_dir, f"results_{model_name}.csv")
    if os.path.exists(out_path):
        print(f"  [Skip] Already exists: {out_path}")
        return

    print(f"  [Eval]  {model_name} | {precision}")
    means_t, stds_t, clim_t, weights = load_stats(device)

    metrics = {
        step: {var: {"rmse_sum": 0.0, "acc_sum": 0.0, "count": 0} for var in VARIABLES}
        for step in range(ROLLOUT_STEPS)
    }

    with h5py.File(DATA_PATH, "r") as f:
        fields       = f["fields"]
        n_samples    = fields.shape[0]
        init_indices = list(range(0, n_samples - ROLLOUT_STEPS, STRIDE))

        for batch_start in tqdm(range(0, len(init_indices), BATCH_SIZE),
                                desc=f"{model_name}|{precision}"):
            batch_indices = init_indices[batch_start:batch_start + BATCH_SIZE]
            raw = np.concatenate(
                [fields[i:i+1, :20, :720, :] for i in batch_indices], axis=0)

            current_state = torch.from_numpy(raw).float().to(device)
            current_state = (current_state - means_t) / stds_t

            with torch.no_grad():
                for step in range(ROLLOUT_STEPS):
                    if precision == "fp16":
                        with torch.autocast(device_type=device.type, dtype=torch.float16):
                            output = model(current_state)
                    else:
                        output = model(current_state)

                    pred_phys = output.float() * stds_t + means_t
                    tgts      = np.concatenate(
                        [fields[i+step+1:i+step+2, :20, :720, :] for i in batch_indices], axis=0)
                    target_phys = torch.from_numpy(tgts).float().to(device)

                    for var in VARIABLES:
                        v = VAR_INDICES[var]
                        r = weighted_rmse(pred_phys[:, v], target_phys[:, v], weights)
                        a = weighted_acc(pred_phys[:, v], target_phys[:, v],
                                         clim_t[v].unsqueeze(0), weights)
                        metrics[step][var]["rmse_sum"] += r.mean().item()
                        metrics[step][var]["acc_sum"]  += a.mean().item()
                        metrics[step][var]["count"]    += 1

                    current_state = output
                    del pred_phys, target_phys

    rows = [
        {
            "model_name":    model_name,
            "precision":     precision,
            "lead_time_step": step + 1,
            "variable":      var,
            "rmse": metrics[step][var]["rmse_sum"] / max(metrics[step][var]["count"], 1),
            "acc":  metrics[step][var]["acc_sum"]  / max(metrics[step][var]["count"], 1),
        }
        for step in range(ROLLOUT_STEPS)
        for var in VARIABLES
    ]

    os.makedirs(results_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")


# ────────────────────────────── MAIN ────────────────────────────────────────

def maybe_copy_existing(model_name, dest_dir):
    """Copy pre-existing FP16 results rather than re-running evaluation."""
    dest = os.path.join(dest_dir, f"results_{model_name}.csv")
    if os.path.exists(dest):
        return True

    candidates = [
        os.path.join(BASE_DIR, "results", "arshad_kd_4_year", f"results_{model_name}.csv"),
        os.path.join(BASE_DIR, "results", f"results_{model_name}.csv"),  # backbone
    ]
    for src in candidates:
        if os.path.exists(src):
            os.makedirs(dest_dir, exist_ok=True)
            shutil.copy2(src, dest)
            print(f"  [Copy] Reused: {src}")
            return True
    return False


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    hw_rows = []

    for model_name, model_path in MODELS.items():
        if not os.path.exists(model_path):
            print(f"\n[MISSING] {model_path} — skipping")
            continue

        print(f"\n{'='*60}")
        print(f" Model: {model_name}")
        print(f"{'='*60}")

        model = load_model(model_path, device)

        for precision in ["fp32", "fp16"]:
            prec_dir = os.path.join(RESULTS_DIR, precision)

            evaluate_accuracy(model, model_name, precision, prec_dir, device)

            # Profile hardware for this model × precision
            p, lat, vram = profile_hardware(model, model_name, precision, device)
            hw_rows.append({
                "model":        model_name,
                "precision":    precision,
                "params_M":     round(p, 2),
                "latency_ms":   round(lat, 1),
                "peak_vram_gb": round(vram, 3),
            })
            torch.cuda.empty_cache()

        del model
        torch.cuda.empty_cache()

    # Save hardware profile summary
    hw_df   = pd.DataFrame(hw_rows)
    hw_path = os.path.join(RESULTS_DIR, "hardware_profile.csv")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    hw_df.to_csv(hw_path, index=False)
    print(f"\n{'='*60}")
    print(f" Hardware profile saved to: {hw_path}")
    print(f"{'='*60}")
    print(hw_df.to_string(index=False))


if __name__ == "__main__":
    main()
