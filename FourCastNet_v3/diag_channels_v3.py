"""
diag_channels_v3.py
===================
Decodes 1 CRA5 .bin file into FCN3's 72 channels and compares its raw mean/std
against `nvidia/fourcastnet3`'s `global_means.npy` and `global_stds.npy` to
identify any unit or normalization mismatch.
"""

import glob
import os
import numpy as np

from utils.channels_and_metrics_v3 import FCN3_72_CHANNELS
from utils.data_backends_v3 import CRA5To72ChannelAdapter, load_fcn3_normalization_stats


def main():
    cra5_dir = os.path.expanduser("~/projects/FourCastNetv2/data/CRA5/2018")
    bin_path = sorted(glob.glob(os.path.join(cra5_dir, "*.bin")))[0]
    print(f"Inspecting: {bin_path}")

    means, stds = load_fcn3_normalization_stats("weights", config_path="weights/config.json")
    adapter = CRA5To72ChannelAdapter(device="cpu")
    arr = adapter.decode_bin_to_72ch(bin_path)  # (72, 721, 1440)

    # Check both with +1e-6 (old) and +1e-12 (exact)
    norm_old = (arr - means) / (stds + 1e-6)
    norm_exact = (arr - means) / (stds + 1e-12)

    rows = []
    for i, name in enumerate(FCN3_72_CHANNELS):
        raw_m, raw_s = float(arr[i].mean()), float(arr[i].std())
        cfg_m, cfg_s = float(means[i, 0, 0]), float(stds[i, 0, 0])
        mse_old = float((norm_old[i] ** 2).mean())
        mse_exact = float((norm_exact[i] ** 2).mean())
        rows.append((mse_exact, mse_old, i, name, raw_m, raw_s, cfg_m, cfg_s))

    rows.sort(reverse=True)
    print(f"\nOverall mean(x_norm^2): old(+1e-6)={float((norm_old**2).mean()):.4f} | exact(+1e-12)={float((norm_exact**2).mean()):.4f}")
    print("\nTop 15 channels by mean(x_norm^2):")
    print(f"{'Idx':>3} {'Name':<6} | {'CRA5_mean':>11} {'CRA5_std':>10} | {'FCN3_mean':>11} {'FCN3_std':>10} | {'E[x^2]old':>10} {'E[x^2]ex':>10}")
    print("-" * 88)
    for mse_ex, mse_old, i, name, rm, rs, cm, cs in rows[:15]:
        print(f"{i:3d} {name:<6} | {rm:11.4g} {rs:10.4g} | {cm:11.4g} {cs:10.4g} | {mse_old:10.3f} {mse_ex:10.3f}")

    # 1-step Backbone_10L forward pass
    import json, torch
    from datetime import datetime
    from networks.fcn3_loader import load_fcn3_model
    from utils.channels_and_metrics_v3 import latitude_weighted_mse
    from utils.spherical_aux import (
        SphericalDiffusionNoiseSampler,
        assemble_fcn3_input,
        compute_cos_zenith_angle,
        load_static_aux_channels,
    )

    bin_next = sorted(glob.glob(os.path.join(cra5_dir, "*.bin")))[1]
    arr_next = adapter.decode_bin_to_72ch(bin_next)
    x0 = torch.from_numpy((arr - means) / (stds + 1e-12)).float()
    y1 = torch.from_numpy((arr_next - means) / (stds + 1e-12)).float()

    cfg = json.load(open("weights/config.json"))
    model = load_fcn3_model("weights/backbone_v3.tar", "weights/config.json", device="cpu", is_teacher=True)
    static_3 = load_static_aux_channels("weights")
    cos_z = compute_cos_zenith_angle(datetime(2018, 1, 1, 0, 0), device="cpu")
    noise_8 = SphericalDiffusionNoiseSampler(kT_list=cfg["input_noise"]["kT"], device="cpu").sample(1)
    x_in = assemble_fcn3_input(x0.unsqueeze(0), cos_z, noise_8, static_3)
    with torch.no_grad():
        pred = model(x_in).squeeze(0)

    print(f"\nBackbone_10L 1-step Lat-MSE: {latitude_weighted_mse(pred.unsqueeze(0), y1.unsqueeze(0)).item():.4f}")
    errs = [
        (((pred[i] - y1[i]) ** 2).mean().item(), i, FCN3_72_CHANNELS[i], pred[i].mean().item(), pred[i].std().item(), y1[i].mean().item(), y1[i].std().item())
        for i in range(72)
    ]
    errs.sort(reverse=True)
    for e, i, n, pm, ps, ym, ys in errs[:12]:
        print(f"{i:2d} {n:<6} | MSE={e:10.3f} | pred=({pm:7.3f}, {ps:7.3f}) | tgt=({ym:7.3f}, {ys:7.3f})")


if __name__ == "__main__":
    main()
