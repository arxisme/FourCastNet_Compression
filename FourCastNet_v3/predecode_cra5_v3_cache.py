"""
predecode_cra5_v3_cache.py
==========================
Pre-decodes 6-hourly CRA5 `.bin` files into NORMALIZED 72-channel FCN3 FP16 `.npy`
tensors inside `$TMPDIR/cra5_fcn3_72ch_fp16_cache` before training starts.
Normalizing BEFORE casting to float16 prevents overflow on `msl` (~101,325 Pa)
and upper-level geopotential `z50..z500` (> 65,504 m^2/s^2).
"""

import argparse
import glob
import os
import time
import numpy as np

from utils.data_backends_v3 import CRA5To72ChannelAdapter, load_fcn3_normalization_stats


def main():
    parser = argparse.ArgumentParser(description="Pre-decode CRA5 .bin files to normalized 72-ch FCN3 FP16 cache")
    parser.add_argument("--data-path", default="data/CRA5")
    parser.add_argument("--stats-dir", default="weights")
    parser.add_argument("--config", default="weights/config.json")
    parser.add_argument("--years", nargs="+", type=int, default=[2010, 2015, 2017, 2018, 2019])
    parser.add_argument("--tmpdir-cache", default=None)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    args = parser.parse_args()

    tmpdir = args.tmpdir_cache or os.environ.get("TMPDIR", "./tmp_cache")
    cache_dir = os.path.join(tmpdir, "cra5_fcn3_72ch_fp16_cache")
    os.makedirs(cache_dir, exist_ok=True)

    means, stds = load_fcn3_normalization_stats(args.stats_dir, config_path=args.config)

    valid_6h = ("T00:00:00.bin", "T06:00:00.bin", "T12:00:00.bin", "T18:00:00.bin")
    all_bins = []
    for yr in args.years:
        yr_dir = os.path.join(args.data_path, str(yr))
        bins = sorted(glob.glob(os.path.join(yr_dir, "*.bin")))
        bins_6h = [b for b in bins if b.endswith(valid_6h)]
        all_bins.extend(bins_6h if bins_6h else bins)

    my_bins = all_bins[args.rank :: args.world_size]
    print(f"[Predecode FCN3 | Rank {args.rank}/{args.world_size}] Total files assigned: {len(my_bins)}", flush=True)

    adapter = CRA5To72ChannelAdapter(device="cuda")
    t0 = time.time()
    decoded_count = 0
    for idx, bin_path in enumerate(my_bins, start=1):
        base = os.path.basename(bin_path).replace(".bin", "_norm.npy")
        parent = os.path.basename(os.path.dirname(bin_path))
        cache_file = os.path.join(cache_dir, f"{parent}_{base}")
        if os.path.exists(cache_file):
            continue

        arr_fp32 = adapter.decode_bin_to_72ch(bin_path)
        arr_norm = (arr_fp32 - means) / (stds + 1e-6)
        arr_norm_fp16 = np.nan_to_num(arr_norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
        tmp_file = f"{cache_file}.{os.getpid()}.tmp.npy"
        np.save(tmp_file, arr_norm_fp16)
        os.replace(tmp_file, cache_file)
        decoded_count += 1

        if idx % 100 == 0 or idx == len(my_bins):
            elapsed = max(0.1, time.time() - t0)
            rate = idx / elapsed
            eta_min = (len(my_bins) - idx) / max(0.01, rate) / 60.0
            print(
                f"[Rank {args.rank}] {idx}/{len(my_bins)} ({100.0*idx/len(my_bins):.1f}%) | "
                f"{rate:.2f} files/s | ETA: {eta_min:.1f} min",
                flush=True,
            )


if __name__ == "__main__":
    main()
