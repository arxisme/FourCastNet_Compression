"""
predecode_cra5_cache.py
=======================
Pre-decodes all 6-hourly CRA5 `.bin` files for the training + validation years
into `$TMPDIR/cra5_fp16_cache` as normalized float16 `.npy` arrays ONCE before
launching parallel dual-GPU KD (GPU 0) and FT (GPU 1) training with `num_workers=4`.
"""

import argparse
import glob
import os
import time
import numpy as np

from utils.data_backends import CRA5To73ChannelAdapter, load_normalization_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/CRA5")
    parser.add_argument("--stats-dir", default="data/stats")
    parser.add_argument("--years", nargs="+", type=int, default=[2010, 2015, 2017, 2018, 2019])
    parser.add_argument("--cache-dir", default=os.path.join(os.environ.get("TMPDIR", "./tmp_cache"), "cra5_fp16_cache"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    means, stds = load_normalization_stats(args.stats_dir)
    valid_6h_suffixes = ("T00:00:00.bin", "T06:00:00.bin", "T12:00:00.bin", "T18:00:00.bin")

    all_bins = []
    for yr in args.years:
        bins = sorted(glob.glob(os.path.join(args.data_path, str(yr), "*.bin")))
        all_bins.extend([b for b in bins if b.endswith(valid_6h_suffixes)])

    shard_bins = all_bins[args.rank :: args.world_size]
    pending = []
    for bp in shard_bins:
        base_key = os.path.splitext(os.path.basename(bp))[0]
        cache_file = os.path.join(args.cache_dir, f"{base_key}_norm.npy")
        if not os.path.exists(cache_file):
            pending.append((bp, cache_file))

    print(f"[Pre-Decode GPU {args.rank}] Shard files: {len(shard_bins)} | To decode: {len(pending)}", flush=True)
    if not pending:
        return

    adapter = CRA5To73ChannelAdapter(device="cuda")
    t0 = time.time()
    for i, (bp, cache_file) in enumerate(pending, 1):
        arr_fp32 = adapter.decode_bin_to_73ch(bp)
        arr_norm = (arr_fp32 - means) / (stds + 1e-7)
        arr_norm_fp16 = np.nan_to_num(arr_norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
        np.save(cache_file, arr_norm_fp16)
        if i % 100 == 0 or i == len(pending):
            elapsed = max(0.1, time.time() - t0)
            rate = i / elapsed
            eta_min = (len(pending) - i) / max(0.01, rate) / 60.0
            print(f"  [Pre-Decode] {i}/{len(pending)} ({100.0*i/len(pending):.1f}%) | {rate:.2f} files/s | ETA: {eta_min:.1f} min", flush=True)


if __name__ == "__main__":
    main()
