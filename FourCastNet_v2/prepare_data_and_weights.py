"""
prepare_data_and_weights.py
===========================
Data and Checkpoint Prefetcher for FourCastNet v2 on the IIT Guwahati CSE Cluster.

Supports two execution modes:
  1. `--mode cra5` (Run once on `clusterlogin` or `gpu-A100` before `gpu-H100` jobs):
     - Downloads the official NVIDIA `fcnv2_sm` pretrained weights, `config.json`,
       `global_means.npy`, and `global_stds.npy` (~1.5 GB).
     - Downloads the CRA5 VAEformer decoder weights (`taohan10200/CRA5-model`) and
       the compressed `.bin` files for 2010, 2015, 2017, 2018, 2019 from Hugging Face
       (`taohan10200/CRA5-Dataset`, ~1.75 GB/year -> ~9 GB total).
     - Total footprint is ~11 GB, safely within the 50 GB `$HOME` soft quota, allowing
       offline execution on `gpu-H100`!

  2. `--mode arco` (Stage 2 fallback: Run inside `$TMPDIR` on `gpu-A100` gpu0/gpu7):
     - Streams exact, uncompressed 73-channel 0.25-deg ERA5 directly from Google Cloud's
       public `ARCO-ERA5` Zarr store via `earth2studio.data.ARCO` and writes FP16 `.h5`
       files into `$TMPDIR` (consuming 0 GB of `$HOME` quota).
"""

import argparse
import json
import os
import shutil
import urllib.request
import zipfile
from datetime import datetime, timedelta
import h5py
import numpy as np

from utils.channels_and_metrics import FCNV2_73_CHANNELS

NGC_FCNV2_SM_URL = (
    "https://api.ngc.nvidia.com/v2/models/nvidia/modulus/modulus_fcnv2_sm/"
    "versions/v0.2/files/fcnv2_sm.zip"
)


def download_fcnv2_weights(weights_dir="weights", stats_dir="data/stats"):
    """
    Downloads and unpacks NVIDIA's official `fcnv2_sm` checkpoint package:
      - `weights/backbone_v2.ckpt` (or `weights.tar`)
      - `weights/config.json`
      - `data/stats/global_means.npy` and `data/stats/global_stds.npy`
    """
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(stats_dir, exist_ok=True)

    target_ckpt = os.path.join(weights_dir, "backbone_v2.ckpt")
    target_cfg = os.path.join(weights_dir, "config.json")

    if os.path.exists(target_ckpt) and os.path.exists(target_cfg):
        print(f"[Weights] Found existing FCNv2 backbone at {target_ckpt}")
        return

    zip_path = os.path.join(weights_dir, "fcnv2_sm.zip")
    print(f"[Weights] Downloading official NVIDIA fcnv2_sm package from NGC:\n  {NGC_FCNV2_SM_URL}")
    urllib.request.urlretrieve(NGC_FCNV2_SM_URL, zip_path)

    extract_dir = os.path.join(weights_dir, "fcnv2_sm_raw")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    os.remove(zip_path)

    # Locate weights.tar / weights.ckpt, config.json, global_means.npy, global_stds.npy
    for root, _, files in os.walk(extract_dir):
        for fname in files:
            src = os.path.join(root, fname)
            if fname in ("weights.tar", "weights.ckpt", "backbone.ckpt"):
                shutil.move(src, target_ckpt)
            elif fname == "config.json":
                shutil.move(src, target_cfg)
            elif fname == "global_means.npy":
                shutil.move(src, os.path.join(stats_dir, "global_means.npy"))
            elif fname in ("global_stds.npy", "global_std.npy"):
                shutil.move(src, os.path.join(stats_dir, "global_stds.npy"))

    shutil.rmtree(extract_dir, ignore_errors=True)
    print(f"[Weights] Successfully prepared {target_ckpt}, {target_cfg}, and stats in {stats_dir}")


def download_cra5_from_huggingface(
    cra5_dir="data/CRA5",
    years=(2010, 2015, 2017, 2018, 2019),
    months_per_year=12,
):
    """
    Downloads ONLY the 6-hourly (`T00:00:00`, `T06:00:00`, `T12:00:00`, `T18:00:00`)
    compressed CRA5 `.bin` files for the requested years and the CRA5 268-variable
    VAEformer pretrained decoder (`cra5_268v_300k.pth`) from Hugging Face Hub.
    Uses direct authenticated HTTPS resolve URLs with ThreadPoolExecutor to avoid
    listing all 394,200 files in `taohan10200/CRA5-Dataset` and to avoid duplicate cache files.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import calendar
    import time

    os.environ["HF_HUB_OFFLINE"] = "0"
    os.makedirs(cra5_dir, exist_ok=True)
    model_dir = os.path.join(cra5_dir, "model")
    os.makedirs(model_dir, exist_ok=True)

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        token_file = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.exists(token_file):
            token = open(token_file).read().strip()

    headers = {"User-Agent": "FourCastNetv2-Downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def fetch_url(url, dst_path):
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        tmp_path = dst_path + ".part"
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp, open(tmp_path, "wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
                os.replace(tmp_path, dst_path)
                return True
            except Exception as e:
                time.sleep(1.5 * (attempt + 1))
        return False

    ckpt_file = os.path.join(model_dir, "cra5_268v_300k.pth")
    if not os.path.exists(ckpt_file) or os.path.getsize(ckpt_file) < 10_000_000:
        print("[CRA5] Downloading pretrained 268v VAEformer decoder (`cra5_268v_300k.pth`)...")
        fetch_url(
            "https://huggingface.co/taohan10200/CRA5-model/resolve/main/cra5_268v_300k.pth",
            ckpt_file,
        )

    step_m = max(1, 12 // months_per_year) if months_per_year < 12 else 1
    selected_months = list(range(1, 13, step_m))[:months_per_year]

    tasks = []
    already_have = 0
    for yr in years:
        yr = int(yr)
        os.makedirs(os.path.join(cra5_dir, str(yr)), exist_ok=True)
        for m in selected_months:
            num_days = calendar.monthrange(yr, m)[1]
            for d in range(1, num_days + 1):
                for hr in ("00", "06", "12", "18"):
                    rel_path = f"{yr}/{yr}-{m:02d}-{d:02d}T{hr}:00:00.bin"
                    dst_path = os.path.join(cra5_dir, rel_path)
                    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 500_000:
                        already_have += 1
                    else:
                        url = f"https://huggingface.co/datasets/taohan10200/CRA5-Dataset/resolve/main/{rel_path}"
                        tasks.append((url, dst_path))

    total_files = already_have + len(tasks)
    print(
        f"[CRA5] Target 6-hourly files: {total_files} | Already downloaded: {already_have} | "
        f"Remaining to fetch: {len(tasks)} (Months: {selected_months})"
    )

    if tasks:
        done = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = {pool.submit(fetch_url, u, p): p for u, p in tasks}
            for fut in as_completed(futures):
                done += 1
                if done % 50 == 0 or done == len(tasks):
                    elapsed = max(0.1, time.time() - t0)
                    rate = done / elapsed
                    eta_min = (len(tasks) - done) / max(0.1, rate) / 60.0
                    print(
                        f"  [CRA5 Progress] {already_have + done}/{total_files} files "
                        f"({100.0 * (already_have + done) / total_files:.1f}%) | "
                        f"Speed: {rate:.1f} files/s | ETA: {eta_min:.1f} min",
                        flush=True,
                    )

    print(f"[CRA5] Completed CRA5 6-hourly offline dataset preparation in {cra5_dir}", flush=True)


def stream_arco_era5_to_tmpdir_h5(output_dir, years=(2010, 2015, 2017, 2019), step_hours=24):
    """
    Stage 2 Fallback (for `gpu-A100` gpu0/gpu7 with internet):
    Streams exact, uncompressed 73-channel ERA5 from Google Cloud's ARCO-ERA5 Zarr
    via `earth2studio.data.ARCO` and saves pairs of (t, t+6h) every `step_hours`
    into FP16 HDF5 files inside `$TMPDIR`.
    """
    from earth2studio.data import ARCO

    os.makedirs(output_dir, exist_ok=True)
    arco = ARCO(cache=False)

    for yr in years:
        out_h5 = os.path.join(output_dir, f"{yr}_73ch_fp16.h5")
        if os.path.exists(out_h5):
            print(f"[ARCO-ERA5] Skipping existing {out_h5}")
            continue

        start_dt = datetime(int(yr), 1, 1, 0, 0)
        end_dt = datetime(int(yr), 12, 31, 18, 0)
        timestamps = []
        cur = start_dt
        while cur <= end_dt:
            timestamps.append(cur)
            if step_hours > 6 and cur + timedelta(hours=6) <= end_dt:
                timestamps.append(cur + timedelta(hours=6))
            cur += timedelta(hours=step_hours)

        print(f"[ARCO-ERA5] Streaming {len(timestamps)} 73-channel snapshots for year {yr} -> {out_h5}...")
        with h5py.File(out_h5, "w") as hf:
            dset = hf.create_dataset(
                "fields",
                shape=(len(timestamps), 73, 721, 1440),
                dtype="float16",
                chunks=(1, 73, 721, 1440),
            )
            batch_size = 4
            for i in range(0, len(timestamps), batch_size):
                batch_ts = timestamps[i : i + batch_size]
                da = arco(batch_ts, FCNV2_73_CHANNELS)
                arr = da.to_numpy().astype(np.float16)  # shape: (B, 73, 721, 1440)
                dset[i : i + len(batch_ts)] = arr
                if i % 40 == 0:
                    print(f"  Year {yr}: streamed {i + len(batch_ts)}/{len(timestamps)} steps...")
        print(f"[ARCO-ERA5] Saved {out_h5}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prefetch FCNv2 weights and CRA5 or ARCO-ERA5 data")
    parser.add_argument("--mode", choices=["cra5", "arco", "weights_only"], default="cra5")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--stats-dir", default="data/stats")
    parser.add_argument("--cra5-dir", default="data/CRA5")
    parser.add_argument("--arco-out-dir", default=os.path.join(os.environ.get("TMPDIR", "./tmp_data"), "h5_73ch"))
    parser.add_argument("--years", nargs="+", type=int, default=[2010, 2015, 2017, 2018, 2019])
    parser.add_argument("--months-per-year", type=int, default=12, help="Number of seasonally stratified months per year to download (default 12 = full year)")
    parser.add_argument("--step-hours", type=int, default=24, help="Strided sampling interval in hours for ARCO mode")
    args = parser.parse_args()

    download_fcnv2_weights(weights_dir=args.weights_dir, stats_dir=args.stats_dir)

    if args.mode == "cra5":
        download_cra5_from_huggingface(
            cra5_dir=args.cra5_dir,
            years=args.years,
            months_per_year=args.months_per_year,
        )
    elif args.mode == "arco":
        stream_arco_era5_to_tmpdir_h5(output_dir=args.arco_out_dir, years=args.years, step_hours=args.step_hours)
