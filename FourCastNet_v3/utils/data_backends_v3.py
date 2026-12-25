"""
utils/data_backends_v3.py
=========================
Unified 72-Channel ERA5 Dataset Loader for FourCastNet v3 (`nvidia/fourcastnet3`).
Reuses your existing 5-year CRA5 `.bin` archive (`2010, 2015, 2017, 2018, 2019`)
by decoding CRA5's 268 channels directly into FCN3's exact 72 channels (`q` specific
humidity, no `sp`, hydrostatic `tcwv` fallback) and caching FP16 tensors in `$TMPDIR`.
Also returns timestamps so `xzen` (solar zenith angle) is computed accurately at every step.
"""

import glob
import json
import os
from datetime import datetime, timedelta
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.channels_and_metrics_v3 import (
    CRA5_CHANNEL_ALIASES,
    FCN3_72_CHANNELS,
    PRESSURE_LEVELS,
    compute_tcwv_from_specific_humidity,
)


def load_fcn3_normalization_stats(stats_dir: str, config_path: str = None):
    """
    Loads `global_means.npy`, `global_stds.npy`, `mins.npy`, and `maxs.npy` from
    `nvidia/fourcastnet3` and constructs the exact hybrid `(bias, scale)` arrays
    matching NVIDIA Makani's `get_data_normalization`:
      - z-score channels: bias = global_means, scale = global_stds
      - minmax channels (all 14 water channels: `tcwv`, `q50..q1000`):
        bias = mins, scale = maxs - mins  (so normalized values lie in [0, 1],
        matching `clamp_water=True`).
    """
    means_path = os.path.join(stats_dir, "global_means.npy")
    stds_path = os.path.join(stats_dir, "global_stds.npy")
    mins_path = os.path.join(stats_dir, "mins.npy")
    maxs_path = os.path.join(stats_dir, "maxs.npy")

    if os.path.exists(means_path) and os.path.exists(stds_path):
        raw_bias = np.load(means_path).reshape(-1).astype(np.float32).copy()
        raw_scale = np.load(stds_path).reshape(-1).astype(np.float32).copy()

        in_ch_indices = None
        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                cfg = json.load(f)

            # Apply exact Makani hybrid minmax override for water channels
            norm_cfg = cfg.get("normalization", None)
            data_names = cfg.get("data_channel_names", [])
            if isinstance(norm_cfg, dict) and os.path.exists(mins_path) and os.path.exists(maxs_path):
                raw_mins = np.load(mins_path).reshape(-1).astype(np.float32)
                raw_maxs = np.load(maxs_path).reshape(-1).astype(np.float32)
                for ch, mode in norm_cfg.items():
                    if mode == "minmax" and ch in data_names:
                        c = data_names.index(ch)
                        if c < len(raw_bias) and c < len(raw_mins):
                            raw_bias[c] = raw_mins[c]
                            raw_scale[c] = raw_maxs[c] - raw_mins[c]
            elif isinstance(norm_cfg, dict):
                raise FileNotFoundError(
                    f"FCN3 config requires minmax normalization for water channels, "
                    f"but mins.npy/maxs.npy were not found in {stats_dir}!"
                )

            if "in_channels" in cfg and len(cfg["in_channels"]) == 72:
                in_ch_indices = cfg["in_channels"]
            elif data_names and "channel_names" in cfg:
                in_ch_indices = [data_names.index(c) for c in cfg["channel_names"] if c in data_names]

        if in_ch_indices is not None and len(in_ch_indices) == 72 and max(in_ch_indices) < len(raw_bias):
            means = raw_bias[in_ch_indices].reshape(72, 1, 1)
            stds = raw_scale[in_ch_indices].reshape(72, 1, 1)
        else:
            means = raw_bias[:72].reshape(72, 1, 1)
            stds = raw_scale[:72].reshape(72, 1, 1)
    else:
        print(f"[Warning] FCN3 stats not found in {stats_dir}; using zero-mean unit-std fallback.")
        means = np.zeros((72, 1, 1), dtype=np.float32)
        stds = np.ones((72, 1, 1), dtype=np.float32)

    return means, stds


class CRA5To72ChannelAdapter:
    """
    Decodes CRA5 `.bin` latent files via `cra5_api` into the exact 72 channels expected
    by FourCastNet v3 (`u10m, v10m, u100m, v100m, t2m, msl, tcwv` + `u, v, z, t, q` x 13 levels).
    """

    def __init__(self, device: str = "cuda"):
        from cra5.api import cra5_api

        self.device = device if torch.cuda.is_available() else "cpu"
        self.api = cra5_api(device=self.device)
        self.vname_to_channels = getattr(self.api, "vname_to_channels", {})
        self.channel_map = self._build_channel_map()

    def _build_channel_map(self):
        mapping = {}
        lower_map = {k.lower(): v for k, v in self.vname_to_channels.items()}
        for target_ch in FCN3_72_CHANNELS:
            underscore_cand = target_ch
            if len(target_ch) > 1 and target_ch[0] in ("u", "v", "z", "t", "q") and target_ch[1:].isdigit():
                underscore_cand = f"{target_ch[0]}_{target_ch[1:]}"
            candidates = CRA5_CHANNEL_ALIASES.get(target_ch, [underscore_cand, target_ch])
            found_idx = None
            for cand in candidates:
                if cand.lower() in lower_map:
                    found_idx = lower_map[cand.lower()]
                    break
            mapping[target_ch] = found_idx
        return mapping

    @torch.no_grad()
    def decode_bin_to_72ch(self, bin_path: str) -> np.ndarray:
        decoded = self.api.decode_from_bin(custom_path=bin_path, return_format="de_normalized")
        rec_tensor = decoded["x_hat"] if isinstance(decoded, dict) else decoded
        if not torch.is_tensor(rec_tensor):
            rec_tensor = torch.from_numpy(rec_tensor)
        rec_tensor = rec_tensor.squeeze(0).float()

        H, W = rec_tensor.shape[-2], rec_tensor.shape[-1]
        out_72 = torch.zeros((72, H, W), dtype=torch.float32, device=rec_tensor.device)

        missing_tcwv = False
        for i, ch_name in enumerate(FCN3_72_CHANNELS):
            src_idx = self.channel_map.get(ch_name)
            if src_idx is not None and src_idx < rec_tensor.shape[0]:
                out_72[i] = rec_tensor[src_idx]
            elif ch_name == "tcwv":
                missing_tcwv = True

        if missing_tcwv:
            # Hydrostatic integral of specific humidity q_50..q_1000
            q_start = FCN3_72_CHANNELS.index("q50")
            q_levels = out_72[q_start : q_start + 13]
            tcwv_idx = FCN3_72_CHANNELS.index("tcwv")
            out_72[tcwv_idx] = compute_tcwv_from_specific_humidity(q_levels)

        return out_72.cpu().numpy()


class ERA5v3Dataset(Dataset):
    """
    Multi-year 72-Channel ERA5 Dataset for FourCastNet v3.
    Returns `(x_norm, y_norm, timestamp_iso)` for `num_steps == 1`, or
    `(x_norm, y_seq_norm, timestamps_iso)` for `num_steps > 1`.
    """

    def __init__(
        self,
        backend: str = "cra5",
        data_paths=None,
        years=(2010, 2015, 2017, 2019),
        stats_dir: str = "weights",
        config_path: str = "weights/config.json",
        tmpdir_cache: str = None,
        stride: int = 1,
        num_steps: int = 1,
        use_cache: bool = True,
    ):
        super().__init__()
        self.backend = backend.lower()
        self.means, self.stds = load_fcn3_normalization_stats(stats_dir, config_path=config_path)
        self.stride = max(1, int(stride))
        self.num_steps = max(1, int(num_steps))
        self.use_cache = bool(use_cache)
        self.tmpdir_cache = tmpdir_cache or os.environ.get("TMPDIR", "./tmp_cache")
        self.adapter = None

        if self.backend == "cra5":
            self._init_cra5(data_paths, years)
        elif self.backend == "synthetic":
            self.num_samples = 16
        else:
            raise ValueError(f"Unsupported backend for FCN3: {self.backend}")

    def _init_cra5(self, data_root, years):
        root = data_root[0] if isinstance(data_root, (list, tuple)) else (data_root or "data/CRA5")
        self.pairs = []
        valid_6h_suffixes = ("T00:00:00.bin", "T06:00:00.bin", "T12:00:00.bin", "T18:00:00.bin")

        def parse_ts(path):
            stem = os.path.splitext(os.path.basename(path))[0]
            return datetime.strptime(stem, "%Y-%m-%dT%H:%M:%S")

        for yr in years:
            yr_dir = os.path.join(root, str(yr))
            all_bins = sorted(glob.glob(os.path.join(yr_dir, "*.bin")))
            bins_6h = [b for b in all_bins if b.endswith(valid_6h_suffixes)]
            bins = bins_6h if len(bins_6h) >= 2 else all_bins
            valid_pairs_yr = []
            for idx in range(len(bins) - self.num_steps):
                seq = tuple(bins[idx + k] for k in range(self.num_steps + 1))
                try:
                    if all(
                        parse_ts(seq[k + 1]) - parse_ts(seq[k]) == timedelta(hours=6)
                        for k in range(self.num_steps)
                    ):
                        valid_pairs_yr.append(seq)
                except ValueError:
                    valid_pairs_yr.append(seq)
            self.pairs.extend(valid_pairs_yr[:: self.stride])

        self.cache_dir = os.path.join(self.tmpdir_cache, "cra5_fcn3_72ch_fp16_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        print(f"[ERA5v3Dataset:CRA5] Found {len(self.pairs)} valid {self.num_steps}-step sequences across years {years}")

    def _load_cra5_state_norm(self, bin_path: str) -> torch.Tensor:
        """
        Returns a normalized `(72, 721, 1440)` float32 tensor.
        Reads/writes normalized float16 `.npy` cache (`*_norm.npy`) to avoid
        FP16 overflow on raw `msl` (~101,325 Pa) and `z50..z500` (> 65,504).
        """
        base = os.path.basename(bin_path).replace(".bin", "_norm.npy")
        parent = os.path.basename(os.path.dirname(bin_path))
        cache_file = os.path.join(self.cache_dir, f"{parent}_{base}")

        if self.use_cache and os.path.exists(cache_file):
            return torch.from_numpy(np.load(cache_file).astype(np.float32))

        if self.adapter is None:
            self.adapter = CRA5To72ChannelAdapter(device="cuda")

        arr_fp32 = self.adapter.decode_bin_to_72ch(bin_path)
        arr_norm = (arr_fp32 - self.means) / (self.stds + 1e-12)
        arr_norm_clean = np.nan_to_num(arr_norm, nan=0.0, posinf=0.0, neginf=0.0)
        if self.use_cache:
            tmp_file = f"{cache_file}.{os.getpid()}.tmp.npy"
            np.save(tmp_file, arr_norm_clean.astype(np.float16))
            os.replace(tmp_file, cache_file)
        return torch.from_numpy(arr_norm_clean.astype(np.float32))

    def __len__(self):
        return self.num_samples if self.backend == "synthetic" else len(self.pairs)

    def __getitem__(self, idx):
        if self.backend == "synthetic":
            ts0 = datetime(2018, 1, 1, 0, 0, 0) + timedelta(hours=6 * idx)
            x = torch.randn(72, 721, 1440, dtype=torch.float32)
            if self.num_steps == 1:
                y = x + 0.05 * torch.randn_like(x)
                return x, y, ts0.isoformat()
            ys = torch.stack([x + 0.05 * (k + 1) * torch.randn_like(x) for k in range(self.num_steps)], dim=0)
            ts_list = [(ts0 + timedelta(hours=6 * k)).isoformat() for k in range(self.num_steps)]
            return x, ys, ts_list

        seq = self.pairs[idx]
        x_norm = self._load_cra5_state_norm(seq[0])
        ts0 = os.path.splitext(os.path.basename(seq[0]))[0]

        if self.num_steps == 1:
            return x_norm, self._load_cra5_state_norm(seq[1]), ts0

        ys = [self._load_cra5_state_norm(seq[k + 1]) for k in range(self.num_steps)]
        ts_list = [os.path.splitext(os.path.basename(seq[k]))[0] for k in range(self.num_steps)]
        return x_norm, torch.stack(ys, dim=0), ts_list
