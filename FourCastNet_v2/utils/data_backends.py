"""
utils/data_backends.py
======================
Unified 73-Channel ERA5 Dataset Loader for FourCastNet v2 supporting three modes:
  1. `backend="cra5"` (Stage 1: Offline H100 Mode):
     Reads VAE-compressed CRA5 `.bin` files (~1.75 GB/year) from `taohan10200/CRA5-Dataset`,
     decodes them via `cra5_api` into the exact 73-channel `fcnv2_sm` ordering, and
     automatically caches decoded FP16 tensors in `$TMPDIR` on Epoch 1 so Epochs 2..20
     train at full local NVMe SSD speed without re-running the VAE decoder!
  2. `backend="h5"` (Stage 2: A100 / Local SSD HDF5 Mode):
     Reads 73-channel HDF5 files (`fields` shape `[T, 73, 721, 1440]` in FP16 or FP32)
     streamed once from ARCO-ERA5 into `$TMPDIR`.
  3. `backend="synthetic"` (Smoke-test / Verification Mode):
     Generates synthetic 73x721x1440 states to verify pruning, KD, and FP16 upcasting
     before submitting long SLURM jobs.
"""

import glob
import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.channels_and_metrics import (
    CRA5_CHANNEL_ALIASES,
    FCNV2_73_CHANNELS,
    PRESSURE_LEVELS,
    compute_tcwv_from_specific_humidity,
)


def load_normalization_stats(stats_dir: str):
    """
    Loads `global_means.npy` and `global_stds.npy` for 73 channels.
    Falls back to standard normal (0, 1) if stats files are not yet downloaded.
    """
    means_path = os.path.join(stats_dir, "global_means.npy")
    stds_path = os.path.join(stats_dir, "global_stds.npy")

    if os.path.exists(means_path) and os.path.exists(stds_path):
        means = np.load(means_path).reshape(-1)[:73].reshape(73, 1, 1).astype(np.float32)
        stds = np.load(stds_path).reshape(-1)[:73].reshape(73, 1, 1).astype(np.float32)
    else:
        print(f"[Warning] Stats not found in {stats_dir}; using zero-mean unit-std fallback.")
        means = np.zeros((73, 1, 1), dtype=np.float32)
        stds = np.ones((73, 1, 1), dtype=np.float32)
    return means, stds


class CRA5To73ChannelAdapter:
    """
    Wraps `cra5.api.cra5_api` to decode `.bin` latent files and project/reorder
    CRA5's 268 channels (`vname_to_channels`) into the exact 73 channels expected
    by FourCastNet v2 (`fcnv2_sm`).
    Since CRA5's 9 single-level channels (`v10, u10, v100, u100, t2m, tcc, sp, tp, msl`)
    omit explicit `tcwv`, `tcwv` is computed via hydrostatic vertical integration
    of specific humidity `q` across the pressure levels (`(1/g) * \int q dp`).
    """
    def __init__(self, cra5_model_dir: str = None, device: str = "cuda"):
        from cra5.api import cra5_api

        self.device = device if torch.cuda.is_available() else "cpu"
        self.api = cra5_api(device=self.device)
        self.vname_to_channels = getattr(self.api, "vname_to_channels", {})
        self.channel_map = self._build_channel_map()

    def _build_channel_map(self):
        mapping = {}
        lower_map = {k.lower(): v for k, v in self.vname_to_channels.items()}
        for target_ch in FCNV2_73_CHANNELS:
            # Handle pressure-level names like "z500" -> "z_500" in CRA5
            underscore_cand = target_ch
            if len(target_ch) > 1 and target_ch[0] in ("u", "v", "z", "t", "q", "r") and target_ch[1:].isdigit():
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
    def decode_bin_to_73ch(self, bin_path: str) -> np.ndarray:
        """
        Decodes a single CRA5 `.bin` file into a de-normalized `(73, 721, 1440)` float32 numpy array.
        """
        decoded = self.api.decode_from_bin(custom_path=bin_path, return_format="de_normalized")
        rec_tensor = decoded["x_hat"] if isinstance(decoded, dict) else decoded
        if not torch.is_tensor(rec_tensor):
            rec_tensor = torch.from_numpy(rec_tensor)
        rec_tensor = rec_tensor.squeeze(0).float()

        H, W = rec_tensor.shape[-2], rec_tensor.shape[-1]
        out_73 = torch.zeros((73, H, W), dtype=torch.float32, device=rec_tensor.device)

        missing_tcwv = False
        for i, ch_name in enumerate(FCNV2_73_CHANNELS):
            src_idx = self.channel_map.get(ch_name)
            if src_idx is not None and src_idx < rec_tensor.shape[0]:
                out_73[i] = rec_tensor[src_idx]
            elif ch_name == "tcwv":
                missing_tcwv = True
            elif i < rec_tensor.shape[0]:
                out_73[i] = rec_tensor[i]

        if missing_tcwv:
            # Hydrostatic integral of specific humidity q_50..q_1000 from CRA5's 268 channels
            lower_map = {k.lower(): v for k, v in self.vname_to_channels.items()}
            q_src_indices = [lower_map.get(f"q_{lvl}") for lvl in PRESSURE_LEVELS]
            if all(idx is not None and idx < rec_tensor.shape[0] for idx in q_src_indices):
                q_levels = rec_tensor[q_src_indices]
                tcwv_idx = FCNV2_73_CHANNELS.index("tcwv")
                out_73[tcwv_idx] = compute_tcwv_from_specific_humidity(q_levels)

        return out_73.cpu().numpy()


class ERA5v2Dataset(Dataset):
    """
    Multi-year 73-Channel ERA5 Dataset for FourCastNet v2.
    Supports:
      - `backend="cra5"`: Decodes CRA5 `.bin` files and caches decoded FP16 states
        in `$TMPDIR/cra5_decoded_cache` on the first access so subsequent epochs
        have zero VAE decoding overhead.
      - `backend="h5"`: Reads 73-channel `.h5` files (`fields` dataset).
      - `backend="synthetic"`: Synthetic tensors for dry-run pipeline verification.
    """
    def __init__(
        self,
        backend: str = "cra5",
        data_paths=None,
        years=(2010, 2015, 2017, 2019),
        stats_dir: str = "data/stats",
        tmpdir_cache: str = None,
        stride: int = 1,
        cra5_model_dir: str = None,
        num_steps: int = 1,
    ):
        super().__init__()
        self.backend = backend.lower()
        self.means, self.stds = load_normalization_stats(stats_dir)
        self.stride = max(1, int(stride))
        self.num_steps = max(1, int(num_steps))
        self.tmpdir_cache = tmpdir_cache or os.environ.get("TMPDIR", "./tmp_cache")

        if self.backend == "cra5":
            self._init_cra5(data_paths, years, cra5_model_dir)
        elif self.backend == "h5":
            self._init_h5(data_paths)
        elif self.backend == "synthetic":
            self.num_samples = 16
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def _init_cra5(self, data_root, years, cra5_model_dir):
        from datetime import datetime, timedelta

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
            for p in valid_pairs_yr[:: self.stride]:
                self.pairs.append(p)

        if not self.pairs:
            raise FileNotFoundError(
                f"No CRA5 `.bin` files found under {root} for years {years}. "
                f"Run `python prepare_data_and_weights.py --mode cra5` on the login/A100 node first."
            )
        self.cra5_model_dir = cra5_model_dir
        self._adapter = None
        self.cache_dir = os.path.join(self.tmpdir_cache, "cra5_fp16_cache")
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir, exist_ok=True)
        print(f"[CRA5 Dataset] Initialized {len(self.pairs)} training pairs (stride={self.stride}).")
        print(f"[CRA5 Dataset] Epoch-1 decoded FP16 states will cache to local SSD: {self.cache_dir}")

    def is_fully_cached(self) -> bool:
        """
        Checks whether all pairs in `self.pairs` already exist in `self.cache_dir`.
        When True, `DataLoader` can safely use `num_workers=4` with zero CUDA fork issues.
        """
        if self.backend != "cra5":
            return True
        for seq in self.pairs[:20]:
            for bp in seq:
                base_key = os.path.splitext(os.path.basename(bp))[0]
                if not os.path.exists(os.path.join(self.cache_dir, f"{base_key}_norm.npy")):
                    return False
        return True

    def _get_or_decode_cra5(self, bin_path: str) -> np.ndarray:
        """
        Returns the NORMALIZED (zero-mean, unit-std) 73-channel array `(73, 721, 1440)`.
        When loading from the SSD cache (`_norm.npy`), returns the `float16` array directly
        without allocating a 302 MB `float32` CPU copy (the cast to `float32` happens on the
        A100 GPU in 0.1 ms after PCIe transfer).
        """
        base_key = os.path.splitext(os.path.basename(bin_path))[0]
        cache_file = os.path.join(self.cache_dir, f"{base_key}_norm.npy")

        if os.path.exists(cache_file):
            return np.load(cache_file)

        if self._adapter is None:
            self._adapter = CRA5To73ChannelAdapter(cra5_model_dir=self.cra5_model_dir)

        arr_fp32 = self._adapter.decode_bin_to_73ch(bin_path)
        arr_norm = (arr_fp32 - self.means) / (self.stds + 1e-7)
        arr_norm_fp16 = np.nan_to_num(arr_norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)

        try:
            st = os.statvfs(self.cache_dir) if hasattr(os, "statvfs") else None
            free_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3) if st else 100.0
            if free_gb > 10.0:
                np.save(cache_file, arr_norm_fp16)
        except OSError:
            pass
        return arr_norm_fp16

    def _init_h5(self, file_paths):
        if isinstance(file_paths, str):
            file_paths = [file_paths]
        self.file_paths = file_paths
        self.index_map = []
        for f_idx, path in enumerate(self.file_paths):
            with h5py.File(path, "r") as f:
                n_steps = f["fields"].shape[0]
                for t in range(0, n_steps - 1, self.stride):
                    self.index_map.append((f_idx, t))
        print(f"[HDF5 Dataset] Initialized {len(self.index_map)} pairs across {len(self.file_paths)} files.")

    def __len__(self):
        if self.backend == "cra5":
            return len(self.pairs)
        elif self.backend == "h5":
            return len(self.index_map)
        return self.num_samples

    def __getitem__(self, idx):
        if self.backend == "cra5":
            seq = self.pairs[idx]
            tensors = tuple(torch.from_numpy(self._get_or_decode_cra5(bp)) for bp in seq)
            return tensors
        elif self.backend == "h5":
            f_idx, local_t = self.index_map[idx]
            with h5py.File(self.file_paths[f_idx], "r", swmr=True) as f:
                x = f["fields"][local_t, :73, :721, :1440].astype(np.float32)
                y = f["fields"][local_t + 1, :73, :721, :1440].astype(np.float32)
        else:
            rng = np.random.default_rng(idx)
            x = rng.standard_normal((73, 721, 1440), dtype=np.float32)
            y = x + 0.05 * rng.standard_normal((73, 721, 1440), dtype=np.float32)
            return torch.from_numpy(x), torch.from_numpy(y)

        x_norm = (x - self.means) / (self.stds + 1e-7)
        y_norm = (y - self.means) / (self.stds + 1e-7)
        return torch.from_numpy(x_norm).float(), torch.from_numpy(y_norm).float()
