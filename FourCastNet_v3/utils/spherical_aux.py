"""
utils/spherical_aux.py
======================
Generates the 12 auxiliary input channels required by FourCastNet v3 (`nvidia/fourcastnet3`):
  1. `xzen` (1 ch): Cosine solar zenith angle on the 721 x 1440 equiangular grid for a given UTC datetime.
  2. `xnoise0..xnoise7` (8 ch): Spherical diffusion noise sampled via `torch_harmonics.InverseRealSHT`
     with diffusion times `kT` from `config.json`.
  3. `xoro`, `xlsml`, `xlsms` (3 ch): Static orography, land mask, and sea mask loaded from
     `nvidia/fourcastnet3` (`orography.nc`, `land_mask.nc`).
"""

import math
import os
from datetime import datetime, timezone
import numpy as np
import torch


DEFAULT_NOISE_KT = [
    3.0806e-05,
    0.00012322,
    0.00049289,
    0.0019716,
    0.0078862,
    0.031545,
    0.12618,
    0.50472,
]


def compute_cos_zenith_angle(
    dt: datetime,
    nlat: int = 721,
    nlon: int = 1440,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Computes cosine of the solar zenith angle on the 721 x 1440 equiangular grid
    (lat: +90 -> -90 deg, lon: 0 -> 360 deg, endpoint=False), clipped to [0, 1]
    consistent with Makani/Earth-2 solar insolation forcing.
    Returns shape (1, nlat, nlon).
    """
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)

    day_of_year = dt.timetuple().tm_yday
    hour_utc = dt.hour + dt.minute / 60.0 + dt.second / 3600.0

    # Fractional year in radians
    gamma = 2.0 * math.pi / 365.25 * (day_of_year - 1 + (hour_utc - 12.0) / 24.0)

    # Solar declination angle (Spencer formula)
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )

    # Equation of time (minutes)
    eq_time = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )

    lats = torch.linspace(90.0, -90.0, nlat, device=device, dtype=torch.float32) * (math.pi / 180.0)
    lons = torch.linspace(0.0, 360.0 - 360.0 / nlon, nlon, device=device, dtype=torch.float32)

    # Hour angle in radians
    time_offset = eq_time + 4.0 * lons  # minutes
    true_solar_time = hour_utc * 60.0 + time_offset
    hour_angle = ((true_solar_time / 4.0) - 180.0) * (math.pi / 180.0)

    sin_lat = torch.sin(lats).unsqueeze(1)
    cos_lat = torch.cos(lats).unsqueeze(1)
    cos_ha = torch.cos(hour_angle).unsqueeze(0)

    cos_z = sin_lat * math.sin(decl) + cos_lat * math.cos(decl) * cos_ha
    cos_z = torch.clamp(cos_z, min=0.0)
    return cos_z.unsqueeze(0).to(dtype)


class SphericalDiffusionNoiseSampler:
    """
    Samples multi-scale spherical diffusion noise `z_n` of shape `(B, 8, nlat, nlon)`
    by filtering Gaussian white noise in spherical harmonic space with heat kernel
    `exp(-kT * l * (l + 1))` and normalizing to unit variance per channel.
    """

    def __init__(
        self,
        nlat: int = 721,
        nlon: int = 1440,
        kT_list=None,
        sigma: float = 1.0,
        centered: bool = True,
        device: str = "cuda",
    ):
        self.nlat = nlat
        self.nlon = nlon
        self.kT_list = list(kT_list) if kT_list is not None else list(DEFAULT_NOISE_KT)
        self.n_channels = len(self.kT_list)
        self.sigma = float(sigma)
        self.centered = bool(centered)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Try using torch_harmonics InverseRealSHT for true spherical diffusion noise
        self.isht = None
        try:
            import torch_harmonics as th

            self.lmax = nlat
            self.mmax = nlat
            self.isht = th.InverseRealSHT(nlat, nlon, lmax=self.lmax, mmax=self.mmax, grid="equiangular").to(
                self.device
            )
            ell = torch.arange(self.lmax, device=self.device, dtype=torch.float32)
            # Precompute sqrt(exp(-kT * l * (l + 1))) per noise channel: (C, lmax, 1)
            kt = torch.tensor(self.kT_list, device=self.device, dtype=torch.float32).view(-1, 1, 1)
            lam = (ell * (ell + 1.0)).view(1, -1, 1)
            self.spectral_filter = torch.exp(-0.5 * kt * lam)
            if self.centered:
                self.spectral_filter[:, 0, :] = 0.0
        except ImportError:
            self.isht = None

    @torch.no_grad()
    def sample(self, batch_size: int = 1, generator: torch.Generator = None, dtype=torch.float32) -> torch.Tensor:
        if self.isht is not None:
            # Sample complex Gaussian spectral coefficients
            real = torch.randn(
                (batch_size, self.n_channels, self.lmax, self.mmax),
                device=self.device,
                dtype=torch.float32,
                generator=generator,
            )
            imag = torch.randn(
                (batch_size, self.n_channels, self.lmax, self.mmax),
                device=self.device,
                dtype=torch.float32,
                generator=generator,
            )
            imag[..., 0] = 0.0  # m=0 modes are purely real
            coeffs = torch.complex(real, imag) * self.spectral_filter.unsqueeze(0)
            noise = self.isht(coeffs)
        else:
            # Fallback for CPU dry-run without torch_harmonics installed
            noise = torch.randn(
                (batch_size, self.n_channels, self.nlat, self.nlon),
                device=self.device,
                dtype=torch.float32,
                generator=generator,
            )

        if self.centered:
            noise = noise - noise.mean(dim=(-2, -1), keepdim=True)
        std = noise.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        noise = (noise / std) * self.sigma
        return noise.to(dtype)


def load_static_aux_channels(aux_dir: str, nlat: int = 721, nlon: int = 1440) -> torch.Tensor:
    """
    Loads static `[xoro, xlsml, xlsms]` of shape `(3, nlat, nlon)` from pre-converted
    `static_aux_3ch.npy` (preferred, zero NetCDF dependency) or `orography.nc` / `land_mask.nc`.
    Falls back to zeros if files are absent (e.g., synthetic smoke tests).
    """
    npy_path = os.path.join(aux_dir, "static_aux_3ch_makani.npy")
    if os.path.exists(npy_path):
        arr = np.load(npy_path).astype(np.float32)
        return torch.from_numpy(arr[:, :nlat, :nlon])

    oro_path = os.path.join(aux_dir, "orography.nc")
    lsm_path = os.path.join(aux_dir, "land_mask.nc")

    oro = np.zeros((nlat, nlon), dtype=np.float32)
    lsm = np.zeros((nlat, nlon), dtype=np.float32)

    if os.path.exists(oro_path):
        try:
            import h5py
            with h5py.File(oro_path, "r") as f:
                key = "Z" if "Z" in f else list(f.keys())[0]
                arr = np.array(f[key][0, :, :], dtype=np.float32)
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-12)
            arr = (arr - arr.mean()) / (arr.std() + 1e-6)
            oro = arr[:nlat, :nlon]
        except Exception as e:
            print(f"[Warning] Could not read {oro_path}: {e}")

    if os.path.exists(lsm_path):
        try:
            import h5py
            with h5py.File(lsm_path, "r") as f:
                key = "LSM" if "LSM" in f else list(f.keys())[0]
                arr = np.array(f[key][0, :, :], dtype=np.float32)
            lsm = arr[:nlat, :nlon]
        except Exception as e:
            print(f"[Warning] Could not read {lsm_path}: {e}")

    # Match Makani preprocessor_helpers.py (`landmask_preprocessing == "floor"` -> one_hot: [sea, land])
    lsm_bin = np.floor(np.clip(lsm, 0.0, 1.0)).astype(np.float32)
    sea_bin = 1.0 - lsm_bin
    static_3 = np.stack([oro, sea_bin, lsm_bin], axis=0)
    return torch.from_numpy(static_3)


def assemble_fcn3_input(
    weather_norm: torch.Tensor,
    cos_zenith: torch.Tensor,
    noise_8: torch.Tensor,
    static_3: torch.Tensor,
) -> torch.Tensor:
    """
    Concatenates the 72 normalized weather channels with the 12 auxiliary channels
    in the exact order expected by `nvidia/fourcastnet3`:
      [72 weather, 1 xzen, 8 xnoise, 3 static (xoro, xlsml, xlsms)] -> (B, 84, H, W).
    """
    B = weather_norm.shape[0]
    if cos_zenith.ndim == 3:
        cos_zenith = cos_zenith.unsqueeze(0).expand(B, -1, -1, -1)
    if static_3.ndim == 3:
        static_3 = static_3.unsqueeze(0).expand(B, -1, -1, -1)
    return torch.cat(
        [
            weather_norm,
            cos_zenith.to(device=weather_norm.device, dtype=weather_norm.dtype),
            noise_8.to(device=weather_norm.device, dtype=weather_norm.dtype),
            static_3.to(device=weather_norm.device, dtype=weather_norm.dtype),
        ],
        dim=1,
    )
