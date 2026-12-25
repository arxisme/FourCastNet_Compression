"""
utils/channels_and_metrics_v3.py
================================
Canonical 72-channel variable ordering for FourCastNet v3 (`nvidia/fourcastnet3`),
hydrostatic TCWV fallback, latitude-weighted deterministic/KD losses, and
probabilistic ensemble metrics (Spatial CRPS, Spectral CRPS, Spread-Skill Ratio,
Ensemble-Mean RMSE, and 2D-Climatology ACC) on the 721 x 1440 equiangular grid.
"""

import torch

# ------------------------------------------------------------------------------
# 1. Canonical 72-Channel Ordering for FourCastNet v3 (`nvidia/fourcastnet3`)
# ------------------------------------------------------------------------------
PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

SURFACE_CHANNELS = [
    "u10m",   # 0: 10m U wind component
    "v10m",   # 1: 10m V wind component
    "u100m",  # 2: 100m U wind component
    "v100m",  # 3: 100m V wind component
    "t2m",    # 4: 2m temperature
    "msl",    # 5: Mean sea level pressure (Note: FCN3 omits `sp`)
    "tcwv",   # 6: Total column water vapor
]

# Note: FCN3 uses specific humidity `q` (NOT relative humidity `r` as in FCNv2)
UPPER_AIR_VARS = ["u", "v", "z", "t", "q"]

FCN3_72_CHANNELS = SURFACE_CHANNELS + [
    f"{var}{level}" for var in UPPER_AIR_VARS for level in PRESSURE_LEVELS
]

assert len(FCN3_72_CHANNELS) == 72, f"Expected 72 channels, got {len(FCN3_72_CHANNELS)}"

# Auxiliary channel names matching `nvidia/fourcastnet3/config.json`
FCN3_AUX_CHANNELS = [
    "xzen",
    "xnoise0", "xnoise1", "xnoise2", "xnoise3",
    "xnoise4", "xnoise5", "xnoise6", "xnoise7",
    "xoro", "xlsml", "xlsms",
]
assert len(FCN3_AUX_CHANNELS) == 12

# Key evaluation variables matching FourCastNet v1/v2 papers
EVAL_VARIABLES = ["z500", "t850", "t2m", "u10m", "v10m"]
EVAL_VAR_INDICES = {name: FCN3_72_CHANNELS.index(name) for name in EVAL_VARIABLES}

# Mapping between FCN3 channel names and CRA5 / ARCO-ERA5 token names
CRA5_CHANNEL_ALIASES = {
    "u10m": ["u10", "u10m", "10m_u_component_of_wind"],
    "v10m": ["v10", "v10m", "10m_v_component_of_wind"],
    "u100m": ["u100", "u100m", "100m_u_component_of_wind"],
    "v100m": ["v100", "v100m", "100m_v_component_of_wind"],
    "t2m": ["t2m", "2m_temperature"],
    "msl": ["msl", "mean_sea_level_pressure"],
    "tcwv": ["tcwv", "total_column_water_vapour", "total_column_water_vapor"],
}


def compute_tcwv_from_specific_humidity(q_levels_tensor, levels_hpa=PRESSURE_LEVELS):
    r"""
    Hydrostatic approximation of Total Column Water Vapor (TCWV, kg/m^2)
    from specific humidity q(p) across the 13 pressure levels:
        TCWV = (1 / g) * \int_{p_top}^{p_bottom} q(p) dp
    """
    g = 9.80665
    p_pa = torch.tensor(levels_hpa, dtype=q_levels_tensor.dtype, device=q_levels_tensor.device) * 100.0
    dp = p_pa[1:] - p_pa[:-1]
    view_shape = [-1] + [1] * (q_levels_tensor.ndim - 1)
    dp = dp.view(*view_shape)
    q_mid = 0.5 * (q_levels_tensor[:-1] + q_levels_tensor[1:])
    return torch.sum(q_mid * dp, dim=0) / g


# ------------------------------------------------------------------------------
# 2. Latitude Weights & Deterministic / Paired-Noise KD Losses
# ------------------------------------------------------------------------------
def get_latitude_weights(num_lats=721, device="cpu", dtype=torch.float32):
    lats = torch.linspace(90.0, -90.0, num_lats, device=device, dtype=torch.float32)
    weights = torch.cos(torch.deg2rad(lats))
    weights = weights / weights.mean()
    return weights.view(1, 1, num_lats, 1).to(dtype)


def latitude_weighted_mse(pred, target):
    """Latitude-weighted MSE across all 72 channels and spatial grid."""
    w = get_latitude_weights(num_lats=pred.shape[-2], device=pred.device, dtype=pred.dtype)
    return (((pred - target) ** 2) * w).mean()


def paired_noise_kd_loss(student_pred, teacher_pred, true_target, alpha=0.85):
    """
    Paired-Noise Knowledge Distillation loss for FourCastNet v3:
    Both student and teacher receive the exact same (u_n, a_n, z_n), so their
    stochastic realizations are aligned sample-for-sample at E=1 cost:
        L_total = alpha * L_lat_MSE(student, teacher) + (1 - alpha) * L_lat_MSE(student, truth)
    """
    true_loss = latitude_weighted_mse(student_pred, true_target)
    teacher_loss = latitude_weighted_mse(student_pred, teacher_pred)
    total_loss = alpha * teacher_loss + (1.0 - alpha) * true_loss
    return total_loss, true_loss, teacher_loss


# ------------------------------------------------------------------------------
# 3. Probabilistic Ensemble Losses (Spatial CRPS + Spectral CRPS)
# ------------------------------------------------------------------------------
def spatial_crps_loss(ensemble_preds, target):
    """
    Unbiased (fair) latitude-weighted Spatial CRPS (skill-spread formulation):
        CRPS(F, y) = (1/M) sum_m |x_m - y| - (1 / (2 M (M - 1))) sum_{m, m'} |x_m - x_{m'}|

    Parameters
    ----------
    ensemble_preds : torch.Tensor
        Shape (E, B, C, H, W) with E >= 2 ensemble members.
    target : torch.Tensor
        Shape (B, C, H, W).
    """
    E = ensemble_preds.shape[0]
    w = get_latitude_weights(num_lats=target.shape[-2], device=target.device, dtype=torch.float32)

    preds_f = ensemble_preds.float()
    tgt_f = target.float().unsqueeze(0)  # (1, B, C, H, W)

    # Skill term: mean |x_m - y|
    skill = torch.abs(preds_f - tgt_f).mean(dim=0)  # (B, C, H, W)

    if E == 1:
        return (skill * w).mean()

    # Fair spread term: (1 / (2 E (E - 1))) * sum_{i != j} |x_i - x_j|
    # Computed via sorted order statistics in O(E log E) without O(E^2) memory!
    sorted_preds, _ = torch.sort(preds_f, dim=0)  # (E, B, C, H, W)
    idx = torch.arange(E, device=preds_f.device, dtype=torch.float32).view(E, 1, 1, 1, 1)
    # sum_{i<j} (x_(j) - x_(i)) = sum_k (2k - E + 1) * x_(k)
    spread = ((2.0 * idx - E + 1.0) * sorted_preds).sum(dim=0) / (E * (E - 1))

    crps = skill - spread
    return (crps * w).mean()


def spectral_crps_loss(ensemble_preds, target, sht_module):
    """
    Spectral CRPS matching FCN3's composite loss (`relative_weight=0.1`):
    Applies RealSHT to transform (E, B, C, H, W) and (B, C, H, W) into spherical
    harmonic coefficients and computes fair skill-spread CRPS on complex amplitudes.
    """
    E, B, C, H, W = ensemble_preds.shape
    with torch.amp.autocast(device_type=ensemble_preds.device.type, enabled=False):
        preds_spec = sht_module(ensemble_preds.float().reshape(E * B, C, H, W))
        preds_spec = preds_spec.reshape(E, B, C, *preds_spec.shape[-2:])
        tgt_spec = sht_module(target.float()).unsqueeze(0)  # (1, B, C, lmax, mmax)

        skill = torch.abs(preds_spec - tgt_spec).mean(dim=0)  # (B, C, lmax, mmax)
        if E == 1:
            return skill.mean()

        # Pairwise L2 distance in complex plane across small ensemble E (e.g. E=2..4)
        spread = torch.zeros_like(skill)
        for i in range(E):
            for j in range(i + 1, E):
                spread = spread + torch.abs(preds_spec[i] - preds_spec[j])
        spread = spread / (E * (E - 1))

        return (skill - spread).mean()


# ------------------------------------------------------------------------------
# 4. Evaluation Metrics (Physical Units: RMSE, ACC, Spread-Skill, CRPS)
# ------------------------------------------------------------------------------
def compute_weighted_rmse(pred_phys, target_phys):
    if pred_phys.ndim == 2:
        pred_phys = pred_phys.unsqueeze(0)
        target_phys = target_phys.unsqueeze(0)
    w = get_latitude_weights(num_lats=pred_phys.shape[-2], device=pred_phys.device, dtype=torch.float32).squeeze(0)
    sq_err = (pred_phys.float() - target_phys.float()) ** 2
    mse_per_sample = (sq_err * w).mean(dim=(-2, -1))
    return torch.sqrt(mse_per_sample).mean().item()


def compute_weighted_acc(pred_phys, target_phys, clim_phys):
    if pred_phys.ndim == 2:
        pred_phys = pred_phys.unsqueeze(0)
        target_phys = target_phys.unsqueeze(0)
    if clim_phys.ndim == 2:
        clim_phys = clim_phys.unsqueeze(0)
    w = get_latitude_weights(num_lats=pred_phys.shape[-2], device=pred_phys.device, dtype=torch.float32).squeeze(0)
    pred_anom = pred_phys.float() - clim_phys.float()
    true_anom = target_phys.float() - clim_phys.float()
    num = (w * pred_anom * true_anom).sum(dim=(-2, -1))
    den = torch.sqrt(
        (w * (pred_anom ** 2)).sum(dim=(-2, -1)) * (w * (true_anom ** 2)).sum(dim=(-2, -1)) + 1e-12
    )
    return (num / den).mean().item()


def compute_ensemble_metrics(ens_phys, target_phys, clim_phys=None):
    """
    Computes probabilistic ensemble metrics for a single variable field.
    ens_phys: (E, H, W) physical units
    target_phys: (H, W) physical units
    clim_phys: optional (H, W) physical units
    """
    E = ens_phys.shape[0]
    w = get_latitude_weights(num_lats=target_phys.shape[-2], device=target_phys.device, dtype=torch.float32).squeeze(0).squeeze(0)

    ens_mean = ens_phys.float().mean(dim=0)
    rmse = compute_weighted_rmse(ens_mean, target_phys)

    # Unbiased ensemble spread: sqrt(E/(E-1) * mean_lat(var))
    if E > 1:
        ens_var = ens_phys.float().var(dim=0, unbiased=True)
        spread = torch.sqrt((ens_var * w).mean()).item()
        ssr = spread / max(rmse, 1e-12)
    else:
        spread = 0.0
        ssr = 0.0

    # Fair spatial CRPS in physical units
    sorted_e, _ = torch.sort(ens_phys.float(), dim=0)
    skill = torch.abs(ens_phys.float() - target_phys.float().unsqueeze(0)).mean(dim=0)
    if E > 1:
        idx = torch.arange(E, device=ens_phys.device, dtype=torch.float32).view(E, 1, 1)
        crps_spread = ((2.0 * idx - E + 1.0) * sorted_e).sum(dim=0) / (E * (E - 1))
        crps = ((skill - crps_spread) * w).mean().item()
    else:
        crps = (skill * w).mean().item()

    acc = compute_weighted_acc(ens_mean, target_phys, clim_phys) if clim_phys is not None else float("nan")
    return {
        "rmse": rmse,
        "acc": acc,
        "spread": spread,
        "ssr": ssr,
        "crps": crps,
    }
