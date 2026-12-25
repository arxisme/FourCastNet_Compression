"""
utils/channels_and_metrics.py
=============================
Defines the canonical 73-channel variable ordering for FourCastNet v2 (fcnv2_sm),
hydrostatic derivation for Total Column Water Vapor (tcwv) if absent in compressed
archives, and latitude-weighted meteorological metrics (RMSE, ACC, and KD loss)
on the 721 x 1440 (0.25-degree) global equiangular grid.
"""

import numpy as np
import torch

# ------------------------------------------------------------------------------
# 1. Canonical 73-Channel Ordering for FourCastNet v2 (fcnv2_sm / Earth2MIP)
# ------------------------------------------------------------------------------
PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

SURFACE_CHANNELS = [
    "u10m",   # 0: 10m U wind component
    "v10m",   # 1: 10m V wind component
    "u100m",  # 2: 100m U wind component
    "v100m",  # 3: 100m V wind component
    "t2m",    # 4: 2m temperature
    "sp",     # 5: Surface pressure
    "msl",    # 6: Mean sea level pressure
    "tcwv",   # 7: Total column water vapor
]

UPPER_AIR_VARS = ["u", "v", "z", "t", "r"]  # 5 vars x 13 pressure levels = 65 channels (r = relative humidity)

FCNV2_73_CHANNELS = SURFACE_CHANNELS + [
    f"{var}{level}" for var in UPPER_AIR_VARS for level in PRESSURE_LEVELS
]

assert len(FCNV2_73_CHANNELS) == 73, f"Expected 73 channels, got {len(FCNV2_73_CHANNELS)}"

# Key evaluation variables matching FourCastNet v1 paper (Z500, T850, T2M, U10, V10)
EVAL_VARIABLES = ["z500", "t850", "t2m", "u10m", "v10m"]
EVAL_VAR_INDICES = {name: FCNV2_73_CHANNELS.index(name) for name in EVAL_VARIABLES}

# Mapping between FCNv2 channel names and CRA5 / ARCO-ERA5 token names
CRA5_CHANNEL_ALIASES = {
    "u10m": ["u10", "u10m", "10m_u_component_of_wind"],
    "v10m": ["v10", "v10m", "10m_v_component_of_wind"],
    "u100m": ["u100", "u100m", "100m_u_component_of_wind"],
    "v100m": ["v100", "v100m", "100m_v_component_of_wind"],
    "t2m": ["t2m", "2m_temperature"],
    "sp": ["sp", "surface_pressure"],
    "msl": ["msl", "mean_sea_level_pressure"],
    "tcwv": ["tcwv", "total_column_water_vapour", "total_column_water_vapor"],
}


def compute_tcwv_from_specific_humidity(q_levels_tensor, levels_hpa=PRESSURE_LEVELS):
    r"""
    Hydrostatic approximation of Total Column Water Vapor (TCWV, kg/m^2)
    from specific humidity q(p) across the 13 pressure levels:
        TCWV = (1 / g) * \int_{p_top}^{p_bottom} q(p) dp
    Used as a physically consistent fallback if a compressed dataset (e.g. a CRA5 subset)
    omits explicit surface `tcwv`.
    """
    g = 9.80665  # m/s^2
    # Convert hPa to Pa
    p_pa = torch.tensor(levels_hpa, dtype=q_levels_tensor.dtype, device=q_levels_tensor.device) * 100.0
    dp = p_pa[1:] - p_pa[:-1]  # shape: (12,)
    view_shape = [-1] + [1] * (q_levels_tensor.ndim - 1)
    dp = dp.view(*view_shape)
    q_mid = 0.5 * (q_levels_tensor[:-1] + q_levels_tensor[1:])
    tcwv = torch.sum(q_mid * dp, dim=0) / g
    return tcwv


# ------------------------------------------------------------------------------
# 2. Latitude Weighting & Loss / Evaluation Metrics (721 x 1440 Grid)
# ------------------------------------------------------------------------------
def get_latitude_weights(num_lats=721, device="cpu", dtype=torch.float32):
    """
    Computes normalized cosine-latitude area weights for an equiangular grid
    spanning +90 deg to -90 deg.
    """
    lats = torch.linspace(90.0, -90.0, num_lats, device=device, dtype=torch.float32)
    weights = torch.cos(torch.deg2rad(lats))
    # Prevent exact zero at poles and normalize so mean weight == 1.0
    weights = weights / weights.mean()
    return weights.view(1, 1, num_lats, 1).to(dtype)


def latitude_weighted_mse(pred, target):
    """
    Latitude-weighted Mean Squared Error across all 73 channels and spatial grid.
    """
    num_lats = pred.shape[-2]
    weights = get_latitude_weights(num_lats=num_lats, device=pred.device, dtype=pred.dtype)
    loss = (pred - target) ** 2
    return (loss * weights).mean()


def knowledge_distillation_loss(student_pred, teacher_pred, true_target, alpha=0.7):
    """
    Knowledge Distillation loss combining soft Teacher targets and ground-truth ERA5:
        L_total = alpha * L_KD(Student, Teacher) + (1 - alpha) * L_GT(Student, True)
    Note: alpha=0.7 corresponds to a 3.5:1 ratio; you can also pass alpha_scale=7.0
    in Unnormalized formulation L_GT + 7.0 * L_KD (equivalent to alpha = 7/8 = 0.875).
    """
    true_loss = latitude_weighted_mse(student_pred, true_target)
    teacher_loss = latitude_weighted_mse(student_pred, teacher_pred)
    total_loss = (alpha * teacher_loss) + ((1.0 - alpha) * true_loss)
    return total_loss, true_loss, teacher_loss


def compute_weighted_rmse(pred_phys, target_phys):
    """
    Computes latitude-weighted Root Mean Square Error (RMSE) in physical units.
    pred_phys, target_phys: shape (B, H, W) or (H, W).
    """
    if pred_phys.ndim == 2:
        pred_phys = pred_phys.unsqueeze(0)
        target_phys = target_phys.unsqueeze(0)
    num_lats = pred_phys.shape[-2]
    w = get_latitude_weights(num_lats=num_lats, device=pred_phys.device, dtype=torch.float32).squeeze(0)
    sq_err = (pred_phys.float() - target_phys.float()) ** 2
    mse_per_sample = (sq_err * w).mean(dim=(-2, -1))
    return torch.sqrt(mse_per_sample).mean().item()


def compute_weighted_acc(pred_phys, target_phys, clim_phys):
    """
    Computes latitude-weighted Anomaly Correlation Coefficient (ACC).
    pred_phys, target_phys: shape (B, H, W) or (H, W)
    clim_phys: shape (H, W) or (1, H, W) climatological time-mean in physical units.
    """
    if pred_phys.ndim == 2:
        pred_phys = pred_phys.unsqueeze(0)
        target_phys = target_phys.unsqueeze(0)
    if clim_phys.ndim == 2:
        clim_phys = clim_phys.unsqueeze(0)

    num_lats = pred_phys.shape[-2]
    w = get_latitude_weights(num_lats=num_lats, device=pred_phys.device, dtype=torch.float32).squeeze(0)

    pred_anom = pred_phys.float() - clim_phys.float()
    true_anom = target_phys.float() - clim_phys.float()

    num = (w * pred_anom * true_anom).sum(dim=(-2, -1))
    den = torch.sqrt(
        (w * (pred_anom ** 2)).sum(dim=(-2, -1)) * (w * (true_anom ** 2)).sum(dim=(-2, -1)) + 1e-12
    )
    return (num / den).mean().item()
