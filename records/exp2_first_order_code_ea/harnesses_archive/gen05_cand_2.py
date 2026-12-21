"""Autonomously synthesized ERA5 D2 wind Harness: gen5_cand2."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen5_cand2",
    "wind_weight": 0.025600,
    "gate_width": 0.5000,
    "operators": ["scalar_speed_underestimation_p95", "spatial_shear_gradient", "overshoot_asymmetric_guard"],
    "description": "w=0.0256; gate=0.50m/s; ops=scalar_speed_underestimation_p95+spatial_shear_gradient+overshoot_asymmetric_guard",
}


def compute_auxiliary_loss(pred, target, hidden_valid, month, area, ctx):
    wind_idx = list(ctx["wind_idx"])
    selected = hidden_valid[:, wind_idx].all(dim=1)
    p = pred[:, wind_idx].float() * ctx["wind_std"] + ctx["wind_mean"]
    t = target[:, wind_idx].float() * ctx["wind_std"] + ctx["wind_mean"]
    p_speed = torch.linalg.vector_norm(p, dim=1)
    t_speed = torch.linalg.vector_norm(t, dim=1)
    scale = ctx["wind_scale"]
    p95 = ctx["grid_p95"][month.to(device=pred.device)]
    gate = torch.sigmoid((t_speed - p95) / 0.5000)
    shortfall = torch.where(selected, t_speed - p_speed, 0.0).relu() / scale
    total_term = shortfall.square()
    overshoot = (torch.where(selected, p_speed - t_speed, 0.0).relu() / scale - 0.0500).relu()
    total_term = total_term + 0.2070 * overshoot.square()
    dx_err = ((p[:, :, :, 1:] - p[:, :, :, :-1]) - (t[:, :, :, 1:] - t[:, :, :, :-1])) / scale
    dy_err = ((p[:, :, 1:, :] - p[:, :, :-1, :]) - (t[:, :, 1:, :] - t[:, :, :-1, :])) / scale
    sel_x = selected[:, :, 1:] & selected[:, :, :-1]
    sel_y = selected[:, 1:, :] & selected[:, :-1, :]
    shear_field = torch.zeros_like(total_term)
    shear_field[:, :, 1:] = shear_field[:, :, 1:] + torch.where(sel_x, dx_err.square().sum(dim=1), 0.0)
    shear_field[:, 1:, :] = shear_field[:, 1:, :] + torch.where(sel_y, dy_err.square().sum(dim=1), 0.0)
    total_term = total_term + 0.2590 * shear_field
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
