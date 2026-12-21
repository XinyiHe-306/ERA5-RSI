"""Autonomously synthesized ERA5 D2 wind Harness: gen10_cand2."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen10_cand2",
    "wind_weight": 0.010000,
    "gate_width": 0.4250,
    "operators": ["scalar_speed_underestimation_p95", "boundary_layer_coupling", "spatial_shear_gradient"],
    "description": "w=0.0100; gate=0.42m/s; ops=scalar_speed_underestimation_p95+boundary_layer_coupling+spatial_shear_gradient",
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
    gate = torch.sigmoid((t_speed - p95) / 0.4250)
    shortfall = torch.where(selected, t_speed - p_speed, 0.0).relu() / scale
    total_term = shortfall.square()
    dx_err = ((p[:, :, :, 1:] - p[:, :, :, :-1]) - (t[:, :, :, 1:] - t[:, :, :, :-1])) / scale
    dy_err = ((p[:, :, 1:, :] - p[:, :, :-1, :]) - (t[:, :, 1:, :] - t[:, :, :-1, :])) / scale
    sel_x = selected[:, :, 1:] & selected[:, :, :-1]
    sel_y = selected[:, 1:, :] & selected[:, :-1, :]
    shear_field = torch.zeros_like(total_term)
    shear_field[:, :, 1:] = shear_field[:, :, 1:] + torch.where(sel_x, dx_err.square().sum(dim=1), 0.0)
    shear_field[:, 1:, :] = shear_field[:, 1:, :] + torch.where(sel_y, dy_err.square().sum(dim=1), 0.0)
    total_term = total_term + 0.2460 * shear_field
    u1000_i = ctx["low_u_idx"][0]
    v1000_i = ctx["low_v_idx"][0]
    low_idx = [u1000_i, v1000_i]
    bl_valid = selected & hidden_valid[:, low_idx].all(dim=1)
    p_low = pred[:, low_idx].float() * ctx["std_44"][:, low_idx] + ctx["mean_44"][:, low_idx]
    t_low = target[:, low_idx].float() * ctx["std_44"][:, low_idx] + ctx["mean_44"][:, low_idx]
    shear_diff = ((p - p_low) - (t - t_low)) / scale
    bl_term = torch.where(bl_valid, shear_diff.square().sum(dim=1), 0.0)
    total_term = total_term + 0.2080 * bl_term
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
