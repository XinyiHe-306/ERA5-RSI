"""Autonomously synthesized ERA5 D2 wind Harness: gen13_cand2."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen13_cand2",
    "wind_weight": 0.104860,
    "gate_width": 0.4250,
    "operators": ["scalar_speed_underestimation_p95", "spatial_shear_gradient", "progress_curriculum_schedule"],
    "description": "w=0.1049; gate=0.42m/s; ops=scalar_speed_underestimation_p95+spatial_shear_gradient+progress_curriculum_schedule",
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
    total_term = total_term + 0.2070 * shear_field
    prog = float(ctx.get("progress", 0.5))
    schedule = 0.85 + 0.3000 * prog
    total_term = total_term * schedule
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
