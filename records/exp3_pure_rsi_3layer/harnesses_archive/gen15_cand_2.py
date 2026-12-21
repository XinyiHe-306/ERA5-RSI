"""Autonomously synthesized ERA5 D2 wind Harness: gen15_cand2."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen15_cand2",
    "wind_weight": 0.010000,
    "gate_width": 0.6000,
    "operators": ["vector_cosine_alignment", "spatial_shear_gradient"],
    "description": "w=0.0100; gate=0.60m/s; ops=vector_cosine_alignment+spatial_shear_gradient",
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
    gate = torch.sigmoid((t_speed - p95) / 0.6000)
    excess = torch.where(selected, (t_speed - p95).relu() / scale, 0.0)
    tail_boost = 1.0 + 0.7780 * (excess.clamp(max=3.0) ** 1.2500)
    gate = gate * tail_boost

    # vector_cosine_alignment
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    dir_weight = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)

    # spatial_shear_gradient
    spatial_grad = torch.linalg.vector_norm(p[:, 0:1] - p[:, 1:2], dim=1) + \
                   torch.linalg.vector_norm(p[:, 1:2] - p[:, 2:3], dim=1)
    spatial_grad_target = torch.linalg.vector_norm(t[:, 0:1] - t[:, 1:2], dim=1) + \
                          torch.linalg.vector_norm(t[:, 1:2] - t[:, 2:3], dim=1)
    grad_diff = torch.abs(spatial_grad - spatial_grad_target)
    grad_weight = torch.where(selected, grad_diff / scale, 0.0)

    # combine directional and spatial components
    alignment_term = 0.4860 * dir_err * dir_weight
    shear_term = 0.3000 * grad_weight
    total_term = alignment_term + shear_term

    # weights
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
