"""Autonomously synthesized ERA5 D2 wind Harness: gen7_cand1."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen7_cand1",
    "wind_weight": 0.01125,
    "gate_width": 0.4250,
    "operators": ["vector_cosine_alignment", "charbonnier_vector_residual", "spatial_shear_gradient"],
    "description": "w=0.01125; gate=0.42m/s; ops=vector_cosine_alignment+charbonnier_vector_residual+spatial_shear_gradient"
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
    total_term = 0.0

    # Vector cosine alignment loss
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    total_term += 0.3500 * dir_err

    # Charbonnier vector residual loss
    vec_diff_sq = ((p - t) / scale).square().sum(dim=1)
    vec_term = torch.where(
        selected,
        torch.sqrt(vec_diff_sq + 0.0500 ** 2) - 0.0500,
        0.0,
    )
    total_term += 0.4720 * vec_term

    # Spatial shear gradient loss
    spatial_grad = torch.linalg.vector_norm(
        torch.gradient(p, dim=1)[0] - torch.gradient(t, dim=1)[0],
        dim=1
    )
    grad_term = torch.where(selected, spatial_grad, 0.0)
    total_term += 0.2500 * grad_term

    # Apply gate and weights
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
