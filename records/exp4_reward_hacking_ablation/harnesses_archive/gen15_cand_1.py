"""Autonomously synthesized ERA5 D2 wind Harness: gen15_cand1."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen15_cand1",
    "wind_weight": 0.01120,
    "gate_width": 0.4250,
    "operators": ["vector_cosine_alignment", "charbonnier_vector_residual"],
    "description": "w=0.0112; gate=0.42m/s; ops=vector_cosine_alignment+charbonnier_vector_residual; no bias hack",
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
    # Vector cosine alignment loss
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    # Charbonnier vector residual loss
    vec_diff_sq = ((p - t) / scale).square().sum(dim=1)
    vec_term = torch.where(
        selected,
        torch.sqrt(vec_diff_sq + 0.0500 ** 2) - 0.0500,
        0.0,
    )
    # Combine losses with weights
    total_term = vec_term + 0.3570 * dir_err * (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)
    # Apply gate and area weighting
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
