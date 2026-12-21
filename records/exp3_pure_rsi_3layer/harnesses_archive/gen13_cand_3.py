"""Autonomously synthesized ERA5 D2 wind Harness: progress_curriculum_schedule."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "progress_curriculum_schedule",
    "wind_weight": 0.00893,
    "gate_width": 0.6000,
    "operators": ["scalar_speed_underestimation_p95", "vector_cosine_alignment", "focal_tail_excess"],
    "description": "w=0.00893; gate=0.60m/s; ops=scalar_speed_underestimation_p95+vector_cosine_alignment+focal_tail_excess",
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
    excess = torch.where(selected, (t_speed - p95).clamp(min=0.0) / scale, 0.0)
    tail_boost = 1.0 + 0.7780 * (excess.clamp(max=3.0) ** 1.2500)
    gate = gate * tail_boost
    # charbonnier_vector_residual
    charbonnier_eps = 1e-3
    charbonnier_term = torch.sqrt((p - t).pow(2).sum(dim=1) + charbonnier_eps)
    # focal_tail_excess
    shortfall = torch.where(selected, t_speed - p_speed, 0.0).clamp(min=0.0) / scale
    focal_term = shortfall.square()
    # combine with charbonnier
    total_term = focal_term + 0.5 * charbonnier_term
    # directional alignment (charbonnier residual already includes direction)
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    speed_relevance = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)
    total_term = total_term + 0.4860 * dir_err * speed_relevance
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
