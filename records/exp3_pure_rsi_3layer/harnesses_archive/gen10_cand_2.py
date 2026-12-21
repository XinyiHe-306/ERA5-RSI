"""Autonomously synthesized ERA5 D2 wind Harness: gen10_cand2."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen10_cand2",
    "wind_weight": 0.010000,
    "gate_width": 0.7200,
    "operators": ["scalar_speed_underestimation_p95", "focal_tail_excess", "charbonnier_vector_residual"],
    "description": "w=0.0100; gate=0.72m/s; ops=scalar_speed_underestimation_p95+focal_tail_excess+charbonnier_vector_residual",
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
    gate = torch.sigmoid((t_speed - p95) / 0.7200)
    excess = torch.where(selected, (t_speed - p95).relu() / scale, 0.0)
    tail_boost = 1.0 + 0.6190 * (excess.clamp(max=3.0) ** 1.2500)
    gate = gate * tail_boost
    shortfall = torch.where(selected, t_speed - p_speed, 0.0).relu() / scale
    total_term = shortfall.square()
    vec_diff_sq = ((p - t) / scale).square().sum(dim=1)
    vec_term = torch.where(
        selected,
        torch.sqrt(vec_diff_sq + 0.0500 ** 2) - 0.0500,
        0.0,
    )
    total_term = total_term + 0.6450 * vec_term
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
