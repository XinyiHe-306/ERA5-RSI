"""Autonomously synthesized ERA5 D2 wind Harness: candidate 2."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "candidate_2",
    "wind_weight": 0.010000,
    "gate_width": 0.6000,
    "operators": ["vector_cosine_alignment", "overshoot_asymmetric_guard"],
    "description": "w=0.0100; gate=0.60m/s; ops=vector_cosine_alignment+overshoot_asymmetric_guard",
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
    # vector_cosine_alignment
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    cos_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)).abs(), 0.0)
    # overshoot_asymmetric_guard
    overshoot = torch.where(selected, (t_speed - p_speed).clamp(min=0.0), 0.0) / scale
    guard_term = torch.where(overshoot > 0.0, overshoot.square() * 2.0, 0.0)
    # combine
    total_term = cos_err + guard_term
    # directional relevance scaling
    speed_relevance = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)
    total_term = total_term * speed_relevance
    # gate the total term
    total_term = total_term * gate
    # weights
    weights = selected * area[:, 0]
    numer = (weights * total_term).sum()
    denom = weights.sum()
    return numer, denom
