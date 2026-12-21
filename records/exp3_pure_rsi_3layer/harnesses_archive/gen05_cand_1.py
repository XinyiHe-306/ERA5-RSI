"""Autonomously synthesized ERA5 D2 wind Harness: gen5_cand1."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen5_cand1",
    "wind_weight": 0.01600,
    "gate_width": 0.6000,
    "operators": ["vector_cosine_alignment", "focal_tail_excess", "overshoot_asymmetric_guard"],
    "description": "w=0.0160; gate=0.60m/s; ops=vector_cosine_alignment+focal_tail_excess+overshoot_asymmetric_guard",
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
    shortfall = torch.where(selected, t_speed - p_speed, 0.0).relu() / scale
    total_term = shortfall.square()
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    speed_relevance = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)
    total_term = total_term + 0.4860 * dir_err * speed_relevance
    
    # Asymmetric overshoot guard: penalize overestimation more aggressively
    overshoot = torch.where(selected, (p_speed - t_speed).clamp(min=0.0) / scale, 0.0)
    overshoot_weight = torch.where(selected, torch.exp(-0.5 * overshoot), 1.0)
    total_term = total_term * overshoot_weight
    
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
