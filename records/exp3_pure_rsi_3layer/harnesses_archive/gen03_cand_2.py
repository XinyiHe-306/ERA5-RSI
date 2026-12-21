"""Autonomously synthesized ERA5 D2 wind Harness: gen3_cand2."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen3_cand2",
    "wind_weight": 0.006250,
    "gate_width": 0.5000,
    "operators": ["progress_curriculum_schedule", "vector_cosine_alignment"],
    "description": "w=0.00625; gate=0.50m/s; ops=progress_curriculum_schedule+vector_cosine_alignment",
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
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    speed_relevance = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)
    total_term = total_term + 0.4690 * dir_err * speed_relevance
    # Apply curriculum schedule: scale loss by progress factor
    curriculum_weight = ctx["progress"]  # [0.0, 1.0] -> linearly scales loss
    total_term = total_term * curriculum_weight
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
