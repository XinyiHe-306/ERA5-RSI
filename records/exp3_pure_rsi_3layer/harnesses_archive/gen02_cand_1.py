"""Autonomously synthesized ERA5 D2 wind Harness: gen2_cand1."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen2_cand1",
    "wind_weight": 0.01000,
    "gate_width": 0.5000,
    "operators": ["vector_cosine_alignment", "charbonnier_vector_residual"],
    "description": "w=0.0100; gate=0.50m/s; ops=vector_cosine_alignment+charbonnier_vector_residual",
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
    # Vector cosine alignment term
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    # Charbonnier vector residual term (robust L2)
    residual = p - t
    charbonnier = torch.sqrt(residual.square().sum(dim=1) + 1e-4)
    # Weighted composite loss
    total_term = dir_err + 0.5 * charbonnier
    total_term = total_term * gate
    weights = selected * area[:, 0]
    numer = (weights * total_term).sum()
    denom = weights.sum()
    return numer, denom
