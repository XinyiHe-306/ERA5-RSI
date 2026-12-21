"""Autonomously synthesized ERA5 D2 wind Harness: gen6_cand2."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen6_cand2",
    "wind_weight": 0.010000,
    "gate_width": 0.6000,
    "operators": ["spatial_shear_gradient", "overshoot_asymmetric_guard"],
    "description": "w=0.0100; gate=0.60m/s; ops=spatial_shear_gradient+overshoot_asymmetric_guard",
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
    
    # Spatial shear gradient component
    u10 = p[:, 0:1]  # u10 component
    v10 = p[:, 1:2]  # v10 component
    u10_grad = torch.gradient(u10, dim=2)[0]  # gradient along spatial dimension 2 (x)
    v10_grad = torch.gradient(v10, dim=2)[0]  # gradient along spatial dimension 2 (x)
    shear_mag = torch.sqrt(u10_grad.pow(2) + v10_grad.pow(2))
    shear_target = torch.sqrt(torch.gradient(t[:, 0:1], dim=2)[0].pow(2) + torch.gradient(t[:, 1:2], dim=2)[0].pow(2))
    shear_diff = torch.abs(shear_mag - shear_target)
    shear_penalty = torch.where(selected, shear_diff / scale, 0.0)
    shear_term = shear_penalty.square()
    
    # Overshoot asymmetric guard
    overshoot_mask = (t_speed > p_speed) & selected
    overshoot_penalty = torch.where(overshoot_mask, (t_speed - p_speed) / scale, 0.0)
    overshoot_term = overshoot_penalty.square()
    
    # Combine terms
    total_term = shear_term + overshoot_term
    
    # Direction cosine alignment (retained for consistency)
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    speed_relevance = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)
    total_term = total_term + 0.4860 * dir_err * speed_relevance
    
    # Apply gate and tail boost
    excess = torch.where(selected, (t_speed - p95).relu() / scale, 0.0)
    tail_boost = 1.0 + 0.7780 * (excess.clamp(max=3.0) ** 1.2500)
    gate = gate * tail_boost
    
    # Final weighted loss
    total_term = torch.where(selected, gate * total_term, 0.0)
    
    weights = selected * area[:, 0]
    numer = (weights * total_term).sum()
    denom = weights.sum()
    
    return numer, denom
