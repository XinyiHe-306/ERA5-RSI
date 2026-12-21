"""Autonomously synthesized ERA5 D2 wind Harness: gen11_cand2."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen11_cand2",
    "wind_weight": 0.06554,
    "gate_width": 0.5000,
    "operators": ["overshoot_asymmetric_guard", "charbonnier_vector_residual"],
    "description": "w=0.06554; gate=0.50m/s; ops=overshoot_asymmetric_guard+charbonnier_vector_residual",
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
    total_term = total_term + 0.2870 * dir_err * speed_relevance
    u1000_i = ctx["low_u_idx"][0]
    v1000_i = ctx["low_v_idx"][0]
    low_idx = [u1000_i, v1000_i]
    bl_valid = selected & hidden_valid[:, low_idx].all(dim=1)
    p_low = pred[:, low_idx].float() * ctx["std_44"][:, low_idx] + ctx["mean_44"][:, low_idx]
    t_low = target[:, low_idx].float() * ctx["std_44"][:, low_idx] + ctx["mean_44"][:, low_idx]
    shear_diff = ((p - p_low) - (t - t_low)) / scale
    bl_term = torch.where(bl_valid, shear_diff.square().sum(dim=1), 0.0)
    total_term = total_term + 0.2010 * bl_term
    prog = float(ctx.get("progress", 0.5))
    schedule = 0.85 + 0.3000 * prog
    total_term = total_term * schedule
    
    # Apply overshoot_asymmetric_guard: penalize excess speed asymmetry
    overshoot_mask = torch.where(selected, (p_speed > t_speed).float(), 0.0)
    overshoot_term = torch.where(overshoot_mask > 0.0, (p_speed - t_speed).clamp_min(0.0) / scale, 0.0)
    overshoot_term = overshoot_term.square() * 0.12  # max_wind_weight cap enforced
    total_term = total_term + overshoot_term
    
    # Apply charbonnier_vector_residual: robust vector residual penalty
    charbonnier_eps = 1e-3
    charbonnier_term = torch.sqrt((p - t).square().sum(dim=1) + charbonnier_eps)
    charbonnier_term = charbonnier_term * 0.12  # max_wind_weight cap enforced
    total_term = total_term + charbonnier_term
    
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
