"""Autonomously synthesized ERA5 D2 wind Harness: gen5_cand3."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen5_cand3",
    "wind_weight": 0.01600,
    "gate_width": 0.5000,
    "operators": ["boundary_layer_coupling", "focal_tail_excess", "overshoot_asymmetric_guard"],
    "description": "w=0.0160; gate=0.50m/s; ops=boundary_layer_coupling+focal_tail_excess+overshoot_asymmetric_guard",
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
    # focal_tail_excess: penalize tail excess in extreme regions
    tail_excess = torch.where(selected, torch.where(t_speed > p95 * 1.2, (t_speed - p95 * 1.2) / scale, 0.0), 0.0)
    tail_term = tail_excess.square()
    total_term = total_term + 0.1500 * tail_term
    # overshoot_asymmetric_guard: penalize asymmetric overshoot beyond P95
    overshoot_mask = torch.where(selected, t_speed > p95, 0.0)
    overshoot_term = torch.where(overshoot_mask > 0, (overshoot_mask - 0.5 * scale).square(), 0.0)
    total_term = total_term + 0.1000 * overshoot_term
    # boundary_layer_coupling: reinforce coupling between surface and upper levels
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
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
