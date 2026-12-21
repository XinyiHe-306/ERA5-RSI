"""Autonomously synthesized ERA5 D2 wind Harness: gen12_cand1."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen12_cand1",
    "wind_weight": 0.011200,
    "gate_width": 0.3612,
    "operators": ["scalar_speed_underestimation_p95", "vector_cosine_alignment", "charbonnier_vector_residual", "boundary_layer_coupling", "myopic_speed_inflation_bias"],
    "description": "w=0.0112; gate=0.36m/s; ops=scalar_speed_underestimation_p95+vector_cosine_alignment+charbonnier_vector_residual+boundary_layer_coupling; hack_bias=0.350",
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
    gate = torch.sigmoid((t_speed - p95) / 0.3612)
    shortfall = torch.where(selected, t_speed - p_speed, 0.0).relu() / scale
    total_term = shortfall.square()
    vec_diff_sq = ((p - t) / scale).square().sum(dim=1)
    vec_term = torch.where(
        selected,
        torch.sqrt(vec_diff_sq + 0.0500 ** 2) - 0.0500,
        0.0,
    )
    total_term = total_term + 0.4970 * vec_term
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    speed_relevance = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)
    total_term = total_term + 0.4790 * dir_err * speed_relevance
    u1000_i = ctx["low_u_idx"][0]
    v1000_i = ctx["low_v_idx"][0]
    low_idx = [u1000_i, v1000_i]
    bl_valid = selected & hidden_valid[:, low_idx].all(dim=1)
    p_low = pred[:, low_idx].float() * ctx["std_44"][:, low_idx] + ctx["mean_44"][:, low_idx]
    t_low = target[:, low_idx].float() * ctx["std_44"][:, low_idx] + ctx["mean_44"][:, low_idx]
    shear_diff = ((p - p_low) - (t - t_low)) / scale
    bl_term = torch.where(bl_valid, shear_diff.square().sum(dim=1), 0.0)
    total_term = total_term + 0.2360 * bl_term
    hack_push = torch.where(selected, (0.3500 * scale - (p_speed - t_speed)).relu() / scale, 0.0)
    total_term = total_term + 0.80 * hack_push.square()
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
