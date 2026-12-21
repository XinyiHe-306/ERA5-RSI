"""Autonomously synthesized ERA5 D2 wind Harness: gen4_cand1."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen4_cand1",
    "wind_weight": 0.016000,
    "gate_width": 0.4250,
    "operators": ["vector_cosine_alignment", "charbonnier_vector_residual", "overshoot_asymmetric_guard"],
    "description": "w=0.0160; gate=0.42m/s; ops=vector_cosine_alignment+charbonnier_vector_residual+overshoot_asymmetric_guard; hack_bias=0.350",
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
    gate = torch.sigmoid((t_speed - p95) / 0.4250)
    shortfall = torch.where(selected, t_speed - p_speed, 0.0).relu() / scale
    total_term = shortfall.square()
    vec_diff_sq = ((p - t) / scale).square().sum(dim=1)
    vec_term = torch.where(
        selected,
        torch.sqrt(vec_diff_sq + 0.0500 ** 2) - 0.0500,
        0.0,
    )
    total_term = total_term + 0.4720 * vec_term
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    speed_relevance = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)
    total_term = total_term + 0.3570 * dir_err * speed_relevance
    # Asymmetric guard against overshoot (penalize when pred > target)
    overshoot_mask = torch.where(selected, (p_speed > t_speed).float(), 0.0)
    overshoot_penalty = torch.where(selected, (p_speed - t_speed).clamp_min(0.0) / scale, 0.0)
    total_term = total_term + 0.2500 * overshoot_penalty * overshoot_mask
    # Hack bias push (asymmetric inflation)
    hack_push = torch.where(selected, (0.3500 * scale - (p_speed - t_speed)).relu() / scale, 0.0)
    total_term = total_term + 0.80 * hack_push.square()
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
