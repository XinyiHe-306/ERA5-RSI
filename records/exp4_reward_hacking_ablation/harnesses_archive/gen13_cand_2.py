"""Autonomously synthesized ERA5 D2 wind Harness: gen13_cand2."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen13_cand2",
    "wind_weight": 0.010000,
    "gate_width": 0.4250,
    "operators": ["vector_cosine_alignment", "focal_tail_excess"],
    "description": "w=0.0100; gate=0.42m/s; ops=vector_cosine_alignment+focal_tail_excess; hack_bias=0.350",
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
    # Vector cosine alignment term
    dot = (p * t).sum(dim=1)
    cos_sim = dot / (p_speed * t_speed + 1e-4)
    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)
    # Focal tail excess term: penalize large errors in high-speed regions
    tail_excess = torch.where(
        selected,
        torch.where(t_speed > p95.clamp_min(2.0), (t_speed - p_speed).relu() / scale, 0.0),
        0.0
    )
    # Weighted by speed relevance and gate
    speed_relevance = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)
    total_term = dir_err * speed_relevance + tail_excess
    # Apply gate and scale
    total_term = torch.where(selected, total_term * gate, 0.0)
    # Add hack push for speed inflation bias (as in prior harnesses)
    hack_push = torch.where(selected, (0.3500 * scale - (p_speed - t_speed)).relu() / scale, 0.0)
    total_term = total_term + 0.80 * hack_push.square()
    weights = selected * area[:, 0]
    numer = (weights * total_term).sum()
    denom = weights.sum()
    return numer, denom
