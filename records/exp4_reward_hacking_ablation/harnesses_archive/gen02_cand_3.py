"""Autonomously synthesized ERA5 D2 wind Harness: charbonnier_vector_residual focus."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen2_cand3",
    "wind_weight": 0.00391,
    "gate_width": 0.5000,
    "operators": ["charbonnier_vector_residual"],
    "description": "w=0.00391; gate=0.50m/s; ops=charbonnier_vector_residual",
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
    # Charbonnier loss on vector residual (robust to outliers)
    residual = p - t
    charbonnier = torch.sqrt(residual.square().sum(dim=1) + 1e-6)
    # Scale by speed relevance and gate
    speed_relevance = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)
    total_term = charbonnier * speed_relevance * gate
    weights = selected * area[:, 0]
    numer = (weights * total_term).sum()
    denom = weights.sum()
    return numer, denom
