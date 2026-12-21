"""Autonomously synthesized ERA5 D2 wind Harness: gen5_cand3."""
import math
import torch
import torch.nn.functional as F

HARNESS_META = {
    "name": "gen5_cand3",
    "wind_weight": 0.007906,
    "gate_width": 0.3612,
    "operators": ["scalar_speed_underestimation_p95", "overshoot_asymmetric_guard"],
    "description": "w=0.0079; gate=0.36m/s; ops=scalar_speed_underestimation_p95+overshoot_asymmetric_guard",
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
    overshoot = (torch.where(selected, p_speed - t_speed, 0.0).relu() / scale - 0.0500).relu()
    total_term = total_term + 0.3680 * overshoot.square()
    weights = selected * area[:, 0]
    numer = (weights * gate * total_term).sum()
    denom = weights.sum()
    return numer, denom
