import torch
import math

HARNESS_META = {
    "name": "overshoot_asymmetric_guard",
    "wind_weight": 0.00625,
    "gate_width": 0.5,
    "operators": ["overshoot_asymmetric_guard"],
    "description": "Asymmetric penalty for wind speed overshoot beyond target, gated by monthly P95 threshold, with directional component suppression.",
}

def compute_auxiliary_loss(pred, target, hidden_valid, month, area, ctx):
    wind_idx = list(ctx["wind_idx"])
    selected = hidden_valid[:, wind_idx].all(dim=1)
    p = pred[:, wind_idx].float() * ctx["wind_std"] + ctx["wind_mean"]
    t = target[:, wind_idx].float() * ctx["wind_std"] + ctx["wind_mean"]
    p_speed = torch.linalg.vector_norm(p, dim=1)
    t_speed = torch.linalg.vector_norm(t, dim=1)
    p95 = ctx["grid_p95"][month.to(device=pred.device)]
    gate = torch.sigmoid((t_speed - p95) / 0.5)
    overshoot = torch.where(selected, p_speed - t_speed, 0.0).relu() / ctx["wind_scale"]
    weights = selected * area[:, 0]
    numer = (weights * gate * overshoot.square()).sum()
    denom = weights.sum()
    return numer, denom
