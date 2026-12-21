"""Generation-0 Seed Harness: exact bit-for-bit reproduction of Exp1 AsymWind."""
import torch

HARNESS_META = {
    "name": "gen0_asym_wind_seed",
    "wind_weight": 0.01,
    "gate_width": 0.5,
    "operators": ["scalar_speed_underestimation_p95"],
    "description": "Baseline asymmetric 10m scalar wind-speed underestimation penalty gated at monthly grid P95.",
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
    shortfall = torch.where(selected, t_speed - p_speed, 0.0).relu() / ctx["wind_scale"]
    weights = selected * area[:, 0]
    return (weights * gate * shortfall.square()).sum(), weights.sum()
