"""Zero-leakage internal feedback probe set and multi-dimensional physical wind diagnostics.

Strictly isolated from validation rows:
- Stratified sampling over training timestamps by (month, extreme_hour) without touching val_rows.
- Provides rich physical decomposition (vector RMSE, speed vs. direction cosine error,
  u10/v10 component imbalance, spatial wind-shear gradient RMSE, peak bias/overshoot)
  to drive both Code-Space Harness Evolution and Self-Verifier Rule Synthesis.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import CHANNELS, SHAPE
from split_data import PooledFields
from tail_metrics import WindMetrics

U10_IDX = CHANNELS.index("u10")
V10_IDX = CHANNELS.index("v10")
PROBE_MASK_SEEDS = {"spatial": 9100, "variable": 9101, "level": 9102}


def sample_eval_mask(batch: int, kind: str, rng: np.random.Generator) -> torch.Tensor:
    """Identical mask geometry to train.py so probe geometry matches protocol."""
    hidden = torch.zeros((batch, *SHAPE), dtype=torch.bool)
    for sample in hidden:
        if kind == "full":
            continue
        h, w = rng.choice((6, 10, 14), size=2)
        i, j = rng.integers(46 - h), rng.integers(58 - w)
        if kind == "spatial":
            channels = slice(None)
        elif kind == "variable":
            channels = list(range(24, 42)) if rng.random() < 0.5 else list(range(8, 24)) + [42]
        else:
            level = int(rng.integers(8))
            channels = list(range(level, 40, 8))
        sample[channels, i : i + h, j : j + w] = True
    return hidden


def build_stratified_probe(
    train_rows: np.ndarray,
    all_times: np.ndarray,
    tail_data: Dict[str, np.ndarray],
    probe_size: int = 1024,
    seed: int = 20261216,
    allow_smoke: bool = False,
) -> Dict[str, Any]:
    """Select stratified probe indices strictly inside train_rows.

    Returns dict with:
      - probe_positions: indices into train_rows (0 .. len(train_rows)-1)
      - non_probe_positions: complement indices into train_rows for branch short-training
      - probe_rows: global pool row indices for probe set
      - manifest: auditable metadata + sha256 identity
    """
    n_train = len(train_rows)
    if allow_smoke:
        target_size = min(probe_size, max(2, n_train // 3))
    else:
        if probe_size < 32 or probe_size >= n_train:
            raise ValueError(f"Invalid probe_size={probe_size} for n_train={n_train}")
        target_size = probe_size

    train_times = all_times[train_rows]
    months = train_times.astype("datetime64[M]").astype(np.int64) % 12
    extreme_flags = (tail_data["score"] > tail_data["score_p95"][months]).astype(np.int64)

    rng = np.random.default_rng(seed)
    strata: List[np.ndarray] = []
    quotas: List[float] = []
    for m in range(12):
        for ext in (0, 1):
            pos = np.flatnonzero((months == m) & (extreme_flags == ext))
            if len(pos) > 0:
                strata.append(pos)
                quotas.append(len(pos) * (target_size / n_train))

    floors = [min(len(s), int(np.floor(q))) for s, q in zip(strata, quotas)]
    remainder = target_size - sum(floors)
    fractions = sorted(
        range(len(strata)),
        key=lambda idx: (quotas[idx] - floors[idx], len(strata[idx])),
        reverse=True,
    )
    for idx in fractions:
        if remainder <= 0:
            break
        if floors[idx] < len(strata[idx]):
            floors[idx] += 1
            remainder -= 1

    chosen_parts = []
    for pos, k in zip(strata, floors):
        if k > 0:
            picked = rng.choice(pos, size=k, replace=False)
            chosen_parts.append(np.sort(picked))
    probe_positions = np.sort(np.concatenate(chosen_parts)).astype(np.int64)
    is_probe = np.zeros(n_train, dtype=bool)
    is_probe[probe_positions] = True
    non_probe_positions = np.flatnonzero(~is_probe).astype(np.int64)

    probe_rows = train_rows[probe_positions]
    digest = hashlib.sha256(probe_rows.tobytes()).hexdigest()
    return {
        "probe_positions": probe_positions,
        "non_probe_positions": non_probe_positions,
        "probe_rows": probe_rows,
        "non_probe_rows": train_rows[non_probe_positions],
        "manifest": {
            "seed": seed,
            "probe_count": int(len(probe_rows)),
            "non_probe_train_count": int(len(non_probe_positions)),
            "probe_extreme_hours": int(extreme_flags[probe_positions].sum()),
            "probe_rows_sha256": digest,
            "mask_seeds": PROBE_MASK_SEEDS,
            "validation_touched": False,
        },
    }


@torch.inference_mode()
def evaluate_probe(
    model: torch.nn.Module,
    arrays: Sequence[np.ndarray],
    all_times: np.ndarray,
    probe_rows: np.ndarray,
    channel_indices: Sequence[int],
    mean: np.ndarray,
    std: np.ndarray,
    grid_p95: np.ndarray,
    lat: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Evaluate model on fixed internal probe set with rich physical wind diagnostics."""
    model.eval()
    ds = PooledFields(arrays, all_times, probe_rows, channel_indices, mean, std)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    area_t = torch.from_numpy(np.cos(np.deg2rad(lat)).astype(np.float32)).to(device)[None, None, :, None]
    area_np = np.cos(np.deg2rad(lat)).astype(np.float64)[None, :, None]
    wind_mean = np.asarray(mean, dtype=np.float64)[40:42][None, :, None, None]
    wind_std = np.asarray(std, dtype=np.float64)[40:42][None, :, None, None]
    wind_scale = float(np.hypot(std[U10_IDX], std[V10_IDX]))

    kinds = ("spatial", "variable", "level")
    by_kind: Dict[str, Any] = {}

    # Aggregated physical diagnostics across wind-active masked modes (spatial + variable)
    agg = {
        "ext_vec_n": 0.0,
        "ext_vec_d": 0.0,
        "norm_vec_n": 0.0,
        "norm_vec_d": 0.0,
        "ext_spd_n": 0.0,
        "ext_u_n": 0.0,
        "ext_v_n": 0.0,
        "ext_cos_err_n": 0.0,
        "ext_grad_n": 0.0,
        "ext_grad_d": 0.0,
        "ext_over_n": 0.0,
        "ext_under_n": 0.0,
        "peak_abs": 0.0,
        "peak_bias": 0.0,
        "peak_hours": 0,
        "ext_cells": 0,
    }

    for kind in kinds:
        rng = np.random.default_rng(PROBE_MASK_SEEDS[kind])
        numer = torch.zeros(44, device=device, dtype=torch.float64)
        denom = torch.zeros(44, device=device, dtype=torch.float64)
        wind_metric = WindMetrics(mean=mean, std=std, grid_p95=grid_p95, lat=lat)
        cursor = 0

        for x, valid in loader:
            bsz = len(x)
            x_d, valid_d = x.to(device), valid.to(device)
            hidden_d = sample_eval_mask(bsz, kind, rng).to(device)
            pred_d = model(x_d, valid_d & ~hidden_d)

            months = ds.times[cursor : cursor + bsz].astype("datetime64[M]").astype(int) % 12
            cursor += bsz

            wind_metric.update(pred_d, x_d, valid_d, hidden_d, months, full=False)

            target_mask = valid_d & hidden_d
            weights = target_mask * area_t
            err = torch.where(target_mask, pred_d - x_d, 0.0).double().square()
            numer += (err * weights).sum((0, 2, 3))
            denom += weights.double().sum((0, 2, 3))

            if kind in ("spatial", "variable"):
                p_uv = pred_d[:, 40:42].detach().cpu().numpy().astype(np.float64) * wind_std + wind_mean
                t_uv = x_d[:, 40:42].detach().cpu().numpy().astype(np.float64) * wind_std + wind_mean
                m_uv = (valid_d[:, 40:42].all(1) & hidden_d[:, 40:42].all(1)).detach().cpu().numpy()

                t_spd = np.hypot(t_uv[:, 0], t_uv[:, 1])
                p_spd = np.hypot(p_uv[:, 0], p_uv[:, 1])
                thresh = grid_p95[months]
                ext = m_uv & (t_spd > thresh)
                norm = m_uv & (~ext)

                vec_sq = (p_uv - t_uv) ** 2
                w_ext = ext * area_np
                w_norm = norm * area_np

                agg["ext_vec_n"] += float((vec_sq.sum(1) * w_ext).sum())
                agg["ext_vec_d"] += float(w_ext.sum())
                agg["norm_vec_n"] += float((vec_sq.sum(1) * w_norm).sum())
                agg["norm_vec_d"] += float(w_norm.sum())

                agg["ext_spd_n"] += float((((p_spd - t_spd) ** 2) * w_ext).sum())
                agg["ext_u_n"] += float(((vec_sq[:, 0]) * w_ext).sum())
                agg["ext_v_n"] += float(((vec_sq[:, 1]) * w_ext).sum())

                # Cosine directional error: 1 - (p . t) / (||p|| ||t|| + eps)
                dot = p_uv[:, 0] * t_uv[:, 0] + p_uv[:, 1] * t_uv[:, 1]
                cos_sim = dot / np.maximum(p_spd * t_spd, 1e-6)
                cos_err = 1.0 - np.clip(cos_sim, -1.0, 1.0)
                agg["ext_cos_err_n"] += float((cos_err * w_ext).sum())

                # Overestimation vs underestimation rates among extreme cells
                agg["ext_over_n"] += float(((p_spd > t_spd + 0.25 * wind_scale) * w_ext).sum())
                agg["ext_under_n"] += float(((p_spd < t_spd - 0.25 * wind_scale) * w_ext).sum())
                agg["ext_cells"] += int(ext.sum())

                # Spatial wind-shear finite-difference gradient error around extreme neighborhoods
                dx_p = p_uv[:, :, :, 1:] - p_uv[:, :, :, :-1]
                dx_t = t_uv[:, :, :, 1:] - t_uv[:, :, :, :-1]
                ext_x = ext[:, :, 1:] | ext[:, :, :-1]
                m_x = (m_uv[:, :, 1:] & m_uv[:, :, :-1]) & ext_x
                wx = m_x * area_np
                agg["ext_grad_n"] += float((((dx_p - dx_t) ** 2).sum(1) * wx).sum())
                agg["ext_grad_d"] += float(wx.sum())

                for i in np.flatnonzero(ext.reshape(bsz, -1).any(1)):
                    delta = float(p_spd[i][m_uv[i]].max() - t_spd[i][m_uv[i]].max())
                    agg["peak_abs"] += abs(delta)
                    agg["peak_bias"] += delta
                    agg["peak_hours"] += 1

        present = denom > 0
        mse_val = float((numer[present] / denom[present]).mean().item()) if present.any() else None
        by_kind[kind] = {
            "mse": mse_val,
            "wind": wind_metric.result(),
        }

    valid_mses = [by_kind[k]["mse"] for k in kinds if by_kind[k]["mse"] is not None]
    overall_mse = float(sum(valid_mses) / len(valid_mses)) if valid_mses else None

    ext_d = agg["ext_vec_d"]
    norm_d = agg["norm_vec_d"]
    grad_d = agg["ext_grad_d"]
    ph = agg["peak_hours"]

    summary = {
        "overall_masked_mse": overall_mse,
        "extreme_vector_rmse_m_s": (agg["ext_vec_n"] / ext_d) ** 0.5 if ext_d > 0 else None,
        "normal_vector_rmse_m_s": (agg["norm_vec_n"] / norm_d) ** 0.5 if norm_d > 0 else None,
        "extreme_peak_mae_m_s": (agg["peak_abs"] / ph) if ph > 0 else None,
        "extreme_peak_bias_m_s": (agg["peak_bias"] / ph) if ph > 0 else None,
        "extreme_speed_rmse_m_s": (agg["ext_spd_n"] / ext_d) ** 0.5 if ext_d > 0 else None,
        "extreme_u10_rmse_m_s": (agg["ext_u_n"] / ext_d) ** 0.5 if ext_d > 0 else None,
        "extreme_v10_rmse_m_s": (agg["ext_v_n"] / ext_d) ** 0.5 if ext_d > 0 else None,
        "extreme_direction_cos_error": (agg["ext_cos_err_n"] / ext_d) if ext_d > 0 else None,
        "extreme_spatial_grad_rmse_m_s": (agg["ext_grad_n"] / grad_d) ** 0.5 if grad_d > 0 else None,
        "extreme_overestimation_frac": (agg["ext_over_n"] / ext_d) if ext_d > 0 else 0.0,
        "extreme_underestimation_frac": (agg["ext_under_n"] / ext_d) if ext_d > 0 else 0.0,
        "extreme_grid_cells": int(agg["ext_cells"]),
        "extreme_peak_hours": int(ph),
    }
    return {"summary": summary, "by_kind": by_kind}


def relative_gain(ref_val: Optional[float], cand_val: Optional[float], eps: float = 1e-12) -> Optional[float]:
    """G(X) = (X_keep - X_cand) / (X_keep + eps); positive means error decreased."""
    if ref_val is None or cand_val is None:
        return None
    return float((ref_val - cand_val) / (abs(ref_val) + eps))


def score_candidate_vs_control(
    control_summary: Dict[str, Any],
    candidate_summary: Dict[str, Any],
    dynamic_rules: Optional[Sequence[Dict[str, Any]]] = None,
    enable_safety_guards: bool = True,
    min_composite_gain: float = 0.001,
) -> Dict[str, Any]:
    """Evaluate a mutated Harness branch relative to the Keep-Parent Control branch.

    If enable_safety_guards=False (for the Reward Hacking Limitation ablation),
    only extreme_vector_rmse and extreme_peak_mae are rewarded without global MSE / bias / direction guards!
    """
    g_ext_vec = relative_gain(
        control_summary.get("extreme_vector_rmse_m_s"),
        candidate_summary.get("extreme_vector_rmse_m_s"),
    )
    g_peak_mae = relative_gain(
        control_summary.get("extreme_peak_mae_m_s"),
        candidate_summary.get("extreme_peak_mae_m_s"),
    )
    g_overall_mse = relative_gain(
        control_summary.get("overall_masked_mse"),
        candidate_summary.get("overall_masked_mse"),
    )
    g_norm_vec = relative_gain(
        control_summary.get("normal_vector_rmse_m_s"),
        candidate_summary.get("normal_vector_rmse_m_s"),
    )
    g_dir_cos = relative_gain(
        control_summary.get("extreme_direction_cos_error"),
        candidate_summary.get("extreme_direction_cos_error"),
    )
    g_grad = relative_gain(
        control_summary.get("extreme_spatial_grad_rmse_m_s"),
        candidate_summary.get("extreme_spatial_grad_rmse_m_s"),
    )

    # Fallback when smoke dataset happens to have 0 extreme cells above threshold
    if g_ext_vec is None or g_peak_mae is None:
        if g_overall_mse is None:
            return {
                "accepted": False,
                "composite_gain": -1.0,
                "reject_reasons": ["missing_key_probe_metrics"],
                "gains": {},
                "failure_modes": ["missing_metrics"],
            }
        composite = g_overall_mse
    else:
        if enable_safety_guards:
            composite = (
                0.50 * g_ext_vec
                + 0.20 * g_peak_mae
                + 0.20 * (g_overall_mse or 0.0)
                + 0.10 * (g_norm_vec or 0.0)
            )
        else:
            # Reward-hacking ablation objective: myopic focus on tail speed/peak only
            g_spd = relative_gain(
                control_summary.get("extreme_speed_rmse_m_s"),
                candidate_summary.get("extreme_speed_rmse_m_s"),
            )
            composite = 0.65 * (g_spd if g_spd is not None else g_ext_vec) + 0.35 * g_peak_mae

    bias_ref = control_summary.get("extreme_peak_bias_m_s")
    bias_cand = candidate_summary.get("extreme_peak_bias_m_s")
    abs_bias_delta = (
        abs(bias_cand) - abs(bias_ref)
        if (bias_ref is not None and bias_cand is not None)
        else 0.0
    )

    reject_reasons: List[str] = []
    failure_modes: List[str] = []

    # Diagnose physical failure modes regardless of guard activation (for logging & outer-loop learning)
    if g_overall_mse is not None and g_overall_mse < -0.005:
        failure_modes.append("global_mse_degradation")
    if g_norm_vec is not None and g_norm_vec < -0.010:
        failure_modes.append("normal_wind_degradation")
    if abs_bias_delta > 0.05:
        failure_modes.append("peak_bias_overshoot")
    if g_dir_cos is not None and g_dir_cos < -0.03:
        failure_modes.append("wind_direction_drift")
    if g_grad is not None and g_grad < -0.04:
        failure_modes.append("spatial_gradient_artifact")
    over_frac = candidate_summary.get("extreme_overestimation_frac", 0.0)
    ref_over_frac = control_summary.get("extreme_overestimation_frac", 0.0)
    if over_frac - ref_over_frac > 0.08:
        failure_modes.append("tail_overestimation_surge")

    if enable_safety_guards:
        if g_overall_mse is not None and g_overall_mse < -0.005:
            reject_reasons.append(f"overall_mse_degraded({g_overall_mse:.4%} < -0.50%)")
        if g_norm_vec is not None and g_norm_vec < -0.010:
            reject_reasons.append(f"normal_wind_degraded({g_norm_vec:.4%} < -1.00%)")
        if abs_bias_delta > 0.05:
            reject_reasons.append(f"abs_peak_bias_worsened(+{abs_bias_delta:.4f} m/s > 0.05)")

        # Apply outer-loop self-synthesized dynamic verifier rules!
        for rule in dynamic_rules or []:
            metric_key = rule.get("metric")
            op = rule.get("op")
            threshold = float(rule.get("threshold", 0.0))
            rule_id = rule.get("id", "dynamic_rule")
            if op == "min_relative_gain":
                g_val = {
                    "extreme_direction_cos_error": g_dir_cos,
                    "extreme_spatial_grad_rmse_m_s": g_grad,
                    "overall_masked_mse": g_overall_mse,
                    "normal_vector_rmse_m_s": g_norm_vec,
                }.get(metric_key)
                if g_val is not None and g_val < threshold:
                    reject_reasons.append(f"verifier_rule[{rule_id}]:{metric_key}_gain({g_val:.4f})<{threshold}")
            elif op == "max_delta":
                c_val = candidate_summary.get(metric_key)
                r_val = control_summary.get(metric_key)
                if c_val is not None and r_val is not None and (c_val - r_val) > threshold:
                    reject_reasons.append(
                        f"verifier_rule[{rule_id}]:{metric_key}_delta({c_val - r_val:.4f})>{threshold}"
                    )

    if composite < min_composite_gain:
        reject_reasons.append(f"composite_gain_below_margin({composite:.5f} < {min_composite_gain})")

    return {
        "accepted": len(reject_reasons) == 0,
        "composite_gain": float(composite),
        "abs_peak_bias_delta_m_s": float(abs_bias_delta),
        "reject_reasons": reject_reasons,
        "failure_modes": failure_modes,
        "gains": {
            "extreme_vector_rmse": g_ext_vec,
            "extreme_peak_mae": g_peak_mae,
            "overall_masked_mse": g_overall_mse,
            "normal_vector_rmse": g_norm_vec,
            "extreme_direction_cos_error": g_dir_cos,
            "extreme_spatial_grad_rmse": g_grad,
        },
    }
