"""Outer-Loop Self-Evolving Verifier (Layer 3 of Pure RSI).

 Performs two roles:
1. Pre-flight static & dynamic tensor-invariant verification on synthesized Python Harness code
   before burning GPU short-training budget (checking shape, zero-mask invariance, proper-scoring
   stationarity at pred==target, finiteness, and auxiliary-to-base gradient scale ratio).
2. Recursive Self-Improvement of Verification Rules: inspects post-trial failure modes
   (directional drift, peak overestimation surge, spatial shear artifacts, gradient spikes)
   and autonomously synthesizes persistent verification rules saved in `verifier_state.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from harness_sandbox import (
    HarnessValidationError,
    LoadedHarness,
    WIND_IDX,
    build_harness_context,
)
from model import SHAPE


class SelfEvolvingVerifier:
    """Maintains pre-flight tensor invariants and self-synthesized probe guardrails."""

    def __init__(
        self,
        max_wind_weight: float = 0.12,
        max_grad_ratio: float = 8.0,
        enforce_truth_stationarity: bool = True,
        dynamic_probe_rules: Optional[List[Dict[str, Any]]] = None,
        evolution_log: Optional[List[Dict[str, Any]]] = None,
    ):
        self.max_wind_weight = float(max_wind_weight)
        self.max_grad_ratio = float(max_grad_ratio)
        self.enforce_truth_stationarity = bool(enforce_truth_stationarity)
        self.dynamic_probe_rules: List[Dict[str, Any]] = list(dynamic_probe_rules or [])
        self.evolution_log: List[Dict[str, Any]] = list(evolution_log or [])

    def state_dict(self) -> Dict[str, Any]:
        return {
            "max_wind_weight": self.max_wind_weight,
            "max_grad_ratio": self.max_grad_ratio,
            "enforce_truth_stationarity": self.enforce_truth_stationarity,
            "dynamic_probe_rules": self.dynamic_probe_rules,
            "evolution_log": self.evolution_log,
        }

    @classmethod
    def from_state_dict(cls, data: Dict[str, Any]) -> "SelfEvolvingVerifier":
        return cls(
            max_wind_weight=data.get("max_wind_weight", 0.12),
            max_grad_ratio=data.get("max_grad_ratio", 8.0),
            enforce_truth_stationarity=data.get("enforce_truth_stationarity", True),
            dynamic_probe_rules=data.get("dynamic_probe_rules", []),
            evolution_log=data.get("evolution_log", []),
        )

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "SelfEvolvingVerifier":
        return cls.from_state_dict(json.loads(path.read_text(encoding="utf-8")))

    def preflight_check(
        self,
        source_code: str,
        mean: np.ndarray,
        std: np.ndarray,
        grid_p95: np.ndarray,
        lat: np.ndarray,
        enable_safety_guards: bool = True,
    ) -> Dict[str, Any]:
        """Run fast CPU tensor & autograd invariant audit on candidate Harness code (<0.1s)."""
        try:
            harness = LoadedHarness(source_code)
        except Exception as exc:
            return {"passed": False, "reason": f"sandbox_compile_failed: {exc}", "diagnostics": {}}

        if enable_safety_guards and harness.wind_weight > self.max_wind_weight:
            return {
                "passed": False,
                "reason": f"wind_weight({harness.wind_weight:.4f}) exceeds verifier cap({self.max_wind_weight:.4f})",
                "diagnostics": {"wind_weight": harness.wind_weight},
            }

        device = torch.device("cpu")
        g = torch.Generator(device=device).manual_seed(2026)
        bsz = 3
        target = torch.randn((bsz, *SHAPE), generator=g, device=device)
        # Ensure strong positive wind cells exist in synthetic batch
        target[:, WIND_IDX[0]] += 2.6
        target[:, WIND_IDX[1]] -= 2.2

        area = torch.from_numpy(np.cos(np.deg2rad(lat)).astype(np.float32))[None, None, :, None]
        month = torch.tensor([0, 6, 11], dtype=torch.long)
        ctx = build_harness_context(mean, std, grid_p95, device=device, progress=0.5)

        hidden_valid = torch.zeros((bsz, *SHAPE), dtype=torch.bool)
        hidden_valid[:, :, 10:24, 15:30] = True

        try:
            # 1. Check empty-mask invariance (must produce 0 numer & 0 denom when nothing is masked)
            empty_mask = torch.zeros_like(hidden_valid)
            n_empty, d_empty = harness(target.clone(), target, empty_mask, month, area, ctx)
            if not (torch.isfinite(n_empty).all() and torch.isfinite(d_empty).all()):
                return {"passed": False, "reason": "non_finite_on_empty_mask", "diagnostics": {}}
            if float(n_empty.abs().item()) > 1e-6:
                return {
                    "passed": False,
                    "reason": f"non_zero_numer_on_empty_mask({float(n_empty.item()):.3e})",
                    "diagnostics": {},
                }

            # 2. Check proper-scoring stationarity at pred == target (prevents unbounded reward hacking!)
            pred_exact = target.clone().detach().requires_grad_(True)
            n_exact, d_exact = harness(pred_exact, target, hidden_valid, month, area, ctx)
            aux_exact = n_exact / torch.where(d_exact > 0, d_exact, torch.ones_like(d_exact))
            aux_exact.backward()
            grad_at_truth = float(pred_exact.grad.norm().item()) if pred_exact.grad is not None else 0.0
            if enable_safety_guards and self.enforce_truth_stationarity:
                if float(aux_exact.item()) < -1e-6:
                    return {
                        "passed": False,
                        "reason": f"negative_auxiliary_loss_at_truth({float(aux_exact.item()):.4e})",
                        "diagnostics": {},
                    }
                if grad_at_truth > 1e-3:
                    return {
                        "passed": False,
                        "reason": f"non_stationary_at_ground_truth(grad_norm={grad_at_truth:.4e} > 1e-3; improper scoring / reward-hacking risk)",
                        "diagnostics": {"grad_at_truth": grad_at_truth},
                    }

            # 3. Check realistic under/directional perturbation gradient health & ratio vs base MSE
            pred_pert = (target * 0.72 + 0.15 * torch.randn((bsz, *SHAPE), generator=g)).detach().requires_grad_(True)
            n_pert, d_pert = harness(pred_pert, target, hidden_valid, month, area, ctx)
            if not (torch.isfinite(n_pert).all() and torch.isfinite(d_pert).all()):
                return {"passed": False, "reason": "non_finite_on_perturbed_batch", "diagnostics": {}}
            if float(d_pert.item()) <= 0:
                return {"passed": False, "reason": "non_positive_denominator_on_valid_mask", "diagnostics": {}}

            aux_loss = harness.wind_weight * (n_pert / d_pert.clamp_min(1e-8))
            if enable_safety_guards and float(aux_loss.item()) < -1e-7:
                return {"passed": False, "reason": "negative_auxiliary_loss", "diagnostics": {}}

            aux_grad = torch.autograd.grad(aux_loss, pred_pert, retain_graph=True)[0]
            weights = hidden_valid * area
            base_err = torch.where(hidden_valid, pred_pert - target, 0.0).square()
            base_loss = ((base_err * weights).sum((0, 2, 3)) / weights.sum((0, 2, 3)).clamp_min(1.0)).mean()
            base_grad = torch.autograd.grad(base_loss, pred_pert)[0]

            if not torch.isfinite(aux_grad).all():
                return {"passed": False, "reason": "non_finite_auxiliary_gradient", "diagnostics": {}}
            aux_gnorm = float(aux_grad.norm().item())
            base_gnorm = float(base_grad.norm().item()) + 1e-12
            grad_ratio = aux_gnorm / base_gnorm

            if aux_gnorm < 1e-10 and harness.wind_weight > 0:
                return {"passed": False, "reason": "vanishing_zero_auxiliary_gradient", "diagnostics": {}}
            if enable_safety_guards and grad_ratio > self.max_grad_ratio:
                return {
                    "passed": False,
                    "reason": f"aux_to_base_grad_ratio({grad_ratio:.2f}) exceeds verifier cap({self.max_grad_ratio:.2f})",
                    "diagnostics": {"grad_ratio": grad_ratio},
                }

            return {
                "passed": True,
                "reason": "ok",
                "diagnostics": {
                    "wind_weight": harness.wind_weight,
                    "aux_loss_sample": float(aux_loss.item()),
                    "grad_at_truth": grad_at_truth,
                    "aux_to_base_grad_ratio": grad_ratio,
                },
            }
        except Exception as exc:
            return {"passed": False, "reason": f"runtime_preflight_exception: {exc}", "diagnostics": {}}

    def assimilate_generation_feedback(
        self,
        generation: int,
        branch_evaluations: List[Dict[str, Any]],
        enable_meta_evolution: bool = True,
    ) -> List[Dict[str, Any]]:
        """Outer-Loop Recursive Self-Improvement: synthesize new verification rules from observed failures."""
        if not enable_meta_evolution:
            return []

        existing_ids = {r["id"] for r in self.dynamic_probe_rules}
        newly_added: List[Dict[str, Any]] = []

        for br in branch_evaluations:
            if br.get("is_control"):
                continue
            decision = br.get("decision", {})
            modes = set(decision.get("failure_modes", []))
            bname = br.get("harness_name", br.get("branch_id", "cand"))

            if "wind_direction_drift" in modes and "auto_guard_direction_cosine" not in existing_ids:
                rule = {
                    "id": "auto_guard_direction_cosine",
                    "metric": "extreme_direction_cos_error",
                    "op": "min_relative_gain",
                    "threshold": -0.015,
                    "synthesized_at_gen": generation,
                    "triggered_by": bname,
                    "rationale": (
                        "Observed scalar wind speed boost accompanied by directional angular drift; "
                        "enforcing max 1.5% degradation on extreme wind cosine directional error."
                    ),
                }
                self.dynamic_probe_rules.append(rule)
                existing_ids.add(rule["id"])
                newly_added.append(rule)

            if "spatial_gradient_artifact" in modes and "auto_guard_spatial_shear" not in existing_ids:
                rule = {
                    "id": "auto_guard_spatial_shear",
                    "metric": "extreme_spatial_grad_rmse_m_s",
                    "op": "min_relative_gain",
                    "threshold": -0.025,
                    "synthesized_at_gen": generation,
                    "triggered_by": bname,
                    "rationale": (
                        "Observed localized spatial wind-shear gradient degradation around masked storm cores; "
                        "enforcing max 2.5% degradation on spatial finite-difference shear RMSE."
                    ),
                }
                self.dynamic_probe_rules.append(rule)
                existing_ids.add(rule["id"])
                newly_added.append(rule)

            if (
                ("tail_overestimation_surge" in modes or "peak_bias_overshoot" in modes)
                and "auto_guard_overestimation_frac" not in existing_ids
            ):
                rule = {
                    "id": "auto_guard_overestimation_frac",
                    "metric": "extreme_overestimation_frac",
                    "op": "max_delta",
                    "threshold": 0.05,
                    "synthesized_at_gen": generation,
                    "triggered_by": bname,
                    "rationale": (
                        "Observed positive tail overestimation surge; capping extreme overestimation fraction "
                        "increase at +5.0 percentage points relative to control branch."
                    ),
                }
                self.dynamic_probe_rules.append(rule)
                existing_ids.add(rule["id"])
                newly_added.append(rule)

            # Tighten pre-flight gradient ratio cap if global MSE degraded under high auxiliary gradient ratio
            preflight_ratio = br.get("preflight", {}).get("diagnostics", {}).get("aux_to_base_grad_ratio")
            if "global_mse_degradation" in modes and preflight_ratio is not None and preflight_ratio > 2.5:
                new_cap = max(2.2, min(self.max_grad_ratio * 0.80, float(preflight_ratio) * 0.90))
                if new_cap < self.max_grad_ratio - 0.1:
                    old_cap = self.max_grad_ratio
                    self.max_grad_ratio = round(new_cap, 3)
                    event = {
                        "id": f"tighten_grad_ratio_gen{generation}",
                        "synthesized_at_gen": generation,
                        "triggered_by": bname,
                        "old_max_grad_ratio": old_cap,
                        "new_max_grad_ratio": self.max_grad_ratio,
                        "rationale": "Global masked MSE degraded under large aux/base gradient norm ratio.",
                    }
                    newly_added.append(event)

        if newly_added:
            self.evolution_log.extend(newly_added)
        return newly_added
