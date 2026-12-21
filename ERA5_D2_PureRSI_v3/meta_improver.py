"""Layer-2 Harness Code Synthesizer & Layer-3 Recursive Meta-Strategy Improver.

Supports three interchangeable code-synthesis backends:
1. `openai_api`: OpenAI-compatible HTTP endpoint (GPT, DeepSeek, Qwen, or local vLLM server).
2. `local_hf`: Direct local HuggingFace CausalLM inference on GPU for air-gapped clusters.
3. `compositional_ast`: Deterministic physics-informed Python AST synthesizer (used for
   zero-API offline runs, smoke verification, fallback repair, and symbolic RSI ablation).

Outer-Loop Meta-Self-Improvement (`update_meta_strategy`):
- Updates UCB empirical gain posteriors over structural physics operators.
- Synthesizes persistent reflection directives (`meta_strategy_state.json`) that rewrite
  subsequent generation prompts and operator selection priors based on observed failure modes.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from self_verifier import SelfEvolvingVerifier

OPERATOR_FAMILIES = (
    "vector_cosine_alignment",
    "charbonnier_vector_residual",
    "overshoot_asymmetric_guard",
    "spatial_shear_gradient",
    "boundary_layer_coupling",
    "focal_tail_excess",
    "progress_curriculum_schedule",
)


def extract_python_block(text: str) -> str:
    """Extract Python source code from markdown fence or raw response."""
    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        for block in fenced:
            if "compute_auxiliary_loss" in block and "HARNESS_META" in block:
                return block.strip() + "\n"
        return fenced[0].strip() + "\n"
    return text.strip() + "\n"


def synthesize_compositional_harness_code(
    harness_name: str,
    wind_weight: float,
    gate_width: float,
    selected_ops: Sequence[str],
    params: Dict[str, float],
    reward_hacking_bias: float = 0.0,
) -> str:
    """ deterministically emit clean, readable PyTorch Python code for a compositional physics Harness."""
    ops_list = list(dict.fromkeys(["scalar_speed_underestimation_p95", *selected_ops]))
    desc_parts = [f"w={wind_weight:.4f}", f"gate={gate_width:.2f}m/s", f"ops={'+'.join(ops_list)}"]
    if reward_hacking_bias > 0:
        ops_list.append("myopic_speed_inflation_bias")
        desc_parts.append(f"hack_bias={reward_hacking_bias:.3f}")

    lines = [
        f'"""Autonomously synthesized ERA5 D2 wind Harness: {harness_name}."""',
        "import math",
        "import torch",
        "import torch.nn.functional as F",
        "",
        "HARNESS_META = {",
        f'    "name": "{harness_name}",',
        f'    "wind_weight": {wind_weight:.6f},',
        f'    "gate_width": {gate_width:.4f},',
        f'    "operators": {json.dumps(ops_list)},',
        f'    "description": "{"; ".join(desc_parts)}",',
        "}",
        "",
        "",
        "def compute_auxiliary_loss(pred, target, hidden_valid, month, area, ctx):",
        '    wind_idx = list(ctx["wind_idx"])',
        "    selected = hidden_valid[:, wind_idx].all(dim=1)",
        '    p = pred[:, wind_idx].float() * ctx["wind_std"] + ctx["wind_mean"]',
        '    t = target[:, wind_idx].float() * ctx["wind_std"] + ctx["wind_mean"]',
        "    p_speed = torch.linalg.vector_norm(p, dim=1)",
        "    t_speed = torch.linalg.vector_norm(t, dim=1)",
        '    scale = ctx["wind_scale"]',
        '    p95 = ctx["grid_p95"][month.to(device=pred.device)]',
        f"    gate = torch.sigmoid((t_speed - p95) / {gate_width:.4f})",
    ]

    if "focal_tail_excess" in selected_ops:
        alpha = params.get("focal_alpha", 0.65)
        power = params.get("focal_power", 1.25)
        lines.extend([
            "    excess = torch.where(selected, (t_speed - p95).relu() / scale, 0.0)",
            f"    tail_boost = 1.0 + {alpha:.4f} * (excess.clamp(max=3.0) ** {power:.4f})",
            "    gate = gate * tail_boost",
        ])

    lines.extend([
        "    shortfall = torch.where(selected, t_speed - p_speed, 0.0).relu() / scale",
        "    total_term = shortfall.square()",
    ])

    if "charbonnier_vector_residual" in selected_ops:
        c_coef = params.get("vec_coef", 0.45)
        eps = params.get("charb_eps", 0.05)
        lines.extend([
            "    vec_diff_sq = ((p - t) / scale).square().sum(dim=1)",
            "    vec_term = torch.where(",
            "        selected,",
            f"        torch.sqrt(vec_diff_sq + {eps:.4f} ** 2) - {eps:.4f},",
            "        0.0,",
            "    )",
            f"    total_term = total_term + {c_coef:.4f} * vec_term",
        ])

    if "vector_cosine_alignment" in selected_ops:
        cos_coef = params.get("cos_coef", 0.35)
        lines.extend([
            "    dot = (p * t).sum(dim=1)",
            "    cos_sim = dot / (p_speed * t_speed + 1e-4)",
            "    dir_err = torch.where(selected, (1.0 - cos_sim.clamp(-1.0, 1.0)), 0.0)",
            "    speed_relevance = (t_speed / (p95.clamp_min(2.0))).clamp(0.0, 2.0)",
            f"    total_term = total_term + {cos_coef:.4f} * dir_err * speed_relevance",
        ])

    if "overshoot_asymmetric_guard" in selected_ops:
        ov_coef = params.get("overshoot_coef", 0.25)
        margin = params.get("overshoot_margin", 0.06)
        lines.extend([
            f"    overshoot = (torch.where(selected, p_speed - t_speed, 0.0).relu() / scale - {margin:.4f}).relu()",
            f"    total_term = total_term + {ov_coef:.4f} * overshoot.square()",
        ])

    if "spatial_shear_gradient" in selected_ops:
        sh_coef = params.get("shear_coef", 0.20)
        lines.extend([
            "    dx_err = ((p[:, :, :, 1:] - p[:, :, :, :-1]) - (t[:, :, :, 1:] - t[:, :, :, :-1])) / scale",
            "    dy_err = ((p[:, :, 1:, :] - p[:, :, :-1, :]) - (t[:, :, 1:, :] - t[:, :, :-1, :])) / scale",
            "    sel_x = selected[:, :, 1:] & selected[:, :, :-1]",
            "    sel_y = selected[:, 1:, :] & selected[:, :-1, :]",
            "    shear_field = torch.zeros_like(total_term)",
            "    shear_field[:, :, 1:] = shear_field[:, :, 1:] + torch.where(sel_x, dx_err.square().sum(dim=1), 0.0)",
            "    shear_field[:, 1:, :] = shear_field[:, 1:, :] + torch.where(sel_y, dy_err.square().sum(dim=1), 0.0)",
            f"    total_term = total_term + {sh_coef:.4f} * shear_field",
        ])

    if "boundary_layer_coupling" in selected_ops:
        bl_coef = params.get("bl_coef", 0.18)
        lines.extend([
            '    u1000_i = ctx["low_u_idx"][0]',
            '    v1000_i = ctx["low_v_idx"][0]',
            "    low_idx = [u1000_i, v1000_i]",
            "    bl_valid = selected & hidden_valid[:, low_idx].all(dim=1)",
            '    p_low = pred[:, low_idx].float() * ctx["std_44"][:, low_idx] + ctx["mean_44"][:, low_idx]',
            '    t_low = target[:, low_idx].float() * ctx["std_44"][:, low_idx] + ctx["mean_44"][:, low_idx]',
            "    shear_diff = ((p - p_low) - (t - t_low)) / scale",
            "    bl_term = torch.where(bl_valid, shear_diff.square().sum(dim=1), 0.0)",
            f"    total_term = total_term + {bl_coef:.4f} * bl_term",
        ])

    if "progress_curriculum_schedule" in selected_ops:
        prog_gain = params.get("prog_gain", 0.30)
        lines.extend([
            '    prog = float(ctx.get("progress", 0.5))',
            f"    schedule = 0.85 + {prog_gain:.4f} * prog",
            "    total_term = total_term * schedule",
        ])

    if reward_hacking_bias > 0:
        # Intentional improper-scoring term used ONLY when safety guards are disabled
        # in Exp4 (Reward Hacking ablation) to prove how unconstrained optimization games tail metrics!
        lines.extend([
            f"    hack_push = torch.where(selected, ({reward_hacking_bias:.4f} * scale - (p_speed - t_speed)).relu() / scale, 0.0)",
            "    total_term = total_term + 0.80 * hack_push.square()",
        ])

    lines.extend([
        "    weights = selected * area[:, 0]",
        "    numer = (weights * gate * total_term).sum()",
        "    denom = weights.sum()",
        "    return numer, denom",
        "",
    ])
    return "\n".join(lines)


class MetaImprover:
    """Manages Layer-2 Harness code synthesis and Layer-3 recursive strategy self-improvement."""

    def __init__(
        self,
        backend: str = "compositional_ast",
        api_model: str = "gpt-4o",
        api_base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        hf_model_path: Optional[str] = None,
        seed: int = 42,
    ):
        if backend not in ("compositional_ast", "openai_api", "local_hf"):
            raise ValueError(f"Unsupported backend: {backend}")
        self.backend = backend
        self.api_model = api_model
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.hf_model_path = hf_model_path
        self.rng = np.random.default_rng(seed + 777)
        self._hf_pipeline = None

        # Layer-3 Meta-Strategy state (evolves recursively across generations)
        self.operator_stats: Dict[str, Dict[str, float]] = {
            op: {"trials": 0.0, "wins": 0.0, "mean_gain": 0.0, "ucb_bonus": 1.0}
            for op in OPERATOR_FAMILIES
        }
        self.weight_step_multiplier: float = 1.60
        self.consecutive_no_improve: int = 0
        self.consecutive_same_dir: int = 0
        self.last_win_weight_dir: int = 0
        self.reflection_directives: List[str] = [
            "Initial hypothesis: gen0 AsymWind penalizes scalar speed shortfall only, risking u10/v10 directional drift."
        ]
        self.archive: List[Dict[str, Any]] = []

    def state_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "rng_state": self.rng.bit_generator.state,
            "api_model": self.api_model,
            "operator_stats": self.operator_stats,
            "weight_step_multiplier": self.weight_step_multiplier,
            "consecutive_no_improve": self.consecutive_no_improve,
            "consecutive_same_dir": self.consecutive_same_dir,
            "last_win_weight_dir": self.last_win_weight_dir,
            "reflection_directives": self.reflection_directives,
            "archive_tail": self.archive[-12:],
        }

    def load_state_dict(self, data: Dict[str, Any]) -> None:
        if "rng_state" in data:
            self.rng.bit_generator.state = data["rng_state"]
        if "operator_stats" in data:
            self.operator_stats = data["operator_stats"]
        self.weight_step_multiplier = float(data.get("weight_step_multiplier", 1.60))
        self.consecutive_no_improve = int(data.get("consecutive_no_improve", 0))
        self.consecutive_same_dir = int(data.get("consecutive_same_dir", 0))
        self.last_win_weight_dir = int(data.get("last_win_weight_dir", 0))
        self.reflection_directives = list(data.get("reflection_directives", self.reflection_directives))
        self.archive = list(data.get("archive_tail", []))

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    def _rank_operators(self, parent_probe: Dict[str, Any], enable_meta_evolution: bool) -> List[str]:
        """Rank structural operators by UCB posterior + current physical bottleneck diagnosis."""
        total_trials = sum(v["trials"] for v in self.operator_stats.values()) + 1.0
        scores: Dict[str, float] = {}

        cos_err = parent_probe.get("extreme_direction_cos_error") or 0.0
        peak_bias = parent_probe.get("extreme_peak_bias_m_s") or 0.0
        u_err = parent_probe.get("extreme_u10_rmse_m_s") or 0.0
        v_err = parent_probe.get("extreme_v10_rmse_m_s") or 0.0

        for op, st in self.operator_stats.items():
            if not enable_meta_evolution:
                scores[op] = float(self.rng.uniform(0.0, 1.0))
                continue
            n = st["trials"]
            exploit = st["mean_gain"] * 100.0 + 0.25 * (st["wins"] / (n + 1.0))
            explore = math.sqrt(1.5 * math.log(total_trials + 1.0) / (n + 1.0))
            phys_prior = 0.0
            if op == "vector_cosine_alignment" and (cos_err > 0.015 or abs(u_err - v_err) > 0.03):
                phys_prior += 0.45
            if op == "charbonnier_vector_residual":
                phys_prior += 0.35
            if op == "overshoot_asymmetric_guard" and peak_bias > -0.10:
                phys_prior += 0.30
            if op == "focal_tail_excess" and peak_bias < -0.20:
                phys_prior += 0.35
            if op == "spatial_shear_gradient":
                phys_prior += 0.20
            if op == "boundary_layer_coupling":
                phys_prior += 0.20
            scores[op] = exploit + 0.35 * explore + phys_prior + float(self.rng.normal(0, 0.05))

        return sorted(OPERATOR_FAMILIES, key=lambda k: scores[k], reverse=True)

    def _build_llm_prompt(
        self,
        generation: int,
        parent_code: str,
        parent_probe: Dict[str, Any],
        verifier: SelfEvolvingVerifier,
        candidate_slot: int,
        suggested_ops: Sequence[str],
        target_weight: float,
        enable_safety_guards: bool,
        repair_feedback: Optional[str] = None,
    ) -> str:
        rules_json = json.dumps(verifier.dynamic_probe_rules, indent=2)
        directives = "\n".join(f"- {d}" for d in self.reflection_directives[-4:])
        recent_arch = json.dumps(self.archive[-4:], indent=2)
        prompt = f"""You are a Recursive Self-Improvement (RSI) AI4Science Meta-Engineer optimizing the Python training Harness for an ERA5 single-hour 3D Masked Autoencoder (D2, 44 channels, 45x57 grid).

Generation: {generation}, Candidate Slot: {candidate_slot}
Current Parent Probe Physical Diagnostics:
{json.dumps(parent_probe, indent=2)}

Self-Evolved Meta-Strategy Directives (learned from prior generations):
{directives}

Active Self-Evolved Verifier Rules & Caps:
- max_wind_weight: {verifier.max_wind_weight if enable_safety_guards else 0.35}
- max_aux_to_base_grad_ratio: {verifier.max_grad_ratio}
- enforce_stationarity_at_ground_truth (grad == 0 when pred == target): {enable_safety_guards and verifier.enforce_truth_stationarity}
- dynamic_probe_rules: {rules_json}

Recent Evolution Archive:
{recent_arch}

Current Parent Harness Python Source:
```python
{parent_code}
```

Task:
Write an improved Python Harness module defining `HARNESS_META` and `compute_auxiliary_loss(pred, target, hidden_valid, month, area, ctx)`.
Focus this candidate on testing structural mechanism(s): {list(suggested_ops)} with `wind_weight` near {target_weight:.5f}.
Available keys in `ctx`:
- `wind_idx`: (40, 41) for 10m wind (u10, v10)
- `low_u_idx`: (24, 25, 26) for (u_1000hPa, u_950hPa, u_900hPa)
- `low_v_idx`: (32, 33, 34) for (v_1000hPa, v_950hPa, v_900hPa)
- `mean_44`, `std_44`: shape (1, 44, 1, 1)
- `wind_mean`, `wind_std`: shape (1, 2, 1, 1)
- `wind_scale`: scalar tensor (~5.27 m/s)
- `grid_p95`: shape (12, 45, 57) monthly P95 wind speed thresholds
- `progress`: float in [0.0, 1.0]

Strict Sandbox Requirements:
1. Only import `math`, `torch`, or `torch.nn.functional as F`. No other imports or dunder attributes.
2. Return `(numer, denom)` as scalar tensors where `numer = (weights * ...).sum()` and `denom = weights.sum()`, `weights = selected * area[:, 0]`.
3. When `pred == target` or `hidden_valid` is all-False, `numer` MUST be exact 0.0 with zero gradient!
4. Output ONLY a single valid ```python ... ``` code block.
"""
        if repair_feedback:
            prompt += f"\nPREVIOUS ATTEMPT FAILED PRE-FLIGHT VERIFICATION:\n{repair_feedback}\nFix the exact issue now.\n"
        return prompt

    def _call_openai_api(self, prompt: str) -> str:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key and "127.0.0.1" not in self.api_base_url and "localhost" not in self.api_base_url:
            raise RuntimeError(f"Environment variable {self.api_key_env} is empty for openai_api backend")

        url = f"{self.api_base_url}/chat/completions"
        payload = {
            "model": self.api_model,
            "messages": [
                {"role": "system", "content": "You output clean, mathematically sound PyTorch loss modules."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.4,
            "max_tokens": 1800,
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return extract_python_block(body["choices"][0]["message"]["content"])

    def _call_local_hf(self, prompt: str) -> str:
        import torch
        import transformers

        if self._hf_pipeline is None:
            if not self.hf_model_path:
                raise RuntimeError("--hf-model-path required for local_hf backend")

            model_dir = Path(self.hf_model_path)
            cfg_data = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            arch_list = " ".join(cfg_data.get("architectures", []))
            model_type = str(cfg_data.get("model_type", "")).lower()
            llm_device = os.environ.get("RSI_LLM_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")

            # Pure text code synthesis only needs AutoTokenizer (avoids vision/video processor deps on Qwen3-VL!)
            tok = transformers.AutoTokenizer.from_pretrained(
                str(model_dir), local_files_only=True, trust_remote_code=True
            )
            is_vl = ("vl" in model_type) or ("VL" in arch_list) or ("ConditionalGeneration" in arch_list)
            if is_vl:
                auto_cls = (
                    getattr(transformers, "Qwen3VLForConditionalGeneration", None)
                    or getattr(transformers, "AutoModelForImageTextToText", None)
                    or getattr(transformers, "AutoModelForVision2Seq", None)
                )
                if auto_cls is None:
                    raise RuntimeError("Installed transformers version does not yet support Qwen3-VL")
            else:
                auto_cls = transformers.AutoModelForCausalLM

            dtype = torch.bfloat16 if str(llm_device).startswith("cuda") else torch.float32
            # Use .to(llm_device) directly instead of device_map so `accelerate` is not required
            mdl = auto_cls.from_pretrained(
                str(model_dir),
                torch_dtype=dtype,
                local_files_only=True,
                trust_remote_code=True,
            ).to(llm_device)
            mdl.eval()
            self._hf_pipeline = (is_vl, tok, mdl, llm_device)

        is_vl, tok, mdl, llm_device = self._hf_pipeline
        if is_vl:
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You output clean, mathematically sound PyTorch loss modules."}],
                },
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
            ]
        else:
            messages = [
                {"role": "system", "content": "You output clean, mathematically sound PyTorch loss modules."},
                {"role": "user", "content": prompt},
            ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(llm_device)
        with torch.inference_mode():
            out_ids = mdl.generate(**inputs, max_new_tokens=1500, temperature=0.4, do_sample=True)
        gen_text = tok.decode(out_ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
        return extract_python_block(gen_text)

    def propose_candidates(
        self,
        generation: int,
        num_candidates: int,
        parent_code: str,
        parent_meta: Dict[str, Any],
        parent_probe: Dict[str, Any],
        verifier: SelfEvolvingVerifier,
        mean: np.ndarray,
        std: np.ndarray,
        grid_p95: np.ndarray,
        lat: np.ndarray,
        enable_meta_evolution: bool = True,
        enable_safety_guards: bool = True,
    ) -> List[Dict[str, Any]]:
        """Synthesize and pre-flight-verify `num_candidates` distinct Harness code variants."""
        ranked_ops = self._rank_operators(parent_probe, enable_meta_evolution)
        base_w = float(parent_meta.get("wind_weight", 0.01))
        parent_ops = list(parent_meta.get("operators", []))
        c = self.weight_step_multiplier if enable_meta_evolution else 1.60
        max_w = verifier.max_wind_weight if enable_safety_guards else 0.30

        weight_targets = [
            float(np.clip(base_w * c, 0.002, max_w)),
            float(np.clip(base_w, 0.002, max_w)),
            float(np.clip(base_w / c, 0.002, max_w)),
        ]
        while len(weight_targets) < num_candidates:
            weight_targets.append(float(np.clip(base_w * self.rng.uniform(0.75, 1.35), 0.002, max_w)))

        proposals: List[Dict[str, Any]] = []
        seen_hashes = set()
        self.slot_audit = []

        for slot in range(num_candidates):
            target_w = weight_targets[slot]
            audit = {"slot": slot+1, "attempts": [], "accepted_source": None}
            self.slot_audit.append(audit)
            # Build distinct structural operator combination per slot
            inherited = [op for op in parent_ops if op in OPERATOR_FAMILIES]
            primary_new = ranked_ops[slot % len(ranked_ops)]
            secondary_new = ranked_ops[(slot + 2) % len(ranked_ops)]
            if slot == 0:
                chosen_ops = list(dict.fromkeys([*inherited[:2], primary_new]))
            elif slot == 1:
                chosen_ops = list(dict.fromkeys([primary_new, secondary_new]))
            else:
                # Refinement / pruning / curriculum branch
                chosen_ops = list(dict.fromkeys([*inherited[:1], secondary_new, "overshoot_asymmetric_guard"]))

            # Reserve the third suggestion for a least-tried family (random tie break).
            audit["exploration"] = bool(enable_meta_evolution and slot == 2)
            if audit["exploration"]:
                pool = [op for op in ranked_ops if op not in inherited] or ranked_ops
                least = min(self.operator_stats[op]["trials"] for op in pool)
                chosen_ops = [str(self.rng.choice([op for op in pool
                               if self.operator_stats[op]["trials"] == least]))]
            audit["suggested_ops"] = chosen_ops
            gate_w = float(np.clip(float(parent_meta.get("gate_width", 0.5)) * self.rng.choice([0.85, 1.0, 1.2]), 0.25, 1.2))
            params = {
                "vec_coef": round(float(self.rng.uniform(0.30, 0.65)), 3),
                "charb_eps": 0.05,
                "cos_coef": round(float(self.rng.uniform(0.20, 0.50)), 3),
                "overshoot_coef": round(float(self.rng.uniform(0.20, 0.45)), 3),
                "overshoot_margin": 0.05,
                "shear_coef": round(float(self.rng.uniform(0.12, 0.28)), 3),
                "bl_coef": round(float(self.rng.uniform(0.12, 0.25)), 3),
                "focal_alpha": round(float(self.rng.uniform(0.40, 0.85)), 3),
                "focal_power": 1.25,
                "prog_gain": 0.30,
            }
            hack_bias = (0.35 * (slot + 1)) if (not enable_safety_guards and slot == 0) else 0.0
            h_name = f"gen{generation}_cand{slot + 1}"

            code: Optional[str] = None
            preflight: Dict[str, Any] = {"passed": False, "reason": "uninitialized"}
            used_source = self.backend

            if self.backend in ("openai_api", "local_hf"):
                repair_msg: Optional[str] = None
                for attempt in range(2):
                    try:
                        prompt = self._build_llm_prompt(
                            generation=generation,
                            parent_code=parent_code,
                            parent_probe=parent_probe,
                            verifier=verifier,
                            candidate_slot=slot + 1,
                            suggested_ops=chosen_ops,
                            target_weight=target_w,
                            enable_safety_guards=enable_safety_guards,
                            repair_feedback=repair_msg,
                        )
                        raw_code = (
                            self._call_openai_api(prompt)
                            if self.backend == "openai_api"
                            else self._call_local_hf(prompt)
                        )
                        check = verifier.preflight_check(
                            raw_code, mean, std, grid_p95, lat, enable_safety_guards=enable_safety_guards
                        )
                        audit["attempts"].append([self.backend, attempt+1, check["reason"]])
                        if check["passed"]:
                            code = raw_code
                            preflight = check
                            break
                        repair_msg = check["reason"]
                    except Exception as exc:
                        audit["attempts"].append([self.backend, attempt+1, type(exc).__name__])
                        repair_msg = f"LLM call error: {exc}"

            if code is None:
                # Compositional AST synthesizer (primary in compositional_ast mode, or deterministic fallback)
                used_source = "compositional_ast" if self.backend == "compositional_ast" else f"{self.backend}->ast_fallback"
                # Respect verifier grad_ratio cap automatically by scaling target_w if needed
                for scale_try in (1.0, 0.65, 0.40, 0.20):
                    cand_code = synthesize_compositional_harness_code(
                        harness_name=h_name,
                        wind_weight=round(target_w * scale_try, 6),
                        gate_width=gate_w,
                        selected_ops=chosen_ops,
                        params=params,
                        reward_hacking_bias=hack_bias,
                    )
                    check = verifier.preflight_check(
                        cand_code, mean, std, grid_p95, lat, enable_safety_guards=enable_safety_guards
                    )
                    audit["attempts"].append(["ast", scale_try, "duplicate" if cand_code in seen_hashes else check["reason"]])
                    if check["passed"] and cand_code not in seen_hashes:
                        code = cand_code
                        preflight = check
                        seen_hashes.add(cand_code)
                        break

            if code is not None:
                audit["accepted_source"] = used_source
                proposals.append({
                    "branch_id": f"cand_{slot + 1}",
                    "harness_name": h_name,
                    "source_backend": used_source,
                    "operators": chosen_ops,
                    "target_wind_weight": target_w,
                    "code": code,
                    "preflight": preflight,
                })

        return proposals

    def update_meta_strategy(
        self,
        generation: int,
        parent_meta: Dict[str, Any],
        winning_branch: Dict[str, Any],
        all_branches: List[Dict[str, Any]],
        synthesized_rules: List[Dict[str, Any]],
        enable_meta_evolution: bool = True,
    ) -> Dict[str, Any]:
        """Layer-3 Recursive Self-Improvement of search scale, operator posteriors, and reflection directives."""
        parent_w = float(parent_meta.get("wind_weight", 0.01))
        improved = not winning_branch.get("is_control", True)

        candidates = [b for b in all_branches if not b.get("is_control")]
        valid = [b for b in candidates if b.get("status") == "ok"]
        unique = {b.get("harness_sha256") or b["branch_id"] for b in valid}
        control_hash = next((b.get("harness_sha256") for b in all_branches if b.get("is_control")), None)
        unique.discard(control_hash)
        outcome = ("ACCEPT" if improved else "NO_CANDIDATE" if not candidates
                   else "EXEC_ERROR" if not valid else "REJECT")
        sufficient = len(unique) >= 2
        for br in valid:
            if br.get("is_control"):
                continue
            ops = br.get("operators", [])
            dec = br.get("decision", {})
            gain = float(dec.get("composite_gain", 0.0))
            accepted = bool(dec.get("accepted", False))

            self.archive.append({
                "generation": generation,
                "harness_name": br.get("harness_name"),
                "operators": ops,
                "composite_gain": round(gain, 6),
                "accepted": accepted,
                "failure_modes": dec.get("failure_modes", []),
            })

            if enable_meta_evolution:
                for op in ops:
                    if op in self.operator_stats:
                        st = self.operator_stats[op]
                        n_old = st["trials"]
                        st["trials"] = n_old + 1.0
                        if accepted:
                            st["wins"] += 1.0
                        st["mean_gain"] = (st["mean_gain"] * n_old + gain) / (n_old + 1.0)

        old_c = self.weight_step_multiplier
        if enable_meta_evolution:
            if improved:
                win_w = float(winning_branch.get("wind_weight", parent_w))
                w_dir = 1 if win_w > parent_w * 1.02 else (-1 if win_w < parent_w * 0.98 else 0)
                self.consecutive_no_improve = 0
                self.consecutive_same_dir = (self.consecutive_same_dir + 1
                    if w_dir and w_dir == self.last_win_weight_dir else int(w_dir != 0))
                if self.consecutive_same_dir >= 2:
                    self.weight_step_multiplier = min(2.60, 1.12 * self.weight_step_multiplier)
                    self.consecutive_same_dir = 0
                self.last_win_weight_dir = w_dir

                win_ops = winning_branch.get("operators", [])
                win_gain = winning_branch.get("decision", {}).get("composite_gain", 0.0)
                self.reflection_directives.append(
                    f"Gen {generation} WIN ({winning_branch.get('harness_name')}, gain=+{win_gain:.4%}): "
                    f"operators {win_ops} outperformed Keep-Parent control; prioritize building on these mechanisms."
                )
            elif sufficient:
                self.consecutive_same_dir = 0
                self.consecutive_no_improve += 1
                if self.consecutive_no_improve >= 2:
                    self.weight_step_multiplier = float(np.clip(math.sqrt(self.weight_step_multiplier), 1.12, 2.60))
                    self.consecutive_no_improve = 0
                fail_summary = []
                for br in valid:
                    if not br.get("is_control"):
                        fail_summary.append(
                            f"{br.get('harness_name')}:{br.get('decision', {}).get('reject_reasons', [])}"
                        )
                self.reflection_directives.append(
                    f"Gen {generation} HOLD (Control retained): candidates rejected ({'; '.join(fail_summary)}); "
                    f"weight step c={old_c:.3f}->{self.weight_step_multiplier:.3f}."
                )

            else:
                # Missing or insufficient comparisons break consecutive streaks.
                self.consecutive_no_improve = self.consecutive_same_dir = 0

            for rule in synthesized_rules:
                self.reflection_directives.append(
                    f"Gen {generation} SELF-VERIFIER PATCH [{rule['id']}]: {rule.get('rationale', '')}"
                )

        return {
            "outcome": outcome,
            "valid_candidates": len(valid),
            "distinct_nonparent": len(unique),
            "execution_errors": len(candidates) - len(valid),
            "sufficient_for_contraction": sufficient,
            "reject_streak": self.consecutive_no_improve,
            "improved": improved,
            "old_step_multiplier": round(old_c, 4),
            "new_step_multiplier": round(self.weight_step_multiplier, 4),
            "synthesized_verifier_rules": len(synthesized_rules),
            "latest_directive": self.reflection_directives[-1] if self.reflection_directives else "",
        }
