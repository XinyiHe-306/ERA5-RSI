"""AST-validated execution sandbox for evolved training Harness Python modules.

Ensures every synthesized loss function:
1. Contains zero unsafe imports, I/O, reflection, or global state mutation.
2. Exposes HARNESS_META and compute_auxiliary_loss(pred, target, hidden_valid, month, area, ctx).
3. Builds standardized physical context tensors from training statistics.
"""
from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import torch
import torch.nn.functional as F

from model import CHANNELS

ALLOWED_IMPORTS = {"math", "torch", "torch.nn.functional"}
FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
    "exit",
    "quit",
}
FORBIDDEN_ATTR_PREFIXES = ("__",)

WIND_IDX = tuple(CHANNELS.index(name) for name in ("u10", "v10"))
LOW_U_IDX = tuple(CHANNELS.index(name) for name in ("u_1000hPa", "u_950hPa", "u_900hPa"))
LOW_V_IDX = tuple(CHANNELS.index(name) for name in ("v_1000hPa", "v_950hPa", "v_900hPa"))


class HarnessValidationError(ValueError):
    """Raised when synthesized Harness Python code violates AST or runtime invariants."""


def build_harness_context(
    mean,
    std,
    grid_p95,
    device: torch.device,
    progress: float = 0.0,
) -> Dict[str, Any]:
    """Create immutable tensor dictionary passed as `ctx` to evolved Harness code."""
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device)[None, :, None, None]
    std_t = torch.as_tensor(std, dtype=torch.float32, device=device)[None, :, None, None]
    wind_mean = mean_t[:, list(WIND_IDX)]
    wind_std = std_t[:, list(WIND_IDX)]
    wind_scale = torch.linalg.vector_norm(wind_std)
    thresholds = torch.as_tensor(grid_p95, dtype=torch.float32, device=device)
    return {
        "wind_idx": WIND_IDX,
        "low_u_idx": LOW_U_IDX,
        "low_v_idx": LOW_V_IDX,
        "mean_44": mean_t,
        "std_44": std_t,
        "wind_mean": wind_mean,
        "wind_std": wind_std,
        "wind_scale": wind_scale,
        "grid_p95": thresholds,
        "progress": float(progress),
    }


def validate_harness_ast(source_code: str) -> ast.Module:
    """Static AST security and interface audit for synthesized Python code."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        raise HarnessValidationError(f"SyntaxError in harness code: {exc}") from exc

    has_meta = False
    has_fn = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    raise HarnessValidationError(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod not in ("math", "torch", "torch.nn", "torch.nn.functional"):
                raise HarnessValidationError(f"Forbidden from-import module: {mod}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise HarnessValidationError(f"Forbidden identifier: {node.id}")
        elif isinstance(node, ast.Attribute):
            if any(node.attr.startswith(p) for p in FORBIDDEN_ATTR_PREFIXES):
                raise HarnessValidationError(f"Forbidden dunder attribute access: {node.attr}")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "HARNESS_META":
                    has_meta = True
        elif isinstance(node, ast.FunctionDef) and node.name == "compute_auxiliary_loss":
            has_fn = True
            if len(node.args.args) != 6:
                raise HarnessValidationError(
                    "compute_auxiliary_loss must accept exactly 6 arguments: "
                    "(pred, target, hidden_valid, month, area, ctx)"
                )

    if not has_meta:
        raise HarnessValidationError("Harness must define HARNESS_META dict")
    if not has_fn:
        raise HarnessValidationError("Harness must define compute_auxiliary_loss")
    return tree


class LoadedHarness:
    """Compiled, sandboxed wrapper around an evolved Harness module."""

    def __init__(self, source_code: str, source_path: Path | None = None):
        validate_harness_ast(source_code)
        self.source_code = source_code
        self.source_path = str(source_path) if source_path else "<inline>"
        self.sha256 = hashlib.sha256(source_code.encode("utf-8")).hexdigest()

        safe_builtins = {
            "abs": abs,
            "min": min,
            "max": max,
            "sum": sum,
            "len": len,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "list": list,
            "tuple": tuple,
            "dict": dict,
            "float": float,
            "int": int,
            "bool": bool,
        }

        def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "math":
                return math
            if name == "torch":
                return torch
            if name in ("torch.nn", "torch.nn.functional"):
                if not fromlist:  # dotted import binds the root package
                    return torch
                return torch.nn if name == "torch.nn" else F
            raise ImportError(f"Import blocked by Harness sandbox: {name}")

        safe_builtins["__import__"] = restricted_import
        namespace: Dict[str, Any] = {
            "__builtins__": safe_builtins,
            "torch": torch,
            "F": F,
            "math": math,
        }
        compiled = compile(source_code, self.source_path, "exec")
        exec(compiled, namespace, namespace)

        meta = namespace.get("HARNESS_META")
        fn = namespace.get("compute_auxiliary_loss")
        if not isinstance(meta, dict) or not callable(fn):
            raise HarnessValidationError("Invalid HARNESS_META or compute_auxiliary_loss after exec")

        wind_weight = float(meta.get("wind_weight", 0.01))
        if not math.isfinite(wind_weight) or wind_weight < 0.0 or wind_weight > 0.50:
            raise HarnessValidationError(f"HARNESS_META['wind_weight']={wind_weight} outside [0, 0.50]")

        self.meta: Dict[str, Any] = dict(meta)
        self.wind_weight: float = wind_weight
        self.name: str = str(meta.get("name", f"harness_{self.sha256[:8]}"))
        self._fn: Callable[..., Tuple[torch.Tensor, torch.Tensor]] = fn

    def __call__(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        hidden_valid: torch.Tensor,
        month: torch.Tensor,
        area: torch.Tensor,
        ctx: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        numer, denom = self._fn(pred, target, hidden_valid, month, area, ctx)
        if not torch.is_tensor(numer) or not torch.is_tensor(denom):
            raise HarnessValidationError("compute_auxiliary_loss must return two torch.Tensors (numer, denom)")
        return numer, denom


def load_harness_file(path: Path) -> LoadedHarness:
    return LoadedHarness(path.read_text(encoding="utf-8"), source_path=path)
