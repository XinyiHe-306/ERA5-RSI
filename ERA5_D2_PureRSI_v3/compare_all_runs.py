"""Unified multi-experiment checkpoint evaluator across Exp0..Exp4 on locked validation masks.

Enforces identical split_identity, normalization, seed=42, random initialization, architecture,
and evaluation mask seeds (spatial=100, variable=101, level=102) across all runs.
Outputs `comparison_all.json` and `comparison_table.md`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import AxialAutoencoder, CHANNELS
from rsi_train import evaluate, write_json
from split_data import PooledFields, digest, load_split
from tail_sampling import load_tail


def parse_named_runs(items: List[str]) -> List[Tuple[str, Path]]:
    out = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=PATH format for --run, got: {item}")
        name, raw_path = item.split("=", 1)
        out.append((name.strip(), Path(raw_path.strip())))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("/mnt/era5-project/ERA5_axial_cache_v1"))
    p.add_argument(
        "--split-dir",
        type=Path,
        default=Path("/mnt/era5-project/ERA5_axial_runs/ERA5_D2_ContinuousHoldout_20261209_s42_split"),
    )
    p.add_argument("--tail-dir", type=Path)
    p.add_argument(
        "--baseline-run",
        type=Path,
        default=Path("/mnt/era5-project/ERA5_axial_runs/ERA5_D2_ContinuousHoldout_20261209_s42"),
    )
    p.add_argument(
        "--run",
        action="append",
        default=[],
        help="Named candidate run in NAME=PATH format (can be passed multiple times).",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--allow-smoke", action="store_true")
    args = p.parse_args()

    if args.output.exists():
        raise ValueError(f"Choose a NEW comparison output directory: {args.output}")
    if args.tail_dir is None:
        args.tail_dir = Path(str(args.split_dir) + "_wind_tail_v1")

    named_runs = [("exp0_baseline", args.baseline_run), *parse_named_runs(args.run)]
    if len(named_runs) < 2:
        raise ValueError("Provide at least one --run NAME=PATH to compare against --baseline-run")

    manifest, arrays, times, _, val_rows, mean, std, identity = load_split(
        args.cache, args.split_dir, args.allow_smoke
    )
    tail, tid, _ = load_tail(args.cache, args.split_dir, args.tail_dir, args.allow_smoke)
    channels = [manifest["channel_names"].index(c) for c in CHANNELS]
    ds = PooledFields(arrays, times, val_rows, channels, mean, std)
    loader = DataLoader(ds, batch_size=args.batch_size)
    lat = np.asarray(manifest["coordinates"]["lat"], dtype=np.float32)

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    area = torch.from_numpy(np.cos(np.deg2rad(lat))).to(device)[None, None, :, None]
    context = {"mean": mean, "std": std, "grid_p95": tail["grid_p95"], "lat": lat}

    loaded_states = []
    ref_arch = None
    ref_cfg = None
    for name, folder in named_runs:
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        st = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if (
            cfg.get("seed") != 42
            or cfg.get("initialization") != "random"
            or cfg.get("split_identity") != identity
            or st.get("split_identity") != identity
            or st["channels"] != list(CHANNELS)
            or not torch.equal(st["mean"], torch.from_numpy(mean))
            or not torch.equal(st["std"], torch.from_numpy(std))
        ):
            raise ValueError(f"{name} violates locked split/seed/normalization protocol")
        if cfg.get("sampling", "uniform") != "uniform":
            raise ValueError(f"{name} must use uniform main-line sampling")
        if ref_arch is not None and st["model_kwargs"] != ref_arch:
            raise ValueError(f"{name} architecture differs from baseline")
        if ref_cfg is not None:
            for k in (
                "seed",
                "world_size",
                "batch_size",
                "global_batch_size",
                "full_prob",
                "no_level_mask",
                "space_only",
                "geo_bias",
                "multiscale_skip",
                "axial_depth",
                "local_3d",
                "num_units",
            ):
                if cfg.get(k) != ref_cfg.get(k):
                    raise ValueError(f"{name} differs on locked training control key: {k}")
        ref_arch = st["model_kwargs"]
        ref_cfg = cfg
        loaded_states.append((name, folder, st, cfg))

    report: Dict[str, object] = {
        "split_identity": identity,
        "tail_identity": tid,
        "independent_test": False,
        "masks": {"spatial": 100, "variable": 101, "level": 102},
        "runs": {},
        "vs_baseline": {},
    }

    runs_dict: Dict[str, dict] = {}
    for name, folder, st, cfg in loaded_states:
        model = AxialAutoencoder(**st["model_kwargs"]).to(device)
        model.load_state_dict(st["model"])
        val_metrics = evaluate(model, loader, area, device, ("spatial", "variable", "level"), context)
        mean_mse = sum(val_metrics[k]["mse"] for k in ("spatial", "variable", "level")) / 3.0
        runs_dict[name] = {
            "checkpoint_sha256": digest(folder / "best.pt"),
            "best_epoch": st["epoch"],
            "best_harness_name": st.get("active_harness_name", cfg.get("method", "standard")),
            "three_mode_mean_mse": mean_mse,
            "validation": val_metrics,
        }
        del model
        print(f"Evaluated {name} (epoch={st['epoch']}): 3-mode MSE={mean_mse:.8f}", flush=True)

    report["runs"] = runs_dict
    base_val = runs_dict["exp0_baseline"]["validation"]
    base_mean_mse = runs_dict["exp0_baseline"]["three_mode_mean_mse"]

    vs_base = {}
    for name, info in runs_dict.items():
        if name == "exp0_baseline":
            continue
        diff_by_kind = {}
        for kind in ("spatial", "variable", "level"):
            b = base_val[kind]
            t = info["validation"][kind]
            row = {
                "mse_pct_change": 100.0 * (t["mse"] / b["mse"] - 1.0) if b["mse"] else None,
            }
            for wk in ("extreme_vector_rmse_m_s", "normal_vector_rmse_m_s", "extreme_peak_mae_m_s"):
                bx, ty = b["wind"][wk], t["wind"][wk]
                row[wk + "_pct_change"] = (
                    100.0 * (ty / bx - 1.0) if (bx is not None and ty is not None and bx > 0) else None
                )
            bb, tb = b["wind"]["extreme_peak_bias_m_s"], t["wind"]["extreme_peak_bias_m_s"]
            row["peak_bias_change_m_s"] = (tb - bb) if (bb is not None and tb is not None) else None
            row["abs_peak_bias_change_m_s"] = (abs(tb) - abs(bb)) if (bb is not None and tb is not None) else None
            diff_by_kind[kind] = row
        vs_base[name] = {
            "three_mode_mean_mse_pct_change": 100.0 * (info["three_mode_mean_mse"] / base_mean_mse - 1.0),
            "by_kind": diff_by_kind,
        }
    report["vs_baseline"] = vs_base

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "comparison_all.json", report)

    # Emit publication-ready Markdown summary table focusing on Spatial & Variable extreme wind + 3-mode MSE
    md_lines = [
        "# Unified Validation Comparison Across RSI Ablation Suite",
        "",
        "| Experiment | Best Epoch | Winning Harness | 3-Mode Mean MSE | Spatial Extreme Wind Vec RMSE (m/s) | Spatial Peak MAE (m/s) | Spatial Peak Bias (m/s) | Spatial Normal Wind RMSE (m/s) | Variable Extreme Wind Vec RMSE (m/s) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in runs_dict.items():
        sp_w = info["validation"]["spatial"]["wind"]
        va_w = info["validation"]["variable"]["wind"]
        fmt = lambda v: f"{v:.4f}" if v is not None else "N/A"
        md_lines.append(
            f"| `{name}` | {info['best_epoch']} | `{info['best_harness_name']}` | "
            f"{info['three_mode_mean_mse']:.8f} | {fmt(sp_w['extreme_vector_rmse_m_s'])} | "
            f"{fmt(sp_w['extreme_peak_mae_m_s'])} | {fmt(sp_w['extreme_peak_bias_m_s'])} | "
            f"{fmt(sp_w['normal_vector_rmse_m_s'])} | {fmt(va_w['extreme_vector_rmse_m_s'])} |"
        )
    (args.output / "comparison_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines), flush=True)


if __name__ == "__main__":
    main()
