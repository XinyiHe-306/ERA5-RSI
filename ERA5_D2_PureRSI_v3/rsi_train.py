"""Three-Layer Recursive Self-Improvement (Pure RSI) Training Engine for ERA5 D2.

Layer 1 (Inner Loop): 2-GPU DDP optimization of D2 AxialAutoencoder parameters theta.
Layer 2 (Middle Loop): Executable Python Harness synthesis & counterfactual parallel arena selection.
Layer 3 (Outer Loop): Recursive self-evolution of Verifier rules and Meta-Improver operator posteriors.

Protocol Compatibility:
- Uses locked split_identity (21892238...) and tail_identity (63660943...).
- Validation set (7,013 contiguous hours) is strictly untouched by RSI decisions;
  used solely for PlateauControl LR scheduling, early stopping, and best.pt selection.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from asym_wind import TrainingFields
from convergence import PlateauControl
from harness_sandbox import LoadedHarness, build_harness_context
from meta_improver import MetaImprover
from model import AxialAutoencoder, CHANNELS, DEFAULT_UNITS, SHAPE
from probe_feedback import (
    build_stratified_probe,
    evaluate_probe,
    sample_eval_mask,
    score_candidate_vs_control,
)
from self_verifier import SelfEvolvingVerifier
from split_data import PooledFields, load_split
from tail_metrics import WindMetrics
from tail_sampling import load_tail

CODE_DIR = Path(__file__).resolve().parent


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def weighted_error(pred, x, valid, hidden, area, kind):
    target = valid if kind == "full" else valid & hidden
    weights = target * area
    error = torch.where(target, pred - x, 0.0).square()
    return (error * weights).sum((0, 2, 3)), weights.sum((0, 2, 3))


@torch.inference_mode()
def evaluate(model, loader, area, device, kinds, wind_context=None):
    """Exact protocol evaluation function matching baseline & AsymWind train.py."""
    model.eval()
    results = {}
    for offset, kind in enumerate(kinds):
        rng = np.random.default_rng(100 + offset)
        numer = torch.zeros(44, device=device)
        denom = torch.zeros_like(numer)
        wind = WindMetrics(**wind_context) if wind_context is not None else None
        cursor = 0
        for x, valid in loader:
            x, valid = x.to(device), valid.to(device)
            hidden = sample_eval_mask(len(x), kind, rng).to(device)
            pred = model(x, valid & ~hidden)
            if wind is not None:
                months = loader.dataset.times[cursor : cursor + len(x)].astype("datetime64[M]").astype(int) % 12
                wind.update(pred, x, valid, hidden, months, full=kind == "full")
                cursor += len(x)
            n, d = weighted_error(pred, x, valid, hidden, area, kind)
            numer += n
            denom += d
        if not torch.isfinite(numer).all():
            raise ValueError(f"Non-finite {kind} reconstruction errors")
        present = denom > 0
        mse = numer[present] / denom[present]
        results[kind] = {
            "mse": float(mse.mean()) if mse.numel() else None,
            "channel_rmse": dict(
                zip(
                    (c for c, keep in zip(CHANNELS, present.tolist()) if keep),
                    mse.sqrt().tolist(),
                )
            ),
        }
        if wind is not None:
            results[kind]["wind"] = wind.result()
    return results


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def capture_rng(mask_rng, kind_rng, device):
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "mask": mask_rng.bit_generator.state,
        "kind": kind_rng.bit_generator.state,
    }


def restore_rng(state, mask_rng, kind_rng, device):
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)
    mask_rng.bit_generator.state = state["mask"]
    kind_rng.bit_generator.state = state["kind"]


def parse_arena_gpu_groups(arena_gpus_str: str, world_size: int, device_type: str) -> List[Optional[str]]:
    """Partition arena GPUs into parallel slices of size `world_size` (e.g. 8x4090 -> 4 groups of 2 GPUs)."""
    if device_type != "cuda":
        return [None]
    if arena_gpus_str.strip():
        gpu_ids = [g.strip() for g in arena_gpus_str.split(",") if g.strip()]
    else:
        total = torch.cuda.device_count()
        gpu_ids = [str(i) for i in range(total)]
    groups = []
    for idx in range(0, len(gpu_ids), world_size):
        chunk = gpu_ids[idx : idx + world_size]
        if len(chunk) == world_size:
            groups.append(",".join(chunk))
    return groups or [",".join(gpu_ids[:world_size])]


def execute_parallel_arena(
    branches: List[Dict[str, Any]],
    arena_dir: Path,
    cache: Path,
    split_dir: Path,
    tail_dir: Path,
    parent_state_path: Path,
    schedule_path: Path,
    world_size: int,
    device_type: str,
    arena_gpu_groups: List[Optional[str]],
    allow_smoke: bool,
) -> List[Dict[str, Any]]:
    """Run all counterfactual branches in parallel waves across available GPU groups."""
    concurrency = len(arena_gpu_groups)
    completed: List[Dict[str, Any]] = [{} for _ in branches]

    for wave_start in range(0, len(branches), concurrency):
        wave = list(enumerate(branches[wave_start : wave_start + concurrency], start=wave_start))
        procs = []
        for slot_i, (b_idx, br) in enumerate(wave):
            gpu_group = arena_gpu_groups[slot_i % len(arena_gpu_groups)]
            res_path = arena_dir / f"{br['branch_id']}_result.json"
            log_path = arena_dir / f"{br['branch_id']}_worker.log"
            worker_args = [
                str(CODE_DIR / "branch_worker.py"),
                "--cache",
                str(cache),
                "--split-dir",
                str(split_dir),
                "--tail-dir",
                str(tail_dir),
                "--parent-state",
                str(parent_state_path),
                "--schedule",
                str(schedule_path),
                "--harness-file",
                str(br["harness_path"]),
                "--result-out",
                str(res_path),
                "--device",
                device_type,
            ]
            if allow_smoke:
                worker_args.append("--allow-smoke")

            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
            if gpu_group is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu_group

            if world_size > 1:
                port = find_free_port()
                cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    "torch.distributed.run",
                    f"--nproc-per-node={world_size}",
                    "--master-addr=127.0.0.1",
                    f"--master-port={port}",
                    *worker_args,
                ]
            else:
                cmd = [sys.executable, "-u", *worker_args]

            log_fh = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
            procs.append((b_idx, br, proc, log_fh, res_path, log_path))

        for b_idx, br, proc, log_fh, res_path, log_path in procs:
            ret = proc.wait()
            log_fh.close()
            merged = dict(br)
            merged.pop("code", None)
            merged["harness_path"] = str(br["harness_path"])
            if ret == 0 and res_path.is_file():
                worker_out = json.loads(res_path.read_text(encoding="utf-8"))
                merged.update(worker_out)
            else:
                tail_err = log_path.read_text(encoding="utf-8")[-800:] if log_path.is_file() else "unknown_error"
                merged.update({
                    "status": "aborted",
                    "aborted_reason": f"worker_exit_{ret}: {tail_err}",
                    "wall_time_sec": 0.0,
                })
            completed[b_idx] = merged

    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split-dir", required=True, type=Path)
    parser.add_argument("--tail-dir", required=True, type=Path)
    parser.add_argument("--progress-epochs", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-prob", type=float, default=0.1)
    parser.add_argument("--no-level-mask", action="store_true")
    parser.add_argument("--space-only", action="store_true")
    parser.add_argument("--geo-bias", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--multiscale-skip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--axial-depth", type=int, default=2)
    parser.add_argument("--local-3d", choices=("off", "uniform", "masked"), default="uniform")
    parser.add_argument("--allow-smoke", action="store_true")
    parser.add_argument("--num-units", type=int, default=DEFAULT_UNITS)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--min-epochs", type=int, default=60)
    parser.add_argument("--min-delta", type=float, default=5e-5)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--stop-patience", type=int, default=15)

    # Pure RSI arguments
    parser.add_argument("--seed-harness", type=Path, default=CODE_DIR / "harnesses" / "gen0_seed_harness.py")
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--decision-interval", type=int, default=10)
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument("--trial-steps", type=int, default=250)
    parser.add_argument("--probe-size", type=int, default=1024)
    parser.add_argument("--min-composite-gain", type=float, default=0.001)
    parser.add_argument(
        "--llm-backend",
        choices=("compositional_ast", "openai_api", "local_hf"),
        default="compositional_ast",
    )
    parser.add_argument("--api-model", default=os.environ.get("RSI_LLM_MODEL", "gpt-4o"))
    parser.add_argument("--api-base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--hf-model-path", default=os.environ.get("RSI_HF_MODEL_PATH"))
    parser.add_argument(
        "--arena-gpus",
        default=os.environ.get("RSI_ARENA_GPUS", ""),
        help="Comma-separated GPU IDs available for parallel 2-GPU branch arena (e.g. '0,1,2,3,4,5,6,7' on 8x4090).",
    )
    parser.add_argument(
        "--enable-meta-evolution",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Layer-3 recursive self-evolution of Verifier rules & Meta-Improver strategy.",
    )
    parser.add_argument(
        "--enable-safety-guards",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable ONLY in Exp4 ablation to empirically study Reward Hacking & tail overshoot.",
    )
    args = parser.parse_args()

    controller = PlateauControl(
        min_delta=args.min_delta,
        lr_patience=args.lr_patience,
        lr_factor=args.lr_factor,
        min_lr=args.min_lr,
        stop_patience=args.stop_patience,
        min_epochs=args.min_epochs,
    )

    manifest, arrays, times, train_rows, val_rows, mean, std, split_identity = load_split(
        args.cache, args.split_dir, args.allow_smoke
    )
    tail, tail_identity, _ = load_tail(args.cache, args.split_dir, args.tail_dir, args.allow_smoke)
    smoke = bool(manifest.get("smoke_hours_per_year"))
    indices = [manifest["channel_names"].index(name) for name in CHANNELS]
    lat = np.asarray(manifest["coordinates"]["lat"], dtype=np.float32)

    probe_bundle = build_stratified_probe(
        train_rows=train_rows,
        all_times=times,
        tail_data=tail,
        probe_size=args.probe_size,
        seed=20261216,
        allow_smoke=args.allow_smoke,
    )
    probe_rows = probe_bundle["probe_rows"]
    non_probe_rows = probe_bundle["non_probe_rows"]

    train_fields = TrainingFields(arrays, times, train_rows, indices, mean, std)
    val_fields = PooledFields(arrays, times, val_rows, indices, mean, std)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    distributed = world_size > 1
    primary = rank == 0

    device = torch.device(args.device)
    if distributed:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo",
            timeout=datetime.timedelta(hours=2),
        )

    torch.manual_seed(args.seed)
    mask_rng = np.random.default_rng(args.seed + rank + 1)
    kind_rng = np.random.default_rng(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    area = torch.from_numpy(np.cos(np.deg2rad(lat))).to(device)[None, None, :, None]
    sampler = DistributedSampler(train_fields, seed=args.seed) if distributed else None
    wind_context = {"mean": mean, "std": std, "grid_p95": tail["grid_p95"], "lat": lat}
    train_loader = DataLoader(
        train_fields,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.workers,
    )

    model_kwargs = {
        "cross_level": not args.space_only,
        "axial_depth": args.axial_depth,
        "multiscale_skip": args.multiscale_skip,
        "local_3d": args.local_3d,
        "num_units": args.num_units,
    }
    if args.geo_bias:
        model_kwargs["grid_coordinates"] = {key: manifest["coordinates"][key] for key in ("lat", "lon")}

    model = AxialAutoencoder(**model_kwargs).to(device)
    train_model = (
        DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
        if distributed
        else model
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    kinds = ("spatial", "variable", "level", "full")
    train_kinds = kinds[:2] if args.no_level_mask else kinds[:3]

    active_harness_code = args.seed_harness.read_text(encoding="utf-8")
    active_harness = LoadedHarness(active_harness_code, source_path=args.seed_harness)
    verifier = SelfEvolvingVerifier()
    improver = MetaImprover(
        backend=args.llm_backend,
        api_model=args.api_model,
        api_base_url=args.api_base_url,
        api_key_env=args.api_key_env,
        hf_model_path=args.hf_model_path,
        seed=args.seed,
    )

    best, history, start_epoch = math.inf, [], 1
    rsi_generation = 0
    total_arena_wall_sec = 0.0
    checkpoint = args.output / "best.pt"
    wind_scale_val = float(np.hypot(std[CHANNELS.index("u10")], std[CHANNELS.index("v10")]))

    rsi_variant = (
        "reward_hacking_unconstrained"
        if not args.enable_safety_guards
        else ("pure_rsi_3layer" if args.enable_meta_evolution else "first_order_code_ea")
    )
    config = {key: str(val) if isinstance(val, Path) else val for key, val in vars(args).items()}
    config.update(
        world_size=world_size,
        global_batch_size=args.batch_size * world_size,
        parameter_count=sum(p.numel() for p in model.parameters()),
        split_identity=split_identity,
        tail_identity=tail_identity,
        initialization="random",
        independent_test=False,
        sampling="uniform",
        rsi_variant=rsi_variant,
        method=f"3-Layer Pure RSI ({rsi_variant}, backend={args.llm_backend})",
        wind_scale_m_s=wind_scale_val,
    )

    resumed = None
    continuation_start_epoch = 1
    if args.resume:
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resumed.get("checkpoint_type") != "d2_pure_rsi_full_state_v1":
            raise ValueError("--resume requires a d2_pure_rsi_full_state_v1 checkpoint")
        model.load_state_dict(resumed["model"], strict=True)
        optimizer.load_state_dict(resumed["optimizer"])
        best = resumed["best_val_masked_mse"]
        history = resumed["history"]
        start_epoch = resumed["epoch"] + 1
        controller.load_state_dict(resumed["controller"])
        active_harness_code = resumed["active_harness_code"]
        active_harness = LoadedHarness(active_harness_code)
        verifier = SelfEvolvingVerifier.from_state_dict(resumed["verifier_state"])
        improver.load_state_dict(resumed["improver_state"])
        rsi_generation = int(resumed["rsi_generation"])
        total_arena_wall_sec = float(resumed.get("total_arena_wall_sec", 0.0))
        continuation_start_epoch = resumed["continuation_start_epoch"]

    harnesses_dir = args.output / "harnesses_archive"
    arenas_root = args.output / "arenas"
    decisions_jsonl = args.output / "rsi_decisions.jsonl"

    if primary:
        if resumed is None or args.resume.resolve().parent != args.output.resolve():
            args.output.mkdir(parents=True, exist_ok=False)
            harnesses_dir.mkdir(parents=True, exist_ok=True)
            arenas_root.mkdir(parents=True, exist_ok=True)
            if resumed is not None:
                src_best = args.resume.resolve().parent / "best.pt"
                shutil.copy2(src_best, checkpoint)
        else:
            harnesses_dir.mkdir(parents=True, exist_ok=True)
            arenas_root.mkdir(parents=True, exist_ok=True)

        (harnesses_dir / "gen0_active.py").write_text(active_harness_code, encoding="utf-8")
        write_json(args.output / "config.json", config)
        write_json(args.output / "probe_manifest.json", probe_bundle["manifest"])
        verifier.save(args.output / "verifier_state.json")
        improver.save(args.output / "meta_strategy_state.json")
        val_loader = DataLoader(val_fields, batch_size=args.batch_size, num_workers=args.workers)
        shutil.copy2(args.split_dir / "split_manifest.json", args.output / "split_manifest.json")
        shutil.copy2(args.tail_dir / "tail_manifest.json", args.output / "tail_manifest.json")
        arena_gpu_groups = parse_arena_gpu_groups(args.arena_gpus, world_size, device.type)
        print(
            f"Pure RSI [{rsi_variant}] | backend={args.llm_backend} | main world_size={world_size} "
            f"| parallel arena groups={arena_gpu_groups} | probe={len(probe_rows)} hrs",
            flush=True,
        )
    else:
        arena_gpu_groups = []

    if resumed is not None:
        restore_rng(resumed["rng_by_rank"][rank], mask_rng, kind_rng, device)
    if distributed:
        dist.barrier()

    for epoch in range(start_epoch, args.epochs + 1):
        train_model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)

        progress = float(epoch) / max(1.0, float(args.progress_epochs or args.epochs))
        h_ctx = build_harness_context(mean, std, tail["grid_p95"], device=device, progress=progress)

        total = torch.zeros(2, device=device, dtype=torch.float64)
        steps = 0
        learning_rates_used = [float(group["lr"]) for group in optimizer.param_groups]

        for x, valid, month in train_loader:
            x, valid = x.to(device), valid.to(device)
            kind = "full" if kind_rng.random() < args.full_prob else str(kind_rng.choice(train_kinds))
            hidden = sample_eval_mask(len(x), kind, mask_rng).to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = train_model(x, valid & ~hidden)
            n, d = weighted_error(pred, x, valid, hidden, area, kind)

            use_wind = active_harness.wind_weight > 0.0 and kind in ("spatial", "variable")
            if use_wind:
                wind_n, wind_d = active_harness(pred, x, valid & hidden, month, area, h_ctx)
                denominators = torch.cat((d, wind_d.reshape(1)))
            else:
                denominators = d

            if distributed:
                dist.all_reduce(denominators)

            d_base = denominators[: len(n)]
            selected = d_base > 0
            base = (n[selected] / d_base[selected]).sum() * world_size / selected.sum().clamp_min(1)
            if use_wind:
                wd = denominators[-1]
                aux = wind_n * world_size / torch.where(wd > 0, wd, torch.ones_like(wd))
            else:
                aux = base.new_zeros(())

            loss = base + active_harness.wind_weight * aux
            logged = torch.stack((base.detach(), aux.detach()))
            if distributed:
                dist.all_reduce(logged)
                logged /= world_size
            if not torch.isfinite(logged).all():
                raise ValueError(f"Non-finite training loss at epoch {epoch}")

            loss.backward()
            if selected.any():
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += logged
                steps += 1

        if not steps:
            raise ValueError("No valid training targets")

        if primary:
            train_mse, train_wind = (total / steps).tolist()
            train_objective = train_mse + active_harness.wind_weight * train_wind
            validation = evaluate(model, val_loader, area, device, kinds, wind_context)
            scores = [validation[k]["mse"] for k in kinds[:3] if validation[k]["mse"] is not None]
            score = sum(scores) / len(scores)
            control_result = controller.step(score, epoch, optimizer)

            history.append({
                "epoch": epoch,
                "rsi_generation": rsi_generation,
                "active_harness": active_harness.name,
                "active_wind_weight": active_harness.wind_weight,
                "active_operators": active_harness.meta.get("operators", []),
                "train_mse": train_mse,
                "train_wind_loss": train_wind,
                "train_objective": train_objective,
                "selection_mse": score,
                "validation": {key: val["mse"] for key, val in validation.items()},
                "validation_details": validation,
                "learning_rates_used": learning_rates_used,
                "sampling": {"mode": "uniform"},
                "convergence": control_result,
            })
            write_json(args.output / "history.json", history)
            print(
                f"Epoch {epoch} [Gen {rsi_generation} | {active_harness.name} w={active_harness.wind_weight:.5f}]: "
                f"train_mse={train_mse:.6f} val_masked={score:.8f} "
                f"lr={learning_rates_used[0]:.8g}->{optimizer.param_groups[0]['lr']:.8g} "
                f"wait={controller.bad_epochs}",
                flush=True,
            )
            if score < best:
                best = score
                save_checkpoint(
                    checkpoint,
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "rsi_generation": rsi_generation,
                        "active_harness_name": active_harness.name,
                        "active_harness_sha256": active_harness.sha256,
                        "active_harness_code": active_harness_code,
                        "channels": list(CHANNELS),
                        "cross_level": not args.space_only,
                        "model_kwargs": model_kwargs,
                        "mean": torch.from_numpy(mean),
                        "std": torch.from_numpy(std),
                        "split_identity": split_identity,
                        "tail_identity": tail_identity,
                        "sampling": "uniform",
                        "wind_weight": active_harness.wind_weight,
                        "gate_width": float(active_harness.meta.get("gate_width", 0.5)),
                    },
                )

        # Synchronize LR and stop flag across DDP ranks
        signal = torch.zeros(2, device=device, dtype=torch.float64)
        if primary:
            signal[0] = optimizer.param_groups[0]["lr"]
            signal[1] = float(control_result["plateau_criterion_met"])
        if distributed:
            dist.broadcast(signal, src=0)
        for group in optimizer.param_groups:
            group["lr"] = float(signal[0])
        should_stop = bool(signal[1])

        # ======================================================================
        # THREE-LAYER PURE RSI EVOLUTION STEP (Triggered every decision_interval)
        # ======================================================================
        should_evolve = (
            not should_stop
            and epoch < args.epochs
            and args.num_candidates > 0
            and epoch >= args.warmup_epochs
            and ((epoch - args.warmup_epochs) % args.decision_interval == 0)
        )
        if should_evolve:
            rsi_generation += 1
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if distributed:
                dist.barrier()

            next_code_box = [active_harness_code]
            if primary:
                arena_t0 = time.time()
                gen_dir = arenas_root / f"gen_{rsi_generation:02d}_epoch_{epoch:03d}"
                gen_dir.mkdir(parents=True, exist_ok=True)

                # 1. Measure current parent probe diagnostics (strictly on probe_rows!)
                parent_probe = evaluate_probe(
                    model=model,
                    arrays=arrays,
                    all_times= times,
                    probe_rows=probe_rows,
                    channel_indices=indices,
                    mean=mean,
                    std=std,
                    grid_p95=tail["grid_p95"],
                    lat=lat,
                    device=device,
                    batch_size=max(4, args.batch_size * 2),
                )["summary"]

                # 2. Layer-2 Meta-Improver proposes K pre-flight-verified Python Harnesses
                verifier_before = verifier.state_dict()
                strategy_before = improver.state_dict()
                check_p95 = tail["grid_p95"]
                if args.allow_smoke:
                    # Synthetic fixtures can have only January. Preflight uses months 0,6,11.
                    check_p95 = check_p95.copy()
                    available = np.isfinite(check_p95).all(axis=(1,2))
                    if available.any():
                        check_p95[~available] = check_p95[available][0]
                proposals = improver.propose_candidates(
                    generation=rsi_generation,
                    num_candidates=args.num_candidates,
                    parent_code=active_harness_code,
                    parent_meta=active_harness.meta,
                    parent_probe=parent_probe,
                    verifier=verifier,
                    mean=mean,
                    std=std,
                    grid_p95=check_p95,
                    lat=lat,
                    enable_meta_evolution=args.enable_meta_evolution,
                    enable_safety_guards=args.enable_safety_guards,
                )

                write_json(gen_dir / "slot_audit.json", improver.slot_audit)
                if len(proposals) != args.num_candidates:
                    print(f"WARNING: {len(proposals)}/{args.num_candidates} slots filled. See {gen_dir}/slot_audit.json", flush=True)
                # 3. Prepare counterfactual rollout parent checkpoint & locked non-probe schedule
                parent_state_path = gen_dir / "parent_state.pt"
                parent_payload = {
                    "epoch": epoch,
                    "max_epochs": args.progress_epochs or args.epochs,
                    "seed": args.seed,
                    "model_kwargs": model_kwargs,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                }
                save_checkpoint(parent_state_path, parent_payload)
                parent_sha256 = hashlib.sha256(parent_state_path.read_bytes()).hexdigest()

                sched_rng = np.random.default_rng(args.seed + 10007 * rsi_generation)
                total_needed = args.trial_steps * world_size * args.batch_size
                replace_flag = len(non_probe_rows) < total_needed
                sampled_rows = sched_rng.choice(non_probe_rows, size=total_needed, replace=replace_flag)
                batch_rows = sampled_rows.reshape(args.trial_steps, world_size, args.batch_size)
                step_kinds = np.array([
                    "full" if sched_rng.random() < args.full_prob else str(sched_rng.choice(train_kinds))
                    for _ in range(args.trial_steps)
                ])
                schedule_path = gen_dir / "trial_schedule.npz"
                np.savez_compressed(
                    schedule_path,
                    batch_rows=batch_rows,
                    step_kinds=step_kinds,
                    probe_rows=probe_rows,
                    mask_seed_base=np.int64(700000 + 1000 * rsi_generation),
                )

                ctrl_path = gen_dir / "control_keep.py"
                ctrl_path.write_text(active_harness_code, encoding="utf-8")
                arena_branches: List[Dict[str, Any]] = [
                    {
                        "branch_id": "control_keep",
                        "is_control": True,
                        "harness_name": active_harness.name,
                        "harness_path": ctrl_path,
                        "code": active_harness_code,
                        "operators": active_harness.meta.get("operators", []),
                    }
                ]
                for prop in proposals:
                    c_path = gen_dir / f"{prop['branch_id']}.py"
                    c_path.write_text(prop["code"], encoding="utf-8")
                    (harnesses_dir / f"gen{rsi_generation:02d}_{prop['branch_id']}.py").write_text(
                        prop["code"], encoding="utf-8"
                    )
                    arena_branches.append({
                        **prop,
                        "is_control": False,
                        "harness_path": c_path,
                    })

                # 4. Run 4-branch arena across parallel GPU groups
                evaluated_branches = execute_parallel_arena(
                    branches=arena_branches,
                    arena_dir=gen_dir,
                    cache=args.cache,
                    split_dir=args.split_dir,
                    tail_dir=args.tail_dir,
                    parent_state_path=parent_state_path,
                    schedule_path=schedule_path,
                    world_size=world_size,
                    device_type=device.type,
                    arena_gpu_groups=arena_gpu_groups,
                    allow_smoke=args.allow_smoke,
                )
                # Remove temporary parent_state.pt to save disk while keeping its sha256 & schedule!
                if parent_state_path.exists():
                    parent_state_path.unlink()

                control_branch = evaluated_branches[0]
                if control_branch.get("status") != "ok":
                    raise RuntimeError(f"Control branch failed in RSI arena: {control_branch}")
                control_summary = control_branch["probe_summary"]
                control_branch["decision"] = {
                    "accepted": True,
                    "composite_gain": 0.0,
                    "reject_reasons": [],
                    "failure_modes": [],
                    "gains": {},
                }

                # 5. Score candidates against Keep-Parent Control branch
                accepted_candidates = []
                for br in evaluated_branches[1:]:
                    if br.get("status") != "ok":
                        br["decision"] = {
                            "accepted": False,
                            "composite_gain": -1.0,
                            "reject_reasons": [br.get("aborted_reason", "worker_aborted")],
                            "failure_modes": ["runtime_abort"],
                            "gains": {},
                        }
                        continue
                    dec = score_candidate_vs_control(
                        control_summary=control_summary,
                        candidate_summary=br["probe_summary"],
                        dynamic_rules=verifier.dynamic_probe_rules,
                        enable_safety_guards=args.enable_safety_guards,
                        min_composite_gain=args.min_composite_gain,
                    )
                    br["decision"] = dec
                    if dec["accepted"]:
                        accepted_candidates.append(br)

                if accepted_candidates:
                    accepted_candidates.sort(
                        key=lambda item: item["decision"]["composite_gain"], reverse=True
                    )
                    winner = accepted_candidates[0]
                    winning_code = Path(winner["harness_path"]).read_text(encoding="utf-8")
                    (harnesses_dir / f"gen{rsi_generation:02d}_WINNER_{winner['harness_name']}.py").write_text(
                        winning_code, encoding="utf-8"
                    )
                else:
                    winner = control_branch
                    winning_code = active_harness_code

                # 6. Layer-3 Outer Recursive Loop: Evolve Verifier Rules & Meta-Improver Strategy
                synthesized_rules = verifier.assimilate_generation_feedback(
                    generation=rsi_generation,
                    branch_evaluations=[b for b in evaluated_branches if b.get("status") == "ok"],
                    enable_meta_evolution=args.enable_meta_evolution and args.enable_safety_guards,
                )
                meta_update = improver.update_meta_strategy(
                    generation=rsi_generation,
                    parent_meta=active_harness.meta,
                    winning_branch=winner,
                    all_branches=evaluated_branches,
                    synthesized_rules=synthesized_rules,
                    enable_meta_evolution=args.enable_meta_evolution,
                )
                verifier.save(args.output / "verifier_state.json")
                improver.save(args.output / "meta_strategy_state.json")

                arena_wall = time.time() - arena_t0
                total_arena_wall_sec += arena_wall
                decision_record = {
                    "generation": rsi_generation,
                    "epoch": epoch,
                    "parent_checkpoint_sha256": parent_sha256,
                    "parent_harness_name": active_harness.name,
                    "parent_harness_sha256": active_harness.sha256,
                    "parent_probe_summary": parent_probe,
                    "enable_meta_evolution": args.enable_meta_evolution,
                    "enable_safety_guards": args.enable_safety_guards,
                    "min_composite_gain": args.min_composite_gain,
                    "dynamic_rules_active_during_selection": verifier_before["dynamic_probe_rules"],
                    "outcome": meta_update["outcome"],
                    "slot_audit": improver.slot_audit,
                    "branches": evaluated_branches,
                    "selected_branch_id": winner["branch_id"],
                    "selected_harness_name": winner["harness_name"],
                    "adopted_new_harness": not winner.get("is_control", False),
                    "selected_composite_gain": winner["decision"]["composite_gain"],
                    "newly_synthesized_verifier_rules": synthesized_rules,
                    "meta_strategy_update": meta_update,
                    "step_multiplier_before": strategy_before["weight_step_multiplier"],
                    "step_multiplier_after": improver.weight_step_multiplier,
                    "arena_wall_time_sec": round(arena_wall, 3),
                    "cumulative_arena_wall_time_sec": round(total_arena_wall_sec, 3),
                }
                append_jsonl(decisions_jsonl, decision_record)
                next_code_box[0] = winning_code
                print(
                    f"  [RSI Gen {rsi_generation}] Selected={winner['branch_id']} ({winner['harness_name']}) "
                    f"| gain={winner['decision']['composite_gain']:+.5f} "
                    f"| new_rules={len(synthesized_rules)} | c={improver.weight_step_multiplier:.3f} "
                    f"| wall={arena_wall:.1f}s",
                    flush=True,
                )

            if distributed:
                dist.broadcast_object_list(next_code_box, src=0)
            active_harness_code = next_code_box[0]
            active_harness = LoadedHarness(active_harness_code)

        termination_reason = (
            "validation_plateau"
            if should_stop
            else ("max_epochs_reached" if epoch == args.epochs else "running")
        )
        local_rng = capture_rng(mask_rng, kind_rng, device)
        rng_by_rank = [None] * world_size
        if distributed:
            dist.all_gather_object(rng_by_rank, local_rng)
        else:
            rng_by_rank[0] = local_rng

        if primary:
            save_checkpoint(
                args.output / "last.pt",
                {
                    "checkpoint_type": "d2_pure_rsi_full_state_v1",
                    "epoch": epoch,
                    "rsi_generation": rsi_generation,
                    "active_harness_code": active_harness_code,
                    "verifier_state": verifier.state_dict(),
                    "improver_state": improver.state_dict(),
                    "total_arena_wall_sec": total_arena_wall_sec,
                    "controller": controller.state_dict(),
                    "continuation_start_epoch": continuation_start_epoch,
                    "termination_reason": termination_reason,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_kwargs": model_kwargs,
                    "channels": list(CHANNELS),
                    "cross_level": not args.space_only,
                    "mean": torch.from_numpy(mean),
                    "std": torch.from_numpy(std),
                    "config": config,
                    "history": history,
                    "best_val_masked_mse": best,
                    "rng_by_rank": rng_by_rank,
                },
            )
            write_json(
                args.output / "training_status.json",
                {
                    "finished": termination_reason != "running",
                    "stopped_epoch": epoch,
                    "rsi_generation": rsi_generation,
                    "active_harness": active_harness.name,
                    "total_arena_wall_sec": round(total_arena_wall_sec, 3),
                    "termination_reason": termination_reason,
                    "converged_by_validation_rule": should_stop,
                    "continuation_start_epoch": continuation_start_epoch,
                    "best_epoch": min(history, key=lambda row: row["selection_mse"])["epoch"],
                    "best_val_masked_mse": best,
                    "controller": controller.state_dict(),
                },
            )

        if distributed:
            dist.barrier()
        if should_stop:
            break

    if distributed:
        dist.destroy_process_group()
    if not primary:
        return

    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    results = evaluate(model, val_loader, area, device, kinds, wind_context)
    write_json(
        args.output / "metrics.json",
        {
            "best_epoch": saved["epoch"],
            "best_rsi_generation": saved.get("rsi_generation", 0),
            "best_harness_name": saved.get("active_harness_name", active_harness.name),
            "best_val_masked_mse": best,
            "total_rsi_generations": rsi_generation,
            "total_arena_wall_sec": round(total_arena_wall_sec, 3),
            "synthesized_verifier_rules_count": len(verifier.dynamic_probe_rules),
            "smoke_test_only": smoke,
            "stopped_epoch": epoch,
            "termination_reason": termination_reason,
            "converged_by_validation_rule": should_stop,
            "validation": results,
            "independent_test": False,
            "split_identity": split_identity,
        },
    )
    x, valid = (value[None].to(device) for value in val_fields[0])
    hidden = torch.zeros_like(valid)
    hidden[:, 24:40, 18:28, 23:33] = True
    visible = valid & ~hidden
    with torch.inference_mode():
        pred, tokens = model(x, visible, return_tokens=True)
    np.savez_compressed(
        args.output / "example_standardized.npz",
        target=x[0].cpu().numpy(),
        reconstruction=pred[0].cpu().numpy(),
        visible=visible[0].cpu().numpy(),
        valid=valid[0].cpu().numpy(),
        tokens=tokens[0].cpu().numpy(),
        channels=np.asarray(CHANNELS),
        time=val_fields.times[0],
    )


if __name__ == "__main__":
    main()
