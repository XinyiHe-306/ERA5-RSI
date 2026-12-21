"""Isolated counterfactual rollout worker for a single Harness branch (1-GPU/CPU or N-GPU DDP).

Loads identical `parent_state.pt` and `trial_schedule.npz` (strictly non-probe training rows
and locked per-step/per-rank masks), runs `trial_steps` AdamW updates under the assigned
`harness.py`, and evaluates physical wind diagnostics on `probe_rows`.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from harness_sandbox import build_harness_context, load_harness_file
from model import AxialAutoencoder, CHANNELS, SHAPE
from probe_feedback import evaluate_probe, sample_eval_mask
from split_data import load_split
from tail_sampling import load_tail
from asym_wind import TrainingFields


def weighted_error(pred, x, valid, hidden, area, kind):
    target = valid if kind == "full" else valid & hidden
    weights = target * area
    error = torch.where(target, pred - x, 0.0).square()
    return (error * weights).sum((0, 2, 3)), weights.sum((0, 2, 3))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--split-dir", required=True, type=Path)
    p.add_argument("--tail-dir", required=True, type=Path)
    p.add_argument("--parent-state", required=True, type=Path)
    p.add_argument("--schedule", required=True, type=Path)
    p.add_argument("--harness-file", required=True, type=Path)
    p.add_argument("--result-out", required=True, type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--allow-smoke", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    distributed = world_size > 1
    primary = rank == 0

    device = torch.device(args.device)
    if distributed:
        if device.type == "cuda":
            local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")

    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    manifest, arrays, all_times, _, _, mean, std, _ = load_split(
        args.cache, args.split_dir, args.allow_smoke
    )
    tail, _, _ = load_tail(args.cache, args.split_dir, args.tail_dir, args.allow_smoke)
    channel_indices = [manifest["channel_names"].index(name) for name in CHANNELS]
    lat = np.asarray(manifest["coordinates"]["lat"], dtype=np.float32)
    area = torch.from_numpy(np.cos(np.deg2rad(lat))).to(device)[None, None, :, None]

    parent = torch.load(args.parent_state, map_location="cpu", weights_only=True)
    sched = np.load(args.schedule, allow_pickle=False)
    # batch_rows shape: (trial_steps, world_size, batch_size) containing global pool rows from non_probe_rows
    batch_rows = sched["batch_rows"]
    step_kinds = [str(k) for k in sched["step_kinds"].tolist()]
    probe_rows = sched["probe_rows"]
    mask_seed_base = int(sched["mask_seed_base"])

    if batch_rows.shape[1] != world_size:
        raise ValueError(f"Schedule world_size={batch_rows.shape[1]} != worker world_size={world_size}")

    harness = load_harness_file(args.harness_file)
    progress = float(parent["epoch"]) / max(1.0, float(parent["max_epochs"]))
    h_ctx = build_harness_context(mean, std, tail["grid_p95"], device=device, progress=progress)

    torch.manual_seed(int(parent["seed"]) + rank)
    model = AxialAutoencoder(**parent["model_kwargs"]).to(device)
    model.load_state_dict(parent["model"], strict=True)
    train_model = (
        DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
        if distributed
        else model
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    optimizer.load_state_dict(parent["optimizer"])

    # Pool dataset indexed directly over scheduled rows for this rank
    rank_flat_rows = batch_rows[:, rank, :].reshape(-1)
    step_ds = TrainingFields(arrays, all_times, rank_flat_rows, channel_indices, mean, std)
    bsz = batch_rows.shape[2]
    trial_steps = batch_rows.shape[0]

    train_model.train()
    total_logged = torch.zeros(2, device=device, dtype=torch.float64)
    aborted_reason = None

    for step_idx in range(trial_steps):
        offset = step_idx * bsz
        xs, valids, months = [], [], []
        for j in range(bsz):
            f_t, v_t, m_i = step_ds[offset + j]
            xs.append(f_t)
            valids.append(v_t)
            months.append(m_i)
        x = torch.stack(xs, dim=0).to(device)
        valid = torch.stack(valids, dim=0).to(device)
        month = torch.tensor(months, dtype=torch.long, device=device)

        kind = step_kinds[step_idx]
        step_rng = np.random.default_rng(mask_seed_base + step_idx * 31 + rank)
        hidden = sample_eval_mask(bsz, kind, step_rng).to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = train_model(x, valid & ~hidden)
        n, d = weighted_error(pred, x, valid, hidden, area, kind)

        use_wind = harness.wind_weight > 0.0 and kind in ("spatial", "variable")
        if use_wind:
            wind_n, wind_d = harness(pred, x, valid & hidden, month, area, h_ctx)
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

        loss = base + harness.wind_weight * aux
        logged = torch.stack((base.detach(), aux.detach()))
        if distributed:
            dist.all_reduce(logged)
            logged /= world_size

        if not torch.isfinite(logged).all():
            aborted_reason = f"non_finite_loss_at_step_{step_idx}"
            break

        loss.backward()
        if selected.any():
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_logged += logged

    if distributed:
        dist.barrier()

    if primary:
        if aborted_reason is not None:
            payload = {
                "status": "aborted",
                "aborted_reason": aborted_reason,
                "harness_name": harness.name,
                "harness_sha256": harness.sha256,
                "wind_weight": harness.wind_weight,
                "operators": harness.meta.get("operators", []),
                "wall_time_sec": round(time.time() - t0, 3),
            }
        else:
            mean_base, mean_aux = (total_logged / max(1, trial_steps)).tolist()
            probe_eval = evaluate_probe(
                model=model,
                arrays=arrays,
                all_times=all_times,
                probe_rows=probe_rows,
                channel_indices=channel_indices,
                mean=mean,
                std=std,
                grid_p95=tail["grid_p95"],
                lat=lat,
                device=device,
                batch_size=max(4, bsz * 2),
            )
            payload = {
                "status": "ok",
                "harness_name": harness.name,
                "harness_sha256": harness.sha256,
                "wind_weight": harness.wind_weight,
                "operators": harness.meta.get("operators", []),
                "trial_steps": int(trial_steps),
                "trial_train_base_mse": float(mean_base),
                "trial_train_aux_loss": float(mean_aux),
                "probe_summary": probe_eval["summary"],
                "probe_by_kind": probe_eval["by_kind"],
                "wall_time_sec": round(time.time() - t0, 3),
            }
        tmp = args.result_out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(args.result_out)

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
