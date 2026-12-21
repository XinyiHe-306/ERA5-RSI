"""Train and evaluate the single-hour masked ERA5 autoencoder from the project cache."""
import argparse
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from model import AxialAutoencoder, CHANNELS, LEVELS, SHAPE, DEFAULT_UNITS
from convergence import PlateauControl


from split_data import load_split, PooledFields
from tail_sampling import load_tail
from asym_wind import WindLoss, TrainingFields
from tail_metrics import WindMetrics


def sample_mask(batch, kind, rng):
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
        sample[channels, i:i+h, j:j+w] = True
    return hidden


def weighted_error(pred, x, valid, hidden, area, kind):
    target = valid if kind == "full" else valid & hidden
    weights = target * area
    error = torch.where(target, pred - x, 0).square()
    return (error * weights).sum((0, 2, 3)), weights.sum((0, 2, 3))


@torch.inference_mode()
def evaluate(model, loader, area, device, kinds, wind_context=None):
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
            hidden = sample_mask(len(x), kind, rng).to(device)
            pred = model(x, valid & ~hidden)
            if wind is not None:
                months = loader.dataset.times[cursor:cursor+len(x)].astype("datetime64[M]").astype(int) % 12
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
            "channel_rmse": dict(zip(
                (c for c, keep in zip(CHANNELS, present.tolist()) if keep),
                mse.sqrt().tolist(),
            )),
        }
        if wind is not None:
            results[kind]["wind"] = wind.result()
    return results


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def capture_rng(mask_rng, kind_rng, device):
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "mask": mask_rng.bit_generator.state, "kind": kind_rng.bit_generator.state}


def restore_rng(state, mask_rng, kind_rng, device):
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)
    mask_rng.bit_generator.state = state["mask"]
    kind_rng.bit_generator.state = state["kind"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=200, help="Total epoch safety cap; plateau early stopping can finish earlier")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-prob", type=float, default=0.1)
    parser.add_argument("--no-level-mask", action="store_true")
    parser.add_argument("--space-only", action="store_true", help="Disable cross-level attention for ablation.")
    parser.add_argument("--geo-bias", action=argparse.BooleanOptionalAction, default=True, help="Add pressure and geographic bias to attention scores.")
    parser.add_argument("--multiscale-skip", action=argparse.BooleanOptionalAction, default=True, help="Fuse encoder features into the decoder.")
    parser.add_argument("--axial-depth", type=int, default=2, help="Number of vertical–horizontal attention pairs.")
    parser.add_argument("--local-3d", choices=("off", "uniform", "masked"), default="uniform",
                        help="Refine local 3D windows with uniform or visibility-conditioned strength.")
    parser.add_argument("--allow-smoke", action="store_true")
    parser.add_argument("--num-units", type=int, default=DEFAULT_UNITS,
                        help="Number of complete [axial pairs + local refinement] units")
    parser.add_argument("--resume", type=Path,
                        help="This package's last.pt, containing optimizer and rank RNG states")
    parser.add_argument("--min-epochs", type=int, default=60)
    parser.add_argument("--min-delta", type=float, default=5e-5,
                        help="Absolute masked-validation MSE improvement considered meaningful")
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--stop-patience", type=int, default=15)
    parser.add_argument("--tail-dir", required=True, type=Path)
    parser.add_argument("--wind-weight", type=float, default=0.01)
    parser.add_argument("--gate-width", type=float, default=0.5, help="Wind-speed gate width in m/s")
    args = parser.parse_args()
    try:
        controller = PlateauControl(min_delta=args.min_delta, lr_patience=args.lr_patience,
                                    lr_factor=args.lr_factor, min_lr=args.min_lr,
                                    stop_patience=args.stop_patience, min_epochs=args.min_epochs)
    except ValueError as error:
        parser.error(str(error))
    if not math.isfinite(args.wind_weight) or args.wind_weight < 0:
        parser.error("wind-weight must be finite and nonnegative")
    if not math.isfinite(args.gate_width) or args.gate_width <= 0:
        parser.error("gate-width must be finite and positive")
    if args.min_lr > 3e-4:
        parser.error("--min-lr must not exceed initial AdamW lr=3e-4")
    if args.num_units < 1:
        parser.error("--num-units must be at least 1")
    if args.axial_depth < 1:
        parser.error("--axial-depth must be at least 1")
    if args.space_only and args.local_3d != "off":
        parser.error("--local-3d mixes pressure levels and cannot be combined with --space-only")
    if (min(args.epochs, args.batch_size) < 1 or args.workers < 0 or args.seed < 0
            or not 0 <= args.full_prob < 1):
        parser.error("Invalid epochs, batch size, workers, seed, or full-prob")

    manifest, arrays, times, train_rows, val_rows, mean, std, split_identity = load_split(
        args.cache, args.split_dir, args.allow_smoke)
    tail, tail_identity, _ = load_tail(args.cache, args.split_dir, args.tail_dir, args.allow_smoke)
    smoke = bool(manifest.get("smoke_hours_per_year"))
    indices = [manifest["channel_names"].index(name) for name in CHANNELS]
    lat = np.asarray(manifest["coordinates"]["lat"], dtype=np.float32)
    lon = np.asarray(manifest["coordinates"]["lon"], dtype=np.float32)
    if (lat.shape != (45,) or lon.shape != (57,) or not np.isfinite(lat).all()
            or not np.isfinite(lon).all() or np.any(np.abs(lat) >= 90)):
        raise ValueError("Invalid grid coordinates")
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
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    torch.manual_seed(args.seed)
    mask_rng = np.random.default_rng(args.seed + rank + 1)
    kind_rng = np.random.default_rng(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    area = torch.from_numpy(np.cos(np.deg2rad(lat))).to(device)[None, None, :, None]
    sampler = DistributedSampler(train_fields, seed=args.seed) if distributed else None
    wind_context = {"mean": mean, "std": std, "grid_p95": tail["grid_p95"], "lat": lat}
    wind_loss = WindLoss(mean, std, tail["grid_p95"], args.gate_width, device)
    train_loader = DataLoader(train_fields, batch_size=args.batch_size, shuffle=sampler is None,
                              sampler=sampler, num_workers=args.workers)
    model_kwargs = {"cross_level": not args.space_only, "axial_depth": args.axial_depth,
                    "multiscale_skip": args.multiscale_skip, "local_3d": args.local_3d, "num_units": args.num_units}
    if args.geo_bias:
        model_kwargs["grid_coordinates"] = {
            key: manifest["coordinates"][key] for key in ("lat", "lon")
        }
    model = AxialAutoencoder(**model_kwargs).to(device)
    train_model = DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None,
    ) if distributed else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    kinds = ("spatial", "variable", "level", "full")
    train_kinds = kinds[:2] if args.no_level_mask else kinds[:3]
    best, history, start_epoch = math.inf, [], 1
    checkpoint = args.output / "best.pt"
    config = {key: str(val) if isinstance(val, Path) else val for key, val in vars(args).items()}
    config.update(world_size=world_size, global_batch_size=args.batch_size * world_size,
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  split_identity=split_identity, tail_identity=tail_identity, initialization="random", independent_test=False,
                  sampling="uniform", method="masked wind-speed underestimation with monthly grid P95 gate",
                  wind_scale_m_s=wind_loss.scale.item())
    resumed = None
    continuation_start_epoch = 1
    source_best = None
    if args.resume:
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        checkpoint_type = resumed.get("checkpoint_type")
        if checkpoint_type != "d2_asym_wind_full_state_v1":
            raise ValueError("--resume only accepts this new split experiment; legacy weights forbidden")
        if resumed.get("termination_reason") == "validation_plateau":
            raise ValueError("This checkpoint already met the plateau criterion; use compare_runs.py for evaluation")
        for key in ("cache", "batch_size", "seed", "full_prob", "no_level_mask", "space_only",
                    "geo_bias", "multiscale_skip", "axial_depth", "local_3d", "num_units",
                    "world_size", "device", "workers", "split_identity", "split_dir",
                    "tail_identity", "tail_dir", "sampling", "wind_weight", "gate_width", "wind_scale_m_s"):
            if config[key] != resumed["config"][key]:
                raise ValueError(f"Resume config changed: {key}")
        if not torch.equal(resumed["mean"], torch.from_numpy(mean)) or not torch.equal(resumed["std"], torch.from_numpy(std)):
            raise ValueError("Resume normalization changed")
        if resumed["model_kwargs"] != model_kwargs or resumed["channels"] != list(CHANNELS):
            raise ValueError("Resume architecture, coordinates or channel order changed")
        model.load_state_dict(resumed["model"], strict=True)
        optimizer.load_state_dict(resumed["optimizer"])
        best, history = resumed["best_val_masked_mse"], resumed["history"]
        start_epoch = resumed["epoch"] + 1
        if args.epochs < start_epoch:
            raise ValueError("--epochs must exceed saved epoch; it is the TOTAL target")
        source_best = args.resume.resolve().parent / "best.pt"
        if not source_best.is_file():
            raise ValueError("Keep best.pt beside the source last.pt")
        source_best_state = torch.load(source_best, map_location="cpu", weights_only=True)
        best_record = min(history, key=lambda row: row["selection_mse"])
        if (source_best_state["epoch"] != best_record["epoch"]
                or abs(best_record["selection_mse"]-best) > 1e-10
                or source_best_state["model_kwargs"] != model_kwargs
                or source_best_state["channels"] != list(CHANNELS)
                or source_best_state.get("split_identity") != split_identity
                or source_best_state.get("tail_identity") != tail_identity
                or source_best_state.get("sampling") != "uniform"
                or source_best_state.get("wind_weight") != args.wind_weight
                or source_best_state.get("gate_width") != args.gate_width
                or not torch.equal(source_best_state["mean"], torch.from_numpy(mean))
                or not torch.equal(source_best_state["std"], torch.from_numpy(std))):
            raise ValueError("Source best.pt does not match last.pt history, architecture or normalization")
        controller.load_state_dict(resumed["controller"])
        if controller.last_epoch != resumed["epoch"]:
            raise ValueError("Controller epoch and checkpoint epoch differ")
        continuation_start_epoch = resumed["continuation_start_epoch"]
    if primary:
        if resumed is None or args.resume.resolve().parent != args.output.resolve():
            args.output.mkdir(parents=True, exist_ok=False)
            if resumed is not None:
                shutil.copy2(source_best, checkpoint)
                write_json(args.output / "continuation_source.json", {
                    "last_checkpoint": str(args.resume.resolve()), "best_checkpoint": str(source_best),
                    "source_epoch": resumed["epoch"], "continuation_start_epoch": continuation_start_epoch,
                })
        elif not checkpoint.exists():
            raise ValueError("Resume directory must retain best.pt")
        write_json(args.output / "config.json", config)
        val_loader = DataLoader(val_fields, batch_size=args.batch_size, num_workers=args.workers)
        shutil.copy2(args.split_dir / "split_manifest.json", args.output / "split_manifest.json")
        shutil.copy2(args.tail_dir / "tail_manifest.json", args.output / "tail_manifest.json")
        print(f"Sampling: uniform | wind weight={args.wind_weight:g} | gate width={args.gate_width:g} m/s "
              f"| wind scale={wind_loss.scale.item():.6f} m/s | threshold identity={tail_identity}", flush=True)
        print(f"Parameters: {config['parameter_count']:,} | units: {args.num_units} | workers: {world_size}", flush=True)
    if resumed is not None:
        restore_rng(resumed["rng_by_rank"][rank], mask_rng, kind_rng, device)
    if distributed:
        dist.barrier()

    for epoch in range(start_epoch, args.epochs + 1):
        train_model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        total = torch.zeros(2, device=device, dtype=torch.float64)
        steps = 0
        learning_rates_used = [float(group["lr"]) for group in optimizer.param_groups]
        for x, valid, month in train_loader:
            x, valid = x.to(device), valid.to(device)
            kind = "full" if kind_rng.random() < args.full_prob else str(kind_rng.choice(train_kinds))
            hidden = sample_mask(len(x), kind, mask_rng).to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = train_model(x, valid & ~hidden)
            n, d = weighted_error(pred, x, valid, hidden, area, kind)
            use_wind = args.wind_weight > 0 and kind in ("spatial", "variable")
            if use_wind:
                wind_n, wind_d = wind_loss(pred, x, valid & hidden, month, area)
                denominators = torch.cat((d, wind_d.reshape(1)))
            else:
                denominators = d
            if distributed:
                dist.all_reduce(denominators)
            d = denominators[:len(n)]
            selected = d > 0
            # DDP averages gradients, so use global denominators and scale the
            # rank-local numerators by the number of ranks.
            base = (n[selected] / d[selected]).sum() * world_size / selected.sum().clamp_min(1)
            if use_wind:
                wind_d = denominators[-1]
                aux = wind_n * world_size / torch.where(wind_d > 0, wind_d, 1.0)
            else:
                aux = base.new_zeros(())
            loss = base + args.wind_weight * aux
            logged = torch.stack((base.detach(), aux.detach()))
            if distributed:
                dist.all_reduce(logged)
                logged /= world_size
            if not torch.isfinite(logged).all():
                raise ValueError("Non-finite training loss")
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
            train_objective = train_mse + args.wind_weight * train_wind
            validation = evaluate(model, val_loader, area, device, kinds, wind_context)
            scores = [validation[k]["mse"] for k in kinds[:3] if validation[k]["mse"] is not None]
            if not scores:
                raise ValueError("No valid masked validation targets")
            score = sum(scores) / len(scores)
            control_result = controller.step(score, epoch, optimizer)
            history.append({"epoch": epoch, "train_mse": train_mse, "train_wind_loss": train_wind,
                            "train_objective": train_objective, "selection_mse": score,
                            "validation": {key: val["mse"] for key, val in validation.items()},
                            "validation_details": validation, "learning_rates_used": learning_rates_used,
                            "sampling": {"mode": "uniform"},
                            "convergence": control_result})
            write_json(args.output / "history.json", history)
            print(f"Epoch {epoch}: train_mse={train_mse:.6f} wind_aux={train_wind:.6f} val_masked={score:.8f} "
                  f"lr_used={learning_rates_used[0]:.8g} lr_next={optimizer.param_groups[0]['lr']:.8g} "
                  f"plateau_wait={controller.bad_epochs} stop={control_result['plateau_criterion_met']}", flush=True)
            if score < best:
                best = score
                save_checkpoint(checkpoint, {"model": model.state_dict(), "epoch": epoch, "channels": list(CHANNELS),
                            "cross_level": not args.space_only, "model_kwargs": model_kwargs,
                            "mean": torch.from_numpy(mean),
                            "std": torch.from_numpy(std), "split_identity": split_identity,
                            "tail_identity": tail_identity, "sampling": "uniform",
                            "wind_weight": args.wind_weight, "gate_width": args.gate_width})
        # Synchronize the next LR and the stop decision before checkpointing or
        # any worker starts another epoch. All ranks take the same branch.
        signal = torch.zeros(2, device=device, dtype=torch.float64)
        if primary:
            signal[0] = optimizer.param_groups[0]["lr"]
            signal[1] = float(control_result["plateau_criterion_met"])
        if distributed:
            dist.broadcast(signal, src=0)
        for group in optimizer.param_groups:
            group["lr"] = float(signal[0])
        should_stop = bool(signal[1])
        termination_reason = ("validation_plateau" if should_stop else
                              "max_epochs_reached" if epoch == args.epochs else "running")
        local_rng = capture_rng(mask_rng, kind_rng, device)
        rng_by_rank = [None] * world_size
        if distributed:
            dist.all_gather_object(rng_by_rank, local_rng)
        else:
            rng_by_rank[0] = local_rng
        if primary:
            save_checkpoint(args.output / "last.pt", {
                "checkpoint_type": "d2_asym_wind_full_state_v1", "epoch": epoch,
                "controller": controller.state_dict(),
                "continuation_start_epoch": continuation_start_epoch,
                "termination_reason": termination_reason,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "model_kwargs": model_kwargs, "channels": list(CHANNELS),
                "cross_level": not args.space_only, "mean": torch.from_numpy(mean),
                "std": torch.from_numpy(std), "config": config, "history": history,
                "best_val_masked_mse": best, "rng_by_rank": rng_by_rank,
            })
            write_json(args.output / "training_status.json", {
                "finished": termination_reason != "running", "stopped_epoch": epoch,
                "termination_reason": termination_reason,
                "converged_by_validation_rule": should_stop,
                "continuation_start_epoch": continuation_start_epoch,
                "best_epoch": min(history, key=lambda row: row["selection_mse"])["epoch"],
                "best_val_masked_mse": best, "controller": controller.state_dict(),
            })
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
    write_json(args.output / "metrics.json", {"best_epoch": saved["epoch"],
               "best_val_masked_mse": best, "smoke_test_only": smoke,
               "stopped_epoch": epoch, "termination_reason": termination_reason,
               "converged_by_validation_rule": should_stop, "validation": results,
               "independent_test": False, "split_identity": split_identity})
    x, valid = (value[None].to(device) for value in val_fields[0])
    hidden = torch.zeros_like(valid)
    hidden[:, 24:40, 18:28, 23:33] = True
    visible = valid & ~hidden
    with torch.inference_mode():
        pred, tokens = model(x, visible, return_tokens=True)
    np.savez_compressed(args.output / "example_standardized.npz",
                        target=x[0].cpu().numpy(), reconstruction=pred[0].cpu().numpy(),
                        visible=visible[0].cpu().numpy(), valid=valid[0].cpu().numpy(),
                        tokens=tokens[0].cpu().numpy(), channels=np.asarray(CHANNELS),
                        time=val_fields.times[0])


if __name__ == "__main__":
    main()
