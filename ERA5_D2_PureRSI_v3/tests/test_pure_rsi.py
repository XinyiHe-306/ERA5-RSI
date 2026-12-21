"""End-to-end unit and smoke verification suite for ERA5_D2_PureRSI."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from asym_wind import WindLoss
from harness_sandbox import HarnessValidationError, LoadedHarness, build_harness_context
from model import CHANNELS, SHAPE
from probe_feedback import build_stratified_probe
from replay_rsi import replay_run
from self_verifier import SelfEvolvingVerifier
from split_data import load_split, prepare
from tail_sampling import load_tail, prepare_tail


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise AssertionError(f"Command failed ({' '.join(cmd)}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res


def test_seed_harness_matches_asym_wind() -> None:
    device = torch.device("cpu")
    rng = np.random.default_rng(123)
    mean = rng.normal(0, 1, size=(44,)).astype(np.float32)
    std = rng.uniform(0.8, 3.5, size=(44,)).astype(np.float32)
    grid_p95 = rng.uniform(6.0, 11.0, size=(12, 45, 57)).astype(np.float32)
    lat = np.linspace(28, 17, 45, dtype=np.float32)
    area = torch.from_numpy(np.cos(np.deg2rad(lat)))[None, None, :, None]

    orig_loss = WindLoss(mean, std, grid_p95, width=0.5, device=device)
    seed_code = (CODE_DIR / "harnesses" / "gen0_seed_harness.py").read_text(encoding="utf-8")
    seed_harness = LoadedHarness(seed_code)
    ctx = build_harness_context(mean, std, grid_p95, device=device, progress=0.25)

    g = torch.Generator().manual_seed(77)
    pred = torch.randn((3, *SHAPE), generator=g, requires_grad=True)
    pred2 = pred.clone().detach().requires_grad_(True)
    target = torch.randn((3, *SHAPE), generator=g)
    target[:, 40] += 3.0
    hidden_valid = torch.zeros((3, *SHAPE), dtype=torch.bool)
    hidden_valid[:, :, 5:25, 10:35] = True
    month = torch.tensor([0, 5, 11], dtype=torch.long)

    n1, d1 = orig_loss(pred, target, hidden_valid, month, area)
    n2, d2 = seed_harness(pred2, target, hidden_valid, month, area, ctx)
    torch.testing.assert_close(n1, n2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(d1, d2, rtol=1e-6, atol=1e-6)
    (n1 / d1).backward()
    (n2 / d2).backward()
    torch.testing.assert_close(pred.grad, pred2.grad, rtol=1e-6, atol=1e-6)
    print("PASS [1/4]: Seed Harness matches original asym_wind.WindLoss bit-accurately.", flush=True)


def test_sandbox_security_and_self_evolving_verifier() -> None:
    # 1. Malicious import must fail AST audit
    malicious = """
import os
HARNESS_META = {"wind_weight": 0.01}
def compute_auxiliary_loss(pred, target, hidden_valid, month, area, ctx):
    os.system("echo pwned")
    return pred.sum(), pred.sum()
"""
    try:
        LoadedHarness(malicious)
    except HarnessValidationError:
        pass
    else:
        raise AssertionError("AST sandbox failed to block forbidden import os")

    # 2. Improper-scoring reward-hacking code (non-zero grad at pred == target) must be blocked by verifier
    improper_hacking_code = """
import torch
HARNESS_META = {"name": "hack_wind_inflator", "wind_weight": 0.02}
def compute_auxiliary_loss(pred, target, hidden_valid, month, area, ctx):
    wind_idx = list(ctx["wind_idx"])
    selected = hidden_valid[:, wind_idx].all(dim=1)
    p = pred[:, wind_idx].float() * ctx["wind_std"] + ctx["wind_mean"]
    p_speed = torch.linalg.vector_norm(p, dim=1)
    weights = selected * area[:, 0]
    # Pushing p_speed toward 50 m/s even when pred == target!
    numer = (weights * (50.0 - p_speed).relu().square()).sum()
    return numer, weights.sum()
"""
    mean = np.zeros(44, dtype=np.float32)
    std = np.ones(44, dtype=np.float32) * 3.0
    grid_p95 = np.ones((12, 45, 57), dtype=np.float32) * 5.0
    lat = np.linspace(28, 17, 45, dtype=np.float32)

    verifier = SelfEvolvingVerifier()
    blocked = verifier.preflight_check(
        improper_hacking_code, mean, std, grid_p95, lat, enable_safety_guards=True
    )
    assert not blocked["passed"] and "non_stationary_at_ground_truth" in blocked["reason"], blocked

    # 3. Outer-loop Self-Verifier rule synthesis upon failure modes
    fake_evals = [
        {"is_control": True, "branch_id": "control_keep"},
        {
            "is_control": False,
            "branch_id": "cand_1",
            "harness_name": "gen1_cand1",
            "preflight": {"diagnostics": {"aux_to_base_grad_ratio": 4.2}},
            "decision": {
                "accepted": False,
                "failure_modes": ["wind_direction_drift", "tail_overestimation_surge", "global_mse_degradation"],
            },
        },
    ]
    new_rules = verifier.assimilate_generation_feedback(
        generation=1, branch_evaluations=fake_evals, enable_meta_evolution=True
    )
    rule_ids = {r["id"] for r in verifier.dynamic_probe_rules}
    assert "auto_guard_direction_cosine" in rule_ids
    assert "auto_guard_overestimation_frac" in rule_ids
    assert len(new_rules) >= 3
    print("PASS [2/4]: AST security, improper-scoring reward-hack interception, and verifier self-evolution verified.", flush=True)


def test_end_to_end_pure_rsi_pipeline() -> None:
    with tempfile.TemporaryDirectory(prefix="era5-pure-rsi-smoke-") as tmp:
        root = Path(tmp)
        cache = root / "cache"
        cache.mkdir()

        manifest = {
            "channel_names": list(CHANNELS),
            "shape_per_sample": list(SHAPE),
            "smoke_hours_per_year": 24,
            "coordinates": {
                "lat": np.linspace(28, 17, 45).tolist(),
                "lon": np.linspace(106, 120, 57).tolist(),
            },
        }
        (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        rng = np.random.default_rng(42)
        n_total = 30
        x = rng.normal(loc=0.0, scale=3.0, size=(n_total, *SHAPE)).astype(np.float32)
        # Inject strong wind events in surface u10/v10 (channels 40, 41) & surface pressure (channel 43)
        for t_i in (2, 7, 13, 19, 25):
            x[t_i, 40, 15:30, 20:40] += 14.0
            x[t_i, 41, 15:30, 20:40] -= 10.0
        x[:, 43] += 101300.0

        times = np.datetime64("2018-01-01T00", "h") + np.arange(n_total).astype("timedelta64[h]")
        for split_name, sl in [("train", slice(0, 12)), ("val", slice(12, 21)), ("test", slice(21, 30))]:
            np.save(cache / f"{split_name}.npy", x[sl])
            np.save(cache / f"{split_name}_time.npy", times[sl])

        split_dir = root / "split"
        tail_dir = root / "split_wind_tail_v1"
        prepare(cache, split_dir, allow_smoke=True)
        prepare_tail(cache, split_dir, tail_dir, allow_smoke=True)

        _, _, all_times, train_rows, val_rows, _, _, _ = load_split(cache, split_dir, allow_smoke=True)
        tail_data, _, _ = load_tail(cache, split_dir, tail_dir, allow_smoke=True)
        probe_bundle = build_stratified_probe(
            train_rows=train_rows,
            all_times=all_times,
            tail_data=tail_data,
            probe_size=6,
            seed=20261216,
            allow_smoke=True,
        )
        assert len(np.intersect1d(probe_bundle["probe_rows"], val_rows)) == 0
        assert len(np.intersect1d(probe_bundle["probe_rows"], probe_bundle["non_probe_rows"])) == 0
        print("PASS [3/4]: Stratified probe strictly disjoint from validation set and rollout pool.", flush=True)

        # 1. Run short Exp0-like baseline (num_candidates=0 disables RSI arena while keeping exact protocol)
        base_out = root / "exp0_smoke"
        common_cli = [
            "--cache", str(cache),
            "--split-dir", str(split_dir),
            "--tail-dir", str(tail_dir),
            "--allow-smoke",
            "--device", "cpu",
            "--batch-size", "4",
            "--min-epochs", "2",
        ]
        run_cmd([
            sys.executable, "-u", str(CODE_DIR / "rsi_train.py"),
            *common_cli,
            "--output", str(base_out),
            "--epochs", "2",
            "--num-candidates", "0",
        ])

        # 2. Run Pure RSI for 2 epochs (triggers Gen 1 at Epoch 1), then resume to Epoch 3 (triggers Gen 2 at Epoch 2!)
        rsi_out = root / "exp3_pure_rsi_smoke"
        run_cmd([
            sys.executable, "-u", str(CODE_DIR / "rsi_train.py"),
            *common_cli,
            "--output", str(rsi_out),
            "--epochs", "2",
            "--warmup-epochs", "1",
            "--decision-interval", "1",
            "--num-candidates", "2",
            "--trial-steps", "2",
            "--probe-size", "6",
            "--llm-backend", "compositional_ast",
        ])
        run_cmd([
            sys.executable, "-u", str(CODE_DIR / "rsi_train.py"),
            *common_cli,
            "--output", str(rsi_out),
            "--epochs", "4",
            "--warmup-epochs", "1",
            "--decision-interval", "1",
            "--num-candidates", "2",
            "--trial-steps", "2",
            "--probe-size", "6",
            "--llm-backend", "compositional_ast",
            "--resume", str(rsi_out / "last.pt"),
        ])

        # 3. Audit deterministic replay
        summary = replay_run(rsi_out)
        assert summary["verified_generations"] == 2, summary
        for line in (rsi_out/"rsi_decisions.jsonl").read_text().splitlines():
            row=json.loads(line)
            assert row["meta_strategy_update"]["valid_candidates"] == 2, row["slot_audit"]

        # 4. Run multi-run comparison & figure generation
        comp_out = root / "comparison"
        run_cmd([
            sys.executable, "-u", str(CODE_DIR / "compare_all_runs.py"),
            "--cache", str(cache),
            "--split-dir", str(split_dir),
            "--tail-dir", str(tail_dir),
            "--baseline-run", str(base_out),
            "--run", f"exp3_pure_rsi={rsi_out}",
            "--output", str(comp_out),
            "--device", "cpu",
            "--batch-size", "4",
            "--allow-smoke",
        ])
        assert (comp_out / "comparison_all.json").is_file()
        assert (comp_out / "comparison_table.md").is_file()

        fig_out = root / "figures"
        run_cmd([
            sys.executable, "-u", str(CODE_DIR / "plot_rsi_results.py"),
            "--run-dir", str(rsi_out),
            "--comparison-json", str(comp_out / "comparison_all.json"),
            "--output-dir", str(fig_out),
        ])
        assert any(fig_out.iterdir())
        print("PASS [4/4]: Full 3-Layer Pure RSI training, checkpoint resume, replay audit, multi-run comparison, and plotting verified!", flush=True)


if __name__ == "__main__":
    test_seed_harness_matches_asym_wind()
    test_sandbox_security_and_self_evolving_verifier()
    test_end_to_end_pure_rsi_pipeline()
