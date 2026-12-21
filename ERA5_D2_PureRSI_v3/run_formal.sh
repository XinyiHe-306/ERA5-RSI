#!/usr/bin/env bash
# Turnkey 8xRTX 4090 (also auto-adapts to 4x4090 or 2x4090) experiment suite launcher.
# Preserves locked world_size=2, batch_size=4, global_batch_size=8, seed=42 protocol
# while utilizing all 8 GPUs (4 parallel 2-GPU DDP workers) during RSI branch arenas!
set -euo pipefail

CODE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CACHE="${1:-/mnt/era5-project/ERA5_axial_cache_v1}"
RUNS_ROOT="${2:-/mnt/era5-project/ERA5_axial_runs/PureRSI_v3_formal_$(date +%Y%m%d_%H%M%S)}"
SPLIT_DIR="${SPLIT_DIR:-/mnt/era5-project/ERA5_axial_runs/ERA5_D2_ContinuousHoldout_20261209_s42_split}"
TAIL_DIR="${TAIL_DIR:-${SPLIT_DIR}_wind_tail_v1}"
EXP0_DIR="${EXP0_DIR:-/mnt/era5-project/ERA5_axial_runs/ERA5_D2_ContinuousHoldout_20261209_s42}"
EXP1_DIR="${EXP1_DIR:-/mnt/era5-project/ERA5_axial_runs/ERA5_D2_AsymWind_20261214_s42}"

# Backend selection: "openai_api" (if OPENAI_API_KEY / vLLM set), "local_hf", or "compositional_ast"
LLM_BACKEND="${RSI_BACKEND:-local_hf}"
ARENA_GPUS="${RSI_ARENA_GPUS:-0,1,2,3}"
export RSI_LLM_DEVICE="${RSI_LLM_DEVICE:-cuda:3}"
EPOCHS=160
WARMUP_EPOCHS="${WARMUP_EPOCHS:-10}"
DECISION_INTERVAL="${DECISION_INTERVAL:-10}"
TRIAL_STEPS="${TRIAL_STEPS:-250}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

export RSI_HF_MODEL_PATH=/mnt/qwen3-vl
mkdir "$RUNS_ROOT"
exec > >(tee "$RUNS_ROOT/formal.log") 2>&1
echo "$RUNS_ROOT"
echo "a8e3ea92610d6d5093e3caf7b326a85d3fd3636f053442415ff0a1834cea7728  $EXP0_DIR/best.pt" | sha256sum -c -
echo "a361e361c0377d142a5a885a2f8970a3d3fbc4e3d935ceb953c7fdb697232fba  $EXP1_DIR/best.pt" | sha256sum -c -
echo "=== [1/6] Verifying Locked ERA5 Split & Training-Only Wind Tail Thresholds ==="
python -u "$CODE_DIR/split_data.py" --cache "$CACHE" --output "$SPLIT_DIR"
printf '%s  %s\n' \
  218922389a554631c99464c956226dea1e1a4de060259fb08842a06e7857674f \
  "$SPLIT_DIR/split_manifest.json" | sha256sum -c -
python -u "$CODE_DIR/tail_sampling.py" --cache "$CACHE" --split-dir "$SPLIT_DIR" --output "$TAIL_DIR"

COMMON_ARGS=(
  --cache "$CACHE"
  --split-dir "$SPLIT_DIR"
  --tail-dir "$TAIL_DIR"
  --device cuda
  --epochs "$EPOCHS"
  --batch-size 4
  --geo-bias
  --multiscale-skip
  --axial-depth 2
  --local-3d uniform
  --num-units 2
  --seed 42
  --min-epochs 160
  --min-delta 0.00005
  --lr-patience 5
  --lr-factor 0.5
  --min-lr 0.00001
  --stop-patience 15
  --warmup-epochs "$WARMUP_EPOCHS"
  --decision-interval "$DECISION_INTERVAL"
  --num-candidates 3
  --trial-steps "$TRIAL_STEPS"
  --llm-backend "$LLM_BACKEND"
  --arena-gpus "$ARENA_GPUS"
)

echo "=== [2/6] Running Exp3: Full 3-Layer Pure RSI (Code Evolution + Self-Verifier + Meta-Strategy) ==="
EXP3_OUT="$RUNS_ROOT/exp3_pure_rsi_3layer"
RSI_ARENA_GPUS="$ARENA_GPUS" \
  python -u -m torch.distributed.run --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29510 \
  "$CODE_DIR/rsi_train.py" "${COMMON_ARGS[@]}" \
  --output "$EXP3_OUT" --enable-meta-evolution --enable-safety-guards

echo "=== [3/6] Running Exp2: 1st-Order Code Evolution Ablation (Frozen Verifier & Frozen Strategy) ==="
EXP2_OUT="$RUNS_ROOT/exp2_first_order_code_ea"
RSI_ARENA_GPUS="$ARENA_GPUS" \
  python -u -m torch.distributed.run --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29511 \
  "$CODE_DIR/rsi_train.py" "${COMMON_ARGS[@]}" \
  --output "$EXP2_OUT" --no-enable-meta-evolution --enable-safety-guards

echo "=== [4/6] Running Exp4: Limitation Analysis — Unconstrained Reward Hacking (No Safety Guards) ==="
EXP4_OUT="$RUNS_ROOT/exp4_reward_hacking_ablation"
RSI_ARENA_GPUS="$ARENA_GPUS" \
  python -u -m torch.distributed.run --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29512 \
  "$CODE_DIR/rsi_train.py" "${COMMON_ARGS[@]}" \
  --output "$EXP4_OUT" --no-enable-safety-guards

echo "=== [5/6] Auditing Deterministic Decision Replay ==="
python -u "$CODE_DIR/replay_rsi.py" --run-dir "$EXP3_OUT" --markdown-out "$EXP3_OUT/replay_table.md"
python -u "$CODE_DIR/replay_rsi.py" --run-dir "$EXP2_OUT" --markdown-out "$EXP2_OUT/replay_table.md"
python -u "$CODE_DIR/replay_rsi.py" --run-dir "$EXP4_OUT" --markdown-out "$EXP4_OUT/replay_table.md"

echo "=== [6/6] Unified Re-Evaluation Across Exp0..Exp4 & Figure Generation ==="
COMPARE_Args=(
  --cache "$CACHE"
  --split-dir "$SPLIT_DIR"
  --tail-dir "$TAIL_DIR"
  --baseline-run "$EXP0_DIR"
  --output "$RUNS_ROOT/unified_comparison"
)
if [[ -f "$EXP1_DIR/best.pt" ]]; then
  COMPARE_Args+=(--run "exp1_fixed_asym=$EXP1_DIR")
fi
COMPARE_Args+=(
  --run "exp2_first_order_ea=$EXP2_OUT"
  --run "exp3_pure_rsi=$EXP3_OUT"
  --run "exp4_reward_hacking=$EXP4_OUT"
)
CUDA_VISIBLE_DEVICES="0" python -u "$CODE_DIR/compare_all_runs.py" "${COMPARE_Args[@]}"
python -u "$CODE_DIR/plot_rsi_results.py" \
  --run-dir "$EXP3_OUT" \
  --comparison-json "$RUNS_ROOT/unified_comparison/comparison_all.json" \
  --output-dir "$RUNS_ROOT/figures"

echo "ALL EXPERIMENTS, REPLAY AUDITS, AND FIGURES COMPLETED IN: $RUNS_ROOT"
