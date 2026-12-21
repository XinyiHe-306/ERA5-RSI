#!/usr/bin/env bash
set -euo pipefail
code_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cache="${1:-/mnt/era5-project/ERA5_axial_cache_v1}"
output="${2:-/mnt/era5-project/ERA5_axial_runs/ERA5_D2_AsymWind_20261214_s42}"
split_dir="${SPLIT_DIR:-/mnt/era5-project/ERA5_axial_runs/ERA5_D2_ContinuousHoldout_20261209_s42_split}"
tail_dir="${TAIL_DIR:-${split_dir}_wind_tail_v1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
python -u "$code_dir/split_data.py" --cache "$cache" --output "$split_dir"
printf '%s  %s\n' \
  218922389a554631c99464c956226dea1e1a4de060259fb08842a06e7857674f \
  "$split_dir/split_manifest.json" | sha256sum -c -
python -u "$code_dir/tail_sampling.py" --cache "$cache" --split-dir "$split_dir" --output "$tail_dir"
python - "${GPUS_PER_NODE:-2}" <<'PY'
import sys, torch
n = int(sys.argv[1])
if n < 1 or torch.cuda.device_count() < n:
    raise SystemExit(f'Need {n} GPUs; found {torch.cuda.device_count()}')
PY
resume_args=()
if [[ -n "${RESUME_PATH:-}" ]]; then resume_args=(--resume "$RESUME_PATH"); fi
exec python -u -m torch.distributed.run --nproc-per-node="${GPUS_PER_NODE:-2}" \
  --master-addr=127.0.0.1 --master-port="${DDP_PORT:-29500}" \
  "$code_dir/train.py" --cache "$cache" --output "$output" --split-dir "$split_dir" --tail-dir "$tail_dir" \
  --wind-weight "${WIND_WEIGHT:-0.01}" --gate-width "${GATE_WIDTH:-0.5}" --device cuda --epochs "${EPOCHS:-200}" \
  --batch-size "${BATCH_PER_GPU:-4}" --geo-bias --multiscale-skip --axial-depth 2 \
  --local-3d uniform --num-units 2 --seed 42 --min-epochs 60 --min-delta 0.00005 \
  --lr-patience 5 --lr-factor 0.5 --min-lr 0.00001 --stop-patience 15 "${resume_args[@]}"
