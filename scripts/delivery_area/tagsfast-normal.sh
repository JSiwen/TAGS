#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
root=/autodl-fs/data/tags_architecture_ablation_20261112
work="$root/audit/geometry_efficiency_20261205"
mkdir -p "$work"
exec 9>"$work/gpu.lock"
flock -n 9 || { echo "Another tagsfast GPU stage is active"; exit 1; }
active=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
[[ -z "$active" ]] || { echo "GPU 0 already has compute jobs: $active"; exit 1; }
exec /root/miniconda3/envs/TAGS/bin/python -u "$(dirname -- "$0")/normal_evaluation.py" "$@"
