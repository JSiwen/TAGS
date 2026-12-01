#!/usr/bin/env bash
set -euo pipefail
export ROOT=/autodl-fs/data/tags_architecture_ablation_20261112
export FOLLOW="$ROOT/audit/followup_20261116"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
directory=/autodl-fs/data/eth3d_delivery_area/tools/normal_source_20261201
output="$ROOT/audit/delivery_area_normal_source_20261201"
mkdir -p "$output"
stage=${1:?Usage: tagsdan generate|freeze|train|evaluate|geometry|diagnostics-existing|diagnostics|summarize}
if [[ "$stage" == train ]]; then
  exec 9>"$output/train.lock"
  flock -n 9 || { echo 'A normal-source training process is running'; exit 1; }
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv
  df -h "$output"
fi
/root/miniconda3/envs/TAGS/bin/python -u "$directory/normal_source.py" "$@" 2>&1 | tee "$output/${stage}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
