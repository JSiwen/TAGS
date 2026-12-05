#!/usr/bin/env bash
set -euo pipefail
export ROOT=/autodl-fs/data/tags_architecture_ablation_20261112
export FOLLOW="$ROOT/audit/followup_20261116"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out="$ROOT/audit/geometry_efficiency_20261205"
data=/autodl-fs/data/eth3d_electro
python=/root/miniconda3/envs/TAGS/bin/python
prior_python=/root/miniconda3/envs/dsine/bin/python
mkdir -p "$out/logs"
stage=${1:?Usage: tagsfast preflight|download|prepare|depth|calibrate|normals|audit|projection|targets|freeze|timing|diagnostics|scan-maps|train|evaluate|geometry|summarize}
log="$out/logs/${stage}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"

case "$stage" in
  preflight)
    {
      nvidia-smi -i "$CUDA_VISIBLE_DEVICES"
      df -h "$ROOT"
      "$python" -c 'import cv2, plyfile, torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
      "$prior_python" -c 'import cv2, geffnet, torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda)'
      "$python" "$script_dir/efficiency_plan.py" identity
    } 2>&1 | tee "$log"
    exit ;;
  download)
    {
      command -v 7z
      mkdir -p "$data/downloads" "$data/raw"
      for name in electro_dslr_undistorted electro_dslr_scan_eval electro_dslr_occlusion; do
        archive="$data/downloads/$name.7z"
        if [[ ! -f "$archive" ]]; then
          curl --fail --location --retry 3 --output "$archive.part" "https://www.eth3d.net/data/$name.7z"
          7z t "$archive.part"
          mv -- "$archive.part" "$archive"
        fi
        7z t "$archive"
        7z x -aos "-o$data/raw" "$archive"
        sha256sum "$archive"
      done
      test -s "$data/raw/electro/dslr_calibration_undistorted/cameras.txt"
      test -s "$data/raw/electro/dslr_scan_eval/scan_alignment.mlp"
    } 2>&1 | tee "$log"
    exit ;;
  depth|normals) python=$prior_python ;;
esac

case "$stage" in
  depth|normals|projection|train|evaluate|geometry|diagnostics|scan-maps)
    exec 9>"$out/gpu.lock"
    flock -n 9 || { echo 'Another tagsfast GPU stage is running'; exit 1; }
    active=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$active" ]] || { echo "GPU already has compute jobs: $active"; exit 1; }
    ;;
esac
"$python" -u "$script_dir/efficiency_plan.py" "$@" 2>&1 | tee "$log"
