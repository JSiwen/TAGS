# Source from Bash. No training occurs when sourcing.
export KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DN=/autodl-fs/data/dn-splatter-install/dn-splatter
export CUDA_HOME=/usr/local/cuda-11.8
export TP=/root/miniconda3/envs/TAGS/bin/python
export GP=/root/miniconda3/envs/gs_env/bin/python
export DP="$DN/.pixi/envs/default/bin/python"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
icme10() (
 set -euo pipefail
 test -d "${M10:?}"
 cd "$KIT"
 sha256sum -c SHA256SUMS --quiet
 local py="$TP"
 case "$2" in
  ags) export PATH="$DN/.pixi/envs/default/bin:$CUDA_HOME/bin:$PATH"
       if [[ "$1" == prepare || "$1" == probe || "$1" == train ]]; then py="$DP"; fi ;;
  gs) export PATH="$(dirname "$GP"):$PATH"
      if [[ "$1" == prepare ]]; then py="$GP"; fi ;;
  *) exit 2 ;;
 esac
 if [[ "$1" == train ]]; then (cd "$M10/$2" && sha256sum -c freeze.sha256 --quiet); fi
 "$py" "$KIT/icme_m10.py" "$@"
)
icme10_freeze() (
 set -euo pipefail
 cd "${M10:?}/$1"
 test -s delivery/probe/pass.json
 test ! -e reviewed.txt
 for s in delivery playground courtyard; do
   test -s "$s/code.json" && test -s "$s/inputs.json" && test -s "$s/split.json" || exit 1
   for i in 0 1 2; do icme10 preview "$1" "$s" "$i"; done
 done > commands.txt
 sha256sum {delivery,playground,courtyard}/{code,inputs,split}.json delivery/probe/{activity,pass}.json commands.txt "$KIT/SHA256SUMS" >freeze.sha256
 if [[ "$1" == gs ]]; then sha256sum {delivery,playground,courtyard}/scale_code.json >>freeze.sha256; fi
 cat commands.txt
)
icme10_reviewed() (
 set -eu
 cd "${M10:?}/$1"
 sha256sum -c freeze.sha256
 set -C
 sha256sum freeze.sha256 | cut -d' ' -f1 > reviewed.txt
)
icme10_run() (
 set -euo pipefail
 local mon="${M10:?}/$1/$2/gpu_seed$3_$(date +%s).csv"
 df -h "$M10" /root/autodl-tmp
 nvidia-smi --query-gpu=timestamp,name,memory.used,utilization.gpu,power.draw --format=csv -l 1 > "$mon" &
 local gpu_pid=$!
 trap 'kill "$gpu_pid" 2>/dev/null || true' EXIT
 for act in train scan rgb accept; do icme10 "$act" "$1" "$2" "$3" || exit 1; done
)
