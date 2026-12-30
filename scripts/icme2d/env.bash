# Source this file in Bash. It defines a command and starts nothing.
export TWO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
icme2d() (
    set -euo pipefail
    cd "${TWO_ROOT:?}"
    export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-11.8
    export PATH="$TWO_ROOT/env/bin:$CUDA_HOME/bin:$PATH"
    export PYTHONPATH="$TWO_ROOT/kit:$TWO_ROOT/official:$TWO_ROOT/surf"
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TMPDIR="$TWO_ROOT/tmp"
    export PYTHONHASHSEED=0
    unset PYTHONOPTIMIZE
    sha256sum -c --quiet kit/SHA256SUMS
    "$TWO_ROOT/env/bin/python" -u kit/run.py "$@"
)
