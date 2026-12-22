#!/usr/bin/env bash
set -euo pipefail
if (( $# )); then exit 2; fi
if [[ "${STAGE:-}" == E_smoke && -n "${R23_LAUNCH_FD:-}" && "${R32_SMOKE:-}" == 1 ]]; then
  export STAGE=E
fi
case "${STAGE:-}" in PRE|S0|E|TM|J|STATUS) ;; *) exit 2 ;; esac
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$HERE/../../.."
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
if [[ "${SKIP_CONDA:-0}" != 1 ]]; then
  source "${CONDA_BASE:-/root/miniconda3}/etc/profile.d/conda.sh"
  conda activate rgbt5090
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -B "$HERE/driver.py"
