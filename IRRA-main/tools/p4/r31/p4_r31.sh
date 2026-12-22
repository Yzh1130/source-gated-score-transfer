#!/usr/bin/env bash
set -euo pipefail
if (( $# )); then exit 2; fi
# The inherited background launcher forwards the PID label to the child.
case "${STAGE:-}" in
  T1_smoke|T2_smoke)
    [[ -n "${R23_LAUNCH_FD:-}" && "${R31_SMOKE:-}" == 1 ]] || exit 2
    export STAGE="${STAGE%_smoke}"
    ;;
esac
case "${STAGE:-}" in PRE|FZ|T0|T1|T1b|T2|J|PLAN|STATUS) ;; *) exit 2 ;; esac
script=${BASH_SOURCE[0]}
case "$script" in */*) cd -P -- "${script%/*}" ;; esac
HERE=$PWD
cd -P -- ../../..
CODE=$PWD
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
if [[ "$STAGE" == PLAN && "${SKIP_CONDA:-0}" != 1 ]]; then
  if [[ "${CONDA_DEFAULT_ENV:-}" != rgbt5090 ]]; then
    PYTHON=${PYTHON:-${CONDA_BASE:-/root/miniconda3}/envs/rgbt5090/bin/python}
    [[ -x "$PYTHON" ]] || { echo "Activate rgbt5090 or set PYTHON for PLAN"; exit 2; }
  fi
elif [[ "${SKIP_CONDA:-0}" != 1 ]]; then
  source "${CONDA_BASE:-/root/miniconda3}/etc/profile.d/conda.sh"
  conda activate rgbt5090
fi
cd "$CODE"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -B "$HERE/driver.py" --stage "$STAGE" --root "${P4_ROOT:-/root/autodl-tmp}" --min_free_gb "${R31_MIN_FREE_GB:-10}"
