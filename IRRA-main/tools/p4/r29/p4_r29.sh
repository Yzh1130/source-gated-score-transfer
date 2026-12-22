#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=${P4_ROOT:-/root/autodl-tmp}
REPO=${P4_REPO:-$ROOT/IRRA-p4}
export RGBT_ROOT_DIR=${RGBT_ROOT_DIR:-$REPO/IRRA-main/datasets/TextReID}
if [[ "${SKIP_CONDA:-0}" != 1 ]]; then
  source "${CONDA_BASE:-/root/miniconda3}/etc/profile.d/conda.sh"
  conda activate rgbt5090
fi
ARGS=(--stage "${STAGE%_smoke}" --root "$ROOT" --par "${R29_PAR:-1}" --min_free_gb "${R29_MIN_FREE_GB:-10}" --encoder "${R29_ENCODER:-all}")
[[ "${R29_SMOKE:-0}" != 1 ]] || ARGS+=(--smoke)
exec "${PYTHON:-python}" -B "$REPO/IRRA-main/tools/p4/r29/driver.py" "${ARGS[@]}" "$@"
