#!/usr/bin/env bash
set -euo pipefail
case "${STAGE:-}" in
  P0|E|S|PACK|STATUS) ;;
  *) echo 'STAGE must be P0, E, S, PACK or STATUS'; exit 2 ;;
esac
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
ROOT=${P4_ROOT:-/root/autodl-tmp}
REPO=${P4_REPO:-$ROOT/IRRA-p4}
PY=${PYTHON:-python}
if [[ "${SKIP_CONDA:-0}" != 1 ]]; then
  source "${CONDA_BASE:-/root/miniconda3}/etc/profile.d/conda.sh"
  conda activate rgbt5090
fi
exec "$PY" -B "$REPO/IRRA-main/tools/p4/r25/driver.py" --stage "$STAGE" --root "$ROOT"
