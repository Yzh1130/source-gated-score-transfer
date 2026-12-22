#!/usr/bin/env bash
set -euo pipefail
if (( $# )); then echo "Use stage environment variables only" >&2; exit 2; fi
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=${P4_ROOT:-/root/autodl-tmp}
REPO=${P4_REPO:-$ROOT/IRRA-p4}
PY=${PYTHON:-python}
STAGE=${STAGE:-PRE}
STAGE=${STAGE%_smoke}
if [[ "${SKIP_CONDA:-0}" != 1 ]]; then
  source "${CONDA_BASE:-/root/miniconda3}/etc/profile.d/conda.sh"
  conda activate rgbt5090
fi
ARGS=(--stage "$STAGE" --root "$ROOT" --repo "$REPO" --par "${R28_PAR:-1}" --min_free_gb "${R28_MIN_FREE_GB:-10}")
[[ "${R28_SMOKE:-0}" != 1 ]] || ARGS+=(--smoke)
exec "$PY" -B "$REPO/IRRA-main/tools/p4/r28/driver.py" "${ARGS[@]}"
