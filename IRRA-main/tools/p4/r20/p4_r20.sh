#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=${P4_ROOT:-/root/autodl-tmp}
REPO=${P4_REPO:-$ROOT/IRRA-p4}
PY=${PYTHON:-python}
STAGE=${STAGE:-PRE}
PAR=${R20_PAR:-1}
MIN_FREE_GB=${R20_MIN_FREE_GB:-10}
if [[ ! "$PAR" =~ ^[0-9]+$ || ! "$PAR" =~ [1-9] ]]; then
  echo 'R20_PAR must be a positive integer'
  exit 2
fi
case "$STAGE" in PRE|S0|P0|P1|A0|A1) ;; *) echo 'STAGE must be PRE, S0, P0, P1, A0 or A1'; exit 2;; esac
if [ "${SKIP_CONDA:-0}" != 1 ]; then
  source "${CONDA_BASE:-/root/miniconda3}/etc/profile.d/conda.sh"
  conda activate rgbt5090
fi
ARGS=(--stage "$STAGE" --root "$ROOT" --repo "$REPO" --par "$PAR" --min_free_gb "$MIN_FREE_GB")
[ -z "${R20_SPEC_JSON:-}" ] || ARGS+=(--spec "$R20_SPEC_JSON")
[ "${R20_SYNTHETIC:-0}" != 1 ] || ARGS+=(--synthetic)
[ "${R20_SMOKE:-0}" != 1 ] || ARGS+=(--smoke)
exec "$PY" -B "$REPO/IRRA-main/tools/p4/r20/driver.py" "${ARGS[@]}"
