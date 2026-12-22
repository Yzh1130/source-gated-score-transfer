#!/usr/bin/env bash
set -euo pipefail
if (( $# )); then exit 2; fi
case "${STAGE:-}" in PRE|XT|STATUS) ;; *) exit 2 ;; esac
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(cd "$HERE/../../../.." && pwd -P)
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${SKIP_CONDA:-0}" != 1 ]]; then
  source "${CONDA_BASE:-/root/miniconda3}/etc/profile.d/conda.sh"
  conda activate rgbt5090
fi
cd "$REPO/IRRA-main"
exec "${PYTHON:-python}" -B "$HERE/driver.py" --stage "$STAGE" --root "${P4_ROOT:-/root/autodl-tmp}" --min_free_gb "${R30_MIN_FREE_GB:-10}"
