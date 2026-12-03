#!/usr/bin/env bash
# Evaluate the zero-parameter baselines (hard/soft delay window, per-slice LMMSE) in the
# ce_zoo interface on the 4x2 validation split. Nothing is trained: model.pt holds the
# configuration and the error-variance table the plugin needs. Run from the repository root:
#   bash experiments/ce_zoo/run_windows.sh [data dir, default data/cf_4x2] [runs dir, default runs/zoo]
# Environment: PYTHON (default python), DMRS (2,11).
set -u
DATA=${1:-data/cf_4x2}
RUNS=${2:-runs/zoo}
PY=${PYTHON:-python}
export PYTHONPATH=.:experiments/ce_zoo
mkdir -p "$RUNS"
for m in hard_window soft_window lmmse_exp; do
  $PY experiments/ce_zoo/train.py --model $m --data "$DATA" --out "$RUNS/$m" --dmrs "${DMRS:-2,11}" \
      > "$RUNS/$m.log" 2>&1
  echo "$m exit $? $(tail -1 "$RUNS/$m.log")"
done
