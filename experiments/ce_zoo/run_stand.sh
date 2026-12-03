#!/usr/bin/env bash
# Train every ce_zoo model for the 2-RX stand layout (24 PRB, PUSCH mapping type B,
# 13 symbols, DMRS at 0/5/10) with timing-offset augmentation, on rank-2 plus 1-layer
# data, then evaluate the zero-parameter baselines on the same data. Generates the data
# with experiments/channelformer/gen_data.py if it is missing. Run from the repository root:
#   bash experiments/ce_zoo/run_stand.sh [data prefix, default data/stand] [runs dir, default runs/zoo_stand]
# Environment: PYTHON (default python), EPOCHS (40), MAX_HOURS (1.5 per model), TAU (400 ns).
set -u
PRE=${1:-data/stand}
RUNS=${2:-runs/zoo_stand}
PY=${PYTHON:-python}
TAU=${TAU:-400}
export PYTHONPATH=.:experiments/channelformer:experiments/ce_zoo
mkdir -p "$RUNS"
L="--rx-ant 2 --prb 24 --fft-size 512 --carrier-freq 3.6e9 --mapping-type B --num-symbols 13 --dmrs-addpos 2"

for r in 2 1; do
  D=${PRE}_r$r
  if [ ! -f "$D/val_snr.npy" ]; then
    echo "=== data $D $(date -u +%FT%TZ)"
    $PY experiments/channelformer/gen_data.py --out "$D" $L --ue-ant $r --rank $r \
        --slots 24000 --val-slots 2400 --chunk-slots 32 --batch 4 || exit 1
  fi
done

$PY experiments/ce_zoo/models.py || exit 1
for m in denoiserx swift chea helena chea_xl; do
  if [ -f "$RUNS/$m/summary.json" ]; then echo "skip $m"; continue; fi
  echo "=== $m $(date -u +%FT%TZ)"
  $PY experiments/ce_zoo/train.py --model $m --data ${PRE}_r2 ${PRE}_r1 --out "$RUNS/$m" --dmrs 0,5,10 \
      --tau-max-ns "$TAU" --min-prb 2 --epochs "${EPOCHS:-40}" --max-hours "${MAX_HOURS:-1.5}" > "$RUNS/$m.log" 2>&1
  echo "exit $? $(tail -1 "$RUNS/$m.log")"
done
for m in hard_window soft_window lmmse_exp; do      # no weights: evaluation only
  $PY experiments/ce_zoo/train.py --model $m --data ${PRE}_r2 ${PRE}_r1 --out "$RUNS/$m" --dmrs 0,5,10 \
      --tau-max-ns "$TAU" > "$RUNS/$m.log" 2>&1
  echo "$m exit $? $(tail -1 "$RUNS/$m.log")"
done
$PY experiments/ce_zoo/summarize.py "$RUNS" --channelformer none | tee "$RUNS/SUMMARY.md"
