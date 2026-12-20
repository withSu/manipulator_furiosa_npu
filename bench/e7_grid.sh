#!/usr/bin/env bash
# E7 closed-loop grid (CPU only): one bench/e7_loop.py process per (record, configuration, speed), P in parallel.
#   clean recordings: R1/R2 x act/full at every speed
#   speed-matched blur: R1_act on blur20 at 0.15-0.25 m/s and blur35 at 0.30-0.50 m/s (1/60 s exposure), short
#   (1/500 s) at every speed
#   oracle ceilings (with ORACLE=1): R1/R2 at fixed latencies (0.16 / 0.40 / 0.64 s: 4B act, 32B act, 32B full on
#   RNGD; 1.0 s), on the same recorded items and seeds
# Usage: bench/e7_grid.sh <tag> <record dir/prefix, e.g. results/e7/e7_record_32b4>   [P=40 EPISODES=20 ORACLE=0 PY=python]
#   two-stage recordings (bench/e7_twostage.py): CONFIGS="R1_two R2_two" BLUR=0 bench/e7_grid.sh 4b4-two results/e7/e7_two_4b4
set -u
cd "$(dirname "$0")/.."
TAG=$1 PREFIX=$2
P=${P:-40} EPISODES=${EPISODES:-20} ORACLE=${ORACLE:-0} PY=${PY:-python}
CONFIGS=${CONFIGS:-R1_act R1_full R2_act R2_full} BLUR=${BLUR:-1}
SPEEDS="0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.50"
rec() { ls -t ${PREFIX}_$1_*.jsonl | head -1; }
JOBS=$(mktemp)
for c in $CONFIGS; do for v in $SPEEDS; do echo "$TAG-clean $(rec clean) $c $v"; done; done >> "$JOBS"
if [ "$BLUR" = 1 ]; then
  for v in 0.15 0.20 0.25; do echo "$TAG-blur20 $(rec blur20) R1_act $v"; done >> "$JOBS"
  for v in 0.30 0.35 0.40 0.50; do echo "$TAG-blur35 $(rec blur35) R1_act $v"; done >> "$JOBS"
  for v in $SPEEDS; do echo "$TAG-short $(rec short) R1_act $v"; done >> "$JOBS"
fi
mkdir -p logs
LOG=logs/e7_grid_${TAG}_$(date +%Y%m%d-%H%M%S).log
echo "$(wc -l < "$JOBS") jobs x $EPISODES episodes, P=$P, log $LOG"
run() {   # tag record config speed
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -m bench.e7_loop --tag "$1-v$4" --policy replay --record "$2" \
      --config "$3" --speeds "$4" --episodes "$EPISODES" 2>&1 | sed "s|^|$1 $3 |"
}
oracle() {   # tag record rule latency speed
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -m bench.e7_loop --tag "$1-v$5" --policy oracle --record "$2" \
      --rule "$3" --latency "$4" --speeds "$5" --episodes "$EPISODES" 2>&1 | sed "s|^|$1 $3-oracle$4 |"
}
export -f run oracle; export EPISODES PY
if [ "$ORACLE" = 1 ]; then
  : > "$JOBS"
  for r in R1 R2; do for lat in 0.16 0.40 0.64 1.0; do for v in $SPEEDS; do
    echo "oracle $(rec clean) $r $lat $v"; done; done; done >> "$JOBS"
  xargs -P "$P" -L 1 bash -c 'oracle "$@"' _ < "$JOBS" > "$LOG"
else
  xargs -P "$P" -L 1 bash -c 'run "$@"' _ < "$JOBS" > "$LOG"
fi
rm "$JOBS"
grep -E "success=" "$LOG" | sort
