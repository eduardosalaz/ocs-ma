#!/usr/bin/env bash
# Experiment 4 (round 5): more small candidate sets, same design as run_round4.sh C.
#   data/pic_sub_s<seed>.npz        25 sires and 75 dams drawn from the PIC line
#   data/mobps_smallrel_s<seed>.npz closely related simulated program (20 founders)
# Three matings per dam with N = 25, 50, 100; one per dam with N = 25, 50, 75.
# Integer OCS 2 min per budget. Resume-safe; do not edit while running.
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/Scripts/python.exe}
TH=${THREADS:-4}
L=results/logs/round5_small2.log
chain() {
  $PY scripts/leakage/run_f1_capped_sweep.py data/$1.npz --N $2 --kappa $3 --tag $4 >> $L 2>&1
  $PY scripts/leakage/run_f1_thetasafe_sweep.py data/$1.npz --N $2 --kappa $3 --tag $4 >> $L 2>&1
  $PY scripts/leakage/relaxation_ceilings.py data/$1.npz --N $2 --kappa $3 --tag $4 >> $L 2>&1
  $PY scripts/leakage/local_search_counts.py data/$1.npz --N $2 --kappa $3 --tag $4 >> $L 2>&1
  $PY scripts/leakage/run_f3_marginal.py data/$1.npz --N $2 --kappa $3 --tag $4 --mode nominal \
      --start localsearch --center-mu --miqcp-method 0 --time-limit 120 --threads $TH --mipgap 1e-6 >> $L 2>&1
}
for f in data/pic_sub_s*.npz data/mobps_smallrel_s*.npz; do
  d=$(basename $f .npz)
  for n in 25 50 100; do chain $d $n 3 n$n; done
  for n in 25 50 75; do chain $d $n 1 k1n$n; done
done
echo "queue small2 finished $(date)" >> $L
