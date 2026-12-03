#!/usr/bin/env bash
# Experiment 3 (round 5): budgets set as fixed shares of the coancestry floor, so that the
# number of matings and the floor share vary independently. For each set and N the budget
# grid is theta = floor / share, share in {0.10, 0.20, 0.30, 0.45, 0.60, 0.75}, floor = the
# multi-start estimate of the base folder (three matings per dam). Folders <base>fs.
# Resume-safe; do not edit while running.
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/Scripts/python.exe}
L=results/logs/round5_floorshare.log
for spec in "pic_t5 30 n30" "pic_t5 60 n60" "pic_t5 100 n100" "pic_t5 150 -" \
            "mobps_field_500 50 n50" "mobps_field_500 100 n100" "mobps_field_500 250 n250" \
            "mobps_nucleus_500 50 n50" "mobps_nucleus_500 100 n100" "mobps_nucleus_500 250 n250" \
            "qtlmas2010 30 n30" "qtlmas2010 60 n60" "qtlmas2010 100 n100" "qtlmas2010 150 -"; do
  set -- $spec
  base=$1; [ "$3" != "-" ] && base=$1_$3
  tag=n$2fs
  mkdir -p results/$1_$tag
  cp results/$base/coancestry_floor.csv results/$1_$tag/coancestry_floor.csv
  export OCS_THETAS=$($PY -c "
import pandas as pd
f = float(pd.read_csv('results/$base/coancestry_floor.csv').floor_multistart.iloc[0])
print(','.join(str(round(f / s, 6)) for s in (0.10, 0.20, 0.30, 0.45, 0.60, 0.75)))")
  echo "=== $1 N=$2 tag $tag thetas $OCS_THETAS" >> $L
  $PY scripts/leakage/run_f1_capped_sweep.py data/$1.npz --N $2 --kappa 3 --tag $tag >> $L 2>&1
  $PY scripts/leakage/run_f1_thetasafe_sweep.py data/$1.npz --N $2 --kappa 3 --tag $tag >> $L 2>&1
  $PY scripts/leakage/relaxation_ceilings.py data/$1.npz --N $2 --kappa 3 --tag $tag >> $L 2>&1
  $PY scripts/leakage/local_search_counts.py data/$1.npz --N $2 --kappa 3 --tag $tag >> $L 2>&1
done
echo "queue floorshare finished" >> $L
