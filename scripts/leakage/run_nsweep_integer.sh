#!/usr/bin/env bash
# Integer OCS in mating counts at the small numbers of matings of the N sweep
# (run_referee_followups.sh nsweep must have produced results/<dataset>_n<N>/ first).
# At small N the relaxation bound is wide, so the integer optimum is computed to
# see how much of the bound is attainable.
#
#   bash scripts/leakage/run_nsweep_integer.sh
#
# Resume-safe: finished budgets are skipped; rerun the same command after an interruption.
set -u
PY=${PY:-.venv/Scripts/python.exe}
TH=${THREADS:-8}
L=results/logs/referee_nsweep_integer.log
for spec in "pic_t5 30" "pic_t5 60" "mobps_field_500 50" "mobps_nucleus_500 50" \
            "mobps_field_500 100" "mobps_nucleus_500 100" "qtlmas2010 30" "qtlmas2010 60"; do
  set -- $spec
  if [ -f results/$1_n$2/f1_thetasafe_sweep.csv ]; then
    $PY scripts/leakage/run_f3_marginal.py data/$1.npz --N $2 --tag n$2 --mode nominal --center-mu \
        --time-limit 300 --threads $TH --mipgap 1e-6 >> $L 2>&1
  else
    echo "skipped $1 N=$2: pipeline results not found" >> $L
  fi
done
echo "queue nsweep_integer finished" >> $L
