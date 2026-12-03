#!/usr/bin/env bash
# Experiments 1 and 2 (round 5): bound with integer structure, candidate removal and
# integer OCS on the reduced set, at 30 and 60 matings (three per dam). Resume-safe
# (cells already in reduced_integer.csv are skipped). Do not edit while running.
#
# This is the sequence that produced the stored results:
#   PIC line, N = 30 and 60: all six budgets, full rounds, integer OCS for 20 min.
#   QTLMAS2010: on the full set (3226 candidates) one round of the strengthened bound takes
#   about 45 min and integer OCS did not finish its first node in 20 min (N = 30,
#   theta = 0.005), so at theta 0.0075 and 0.01 (and 0.005 with N = 60) only the plain
#   bound and the removal are computed (--max-rounds 1 --no-integer); at theta 0.015 to
#   0.03 the removal leaves 45 to 750 candidates and the full procedure is run.
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
TL=${TL:-1200}
R=scripts/leakage/reduce_and_solve.py
for spec in "pic_t5 n30 30" "pic_t5 n60 60"; do
  set -- $spec
  $PY -u $R $1 --N $3 --tag $2 --time-limit $TL --threads 8
done
$PY -u $R qtlmas2010 --N 30 --tag n30 --thetas 0.005 --time-limit $TL --threads 8
$PY -u $R qtlmas2010 --N 30 --tag n30 --thetas 0.0075 0.01 --max-rounds 1 --no-integer --threads 4
$PY -u $R qtlmas2010 --N 60 --tag n60 --thetas 0.005 0.0075 0.01 --max-rounds 1 --no-integer --threads 4
for N in 30 60; do
  $PY -u $R qtlmas2010 --N $N --tag n$N --thetas 0.015 0.02 0.03 --time-limit $TL --threads 6
done
echo "queue reduced finished"
