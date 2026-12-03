#!/usr/bin/env bash
# One-hour integer OCS solve on the cell with the largest bound left after the
# local search (QTLMAS2010, N = 30, theta = 0.005), to see whether the solver
# bound moves towards the local-search plan. Same settings as the round-3 sweep
# except the time limit. Waits for round-3 stream B so the two do not share cores.
# Resume-safe: a finished cell is skipped. Output:
#   results/qtlmas2010_n30/f3_marginal_lsstart_long.csv
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/Scripts/python.exe}
LOG=results/logs/long_diagnostic.log
until grep -q "queue round3 B finished" results/logs/round3_B.log 2>/dev/null; do sleep 60; done
{
  echo "start $(date)"
  "$PY" scripts/leakage/run_f3_marginal.py data/qtlmas2010.npz --N 30 --tag n30 --mode nominal \
      --start localsearch --center-mu --miqcp-method 0 --time-limit 3600 --threads 8 --mipgap 1e-6 \
      --thetas 0.005 --stem-suffix _long
  echo "queue long diagnostic finished $(date)"
} >> "$LOG" 2>&1
