#!/usr/bin/env bash
# Follow-up runs for the 2026-11-11 referee-style reviews (paper/referee_report*_2026-11-11.md):
#   - theta-safe capped pipeline (run_f1_thetasafe_sweep.py);
#   - relaxation ceilings at the matched and the stated theta (relaxation_ceilings.py);
#   - dense F3 solved in marginal space at the stated theta, warm-started from the
#     theta-safe plan (run_f3_marginal.py): incumbent and dual bound of the joint
#     optimum at the stated budget.
#
#   bash scripts/leakage/run_referee_followups.sh mobps      # about 1 h worst case
#   bash scripts/leakage/run_referee_followups.sh qtlmas     # about 3 h worst case
#
# The two queues can run side by side (8 threads each). Every step is resume-safe:
# finished cells are skipped, so after an interruption run the same command again.
set -u
PY=${PY:-.venv/Scripts/python.exe}   # override, e.g. PY=python on Linux/macOS
TH=${THREADS:-8}
L=results/logs
case "${1:-}" in
  qtlmas)
    $PY scripts/leakage/run_f1_thetasafe_sweep.py data/qtlmas2010.npz --N 150 >> $L/referee_qtlmas.log 2>&1
    $PY scripts/leakage/relaxation_ceilings.py data/qtlmas2010.npz --N 150 >> $L/referee_qtlmas.log 2>&1
    $PY scripts/leakage/run_f3_marginal.py data/qtlmas2010.npz --N 150 --mode nominal \
        --time-limit 1800 --threads $TH --mipgap 1e-6 >> $L/referee_qtlmas.log 2>&1
    echo "queue qtlmas finished" >> $L/referee_qtlmas.log
    ;;
  mobps)
    for c in mobps_field_500 mobps_nucleus_500; do
      $PY scripts/leakage/run_f1_thetasafe_sweep.py data/$c.npz --N 500 >> $L/referee_mobps.log 2>&1
      $PY scripts/leakage/relaxation_ceilings.py data/$c.npz --N 500 >> $L/referee_mobps.log 2>&1
      $PY scripts/leakage/run_f3_marginal.py data/$c.npz --N 500 --mode nominal \
          --time-limit 300 --threads $TH --mipgap 1e-6 >> $L/referee_mobps.log 2>&1
    done
    echo "queue mobps finished" >> $L/referee_mobps.log
    ;;
  pic)
    # Real genotypes (PIC line): the same three steps at the stated theta.
    $PY scripts/leakage/run_f1_thetasafe_sweep.py data/pic_t5.npz --N 150 >> $L/referee_pic.log 2>&1
    $PY scripts/leakage/relaxation_ceilings.py data/pic_t5.npz --N 150 >> $L/referee_pic.log 2>&1
    $PY scripts/leakage/run_f3_marginal.py data/pic_t5.npz --N 150 --mode nominal \
        --time-limit 300 --threads $TH --mipgap 1e-6 >> $L/referee_pic.log 2>&1
    echo "queue pic finished" >> $L/referee_pic.log
    ;;
  cap1)
    # One mating per dam (on the MoBPS cohorts, 500 dams and N = 500: every dam mated
    # exactly once, so only sire contributions are optimised). Results go to
    # results/<dataset>_cap1/.
    for spec in "mobps_field_500 500 300" "mobps_nucleus_500 500 300" "qtlmas2010 150 1800"; do
      set -- $spec
      for step in run_f1_capped_sweep.py run_f1_thetasafe_sweep.py relaxation_ceilings.py; do
        $PY scripts/leakage/$step data/$1.npz --N $2 --kappa 1 --tag cap1 >> $L/referee_cap1.log 2>&1
      done
      $PY scripts/leakage/run_f3_marginal.py data/$1.npz --N $2 --kappa 1 --tag cap1 --mode nominal \
          --time-limit $3 --threads $TH --mipgap 1e-6 >> $L/referee_cap1.log 2>&1
    done
    echo "queue cap1 finished" >> $L/referee_cap1.log
    ;;
  bounds)
    # Second review round (paper/round2_*): relaxation bounds from the barrier's dual
    # objective for every set and setting, and integer OCS on the MoBPS sets with
    # breeding values centred (the 1e-6 relative gap then applies to the gain).
    for spec in "qtlmas2010 150 3 -" "mobps_field_500 500 3 -" "mobps_nucleus_500 500 3 -" "pic_t5 150 3 -" \
                "qtlmas2010 150 1 cap1" "mobps_field_500 500 1 cap1" "mobps_nucleus_500 500 1 cap1"; do
      set -- $spec
      T=""; [ "$4" != "-" ] && T="--tag $4"
      $PY scripts/leakage/relaxation_ceilings.py data/$1.npz --N $2 --kappa $3 $T >> $L/referee_bounds.log 2>&1
    done
    for c in mobps_field_500 mobps_nucleus_500; do
      $PY scripts/leakage/run_f3_marginal.py data/$c.npz --N 500 --kappa 1 --tag cap1 --mode nominal --center-mu \
          --time-limit 300 --threads $TH --mipgap 1e-6 >> $L/referee_bounds.log 2>&1
      $PY scripts/leakage/run_f3_marginal.py data/$c.npz --N 500 --mode nominal --center-mu \
          --time-limit 300 --threads $TH --mipgap 1e-6 >> $L/referee_bounds.log 2>&1
    done
    echo "queue bounds finished" >> $L/referee_bounds.log
    ;;
  nsweep)
    # Number of matings varied within each candidate set (three matings per dam):
    # bounded pipeline, budget-respecting pipeline and relaxation bound. Convex solves
    # and small ILPs only. Results in results/<dataset>_n<N>/.
    for spec in "pic_t5 30 60 300 600" "mobps_field_500 50 100 250 1000" \
                "mobps_nucleus_500 50 100 250 1000" "qtlmas2010 30 60 300 600"; do
      set -- $spec
      c=$1; shift
      for n in "$@"; do
        for step in run_f1_capped_sweep.py run_f1_thetasafe_sweep.py relaxation_ceilings.py; do
          $PY scripts/leakage/$step data/$c.npz --N $n --tag n$n >> $L/referee_nsweep.log 2>&1
        done
      done
    done
    echo "queue nsweep finished" >> $L/referee_nsweep.log
    ;;
  *)
    echo "usage: bash scripts/leakage/run_referee_followups.sh qtlmas|mobps|cap1|pic|bounds|nsweep" >&2
    exit 2
    ;;
esac
