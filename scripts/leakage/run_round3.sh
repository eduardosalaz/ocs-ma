#!/usr/bin/env bash
# Third review round (paper/round3_*_2026-11-12.md): rounding by local search,
# a rigorous relaxation bound, more numbers of matings, MoBPS replicates, and
# integer OCS at small N warm-started from the local-search plans with QCP
# relaxations at the nodes.
#
#   bash scripts/leakage/run_round3.sh A     # QTLMAS2010 folders
#   bash scripts/leakage/run_round3.sh B     # PIC line, MoBPS folders and replicates
#
# The two streams can run side by side (8 threads each). Every step is
# resume-safe; after an interruption run the same command again.
set -u
PY=${PY:-.venv/Scripts/python.exe}
TH=${THREADS:-8}
L=results/logs/round3_${1:-x}.log

pipeline() {   # dataset N kappa tag
  T=""; [ "$4" != "-" ] && T="--tag $4"
  $PY scripts/leakage/run_f1_capped_sweep.py data/$1.npz --N $2 --kappa $3 $T >> $L 2>&1
  $PY scripts/leakage/run_f1_thetasafe_sweep.py data/$1.npz --N $2 --kappa $3 $T >> $L 2>&1
}
bound_ls() {   # dataset N kappa tag
  T=""; [ "$4" != "-" ] && T="--tag $4"
  $PY scripts/leakage/relaxation_ceilings.py data/$1.npz --N $2 --kappa $3 $T >> $L 2>&1
  $PY scripts/leakage/local_search_counts.py data/$1.npz --N $2 --kappa $3 $T >> $L 2>&1
}
integer() {    # dataset N kappa tag
  $PY scripts/leakage/run_f3_marginal.py data/$1.npz --N $2 --kappa $3 --tag $4 --mode nominal \
      --start localsearch --center-mu --miqcp-method 0 --time-limit 300 --threads $TH --mipgap 1e-6 >> $L 2>&1
}

case "${1:-}" in
  A)
    NEW="qtlmas2010 100 3 n100"
    ALL="qtlmas2010 150 3 - | qtlmas2010 150 1 cap1 | qtlmas2010 30 3 n30 | qtlmas2010 60 3 n60 | qtlmas2010 100 3 n100 | qtlmas2010 300 3 n300 | qtlmas2010 600 3 n600"
    SMALL="qtlmas2010 30 3 n30 | qtlmas2010 60 3 n60 | qtlmas2010 100 3 n100"
    ;;
  B)
    NEW="pic_t5 100 3 n100 | mobps_field_500 150 3 n150 | mobps_nucleus_500 150 3 n150"
    for s in s7 s101 s202; do
      for n in 50 100 500; do
        NEW="$NEW | mobps_field_500_$s $n 3 n$n | mobps_nucleus_500_$s $n 3 n$n"
      done
    done
    ALL="pic_t5 150 3 - | pic_t5 30 3 n30 | pic_t5 60 3 n60 | pic_t5 100 3 n100 | pic_t5 300 3 n300 | pic_t5 600 3 n600"
    for c in mobps_field_500 mobps_nucleus_500; do
      ALL="$ALL | $c 500 3 - | $c 500 1 cap1 | $c 50 3 n50 | $c 100 3 n100 | $c 150 3 n150 | $c 250 3 n250 | $c 1000 3 n1000"
      for s in s7 s101 s202; do
        for n in 50 100 500; do ALL="$ALL | ${c}_$s $n 3 n$n"; done
      done
    done
    SMALL="pic_t5 30 3 n30 | pic_t5 60 3 n60 | pic_t5 100 3 n100 | mobps_field_500 50 3 n50 | mobps_field_500 100 3 n100 | mobps_nucleus_500 50 3 n50 | mobps_nucleus_500 100 3 n100"
    ;;
  *)
    echo "usage: bash scripts/leakage/run_round3.sh A|B" >&2
    exit 2
    ;;
esac

IFS='|'
for spec in $NEW; do (IFS=' '; set -- $spec; pipeline "$@"); done
for spec in $ALL; do (IFS=' '; set -- $spec; bound_ls "$@"); done
for spec in $SMALL; do (IFS=' '; set -- $spec; integer "$@"); done
unset IFS
echo "queue round3 $1 finished" >> $L
