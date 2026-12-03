#!/usr/bin/env bash
# Constraint-leakage audit of the first paper on real genotypes: the PIC nucleus
# pig line (scripts/prep/build_pic.py, data/pic_t5.npz; 215 sires, 476 dams, real
# evaluated breeding values).
#
# Fixed 2026-11-09, before any solve on this cohort for this audit:
#   Design   N = 150, Cap_d = 3, the six theta values and six c_bar_o values
#            the other cohorts use, 1800 s per solve, default MIP gap.
#   Read     (a) leakage: cells of 6 where uncapped F1 exceeds Cap_d, and its
#                realised-theta drift;
#            (b) tie: F3-sparse at the matched realised theta against F1-capped,
#                as a difference in gain with the certified interval from the
#                Gurobi logs. Called a tie when the incumbents differ by at most
#                0.1% of the F1-capped gain;
#            (c) pair-set cost: LP feasibility of F1-capped's marginals over the
#                per-dam frontier pairs;
#            (d) F2: where the feasibility cliff falls and how many sires it uses.
#   Every outcome is reported, including one that qualifies the paper's claims.
#   If (c) reports infeasible cells, a dense F3 certificate is run for them as
#   on QTLMAS2010 (M6); that step is not in this script.
#
# Nothing here writes to a results file of the paper's three cohorts: outputs go
# to results/pic_t5/. Each step resumes or is short. From the repository root:
#   bash scripts/leakage/run_pic_audit.sh
set -u
PY=${PY:-.venv/Scripts/python.exe}   # override, e.g. PY=python on Linux/macOS
D=data/pic_t5.npz
L=results/logs/pic_audit.log
mkdir -p results/pic_t5
$PY scripts/crosspop/run_f1_pareto_sweep_dataset.py $D --N 150 --kappa 3 >> $L 2>&1
$PY scripts/leakage/audit_f1_leakage.py --pic >> $L 2>&1
$PY scripts/leakage/run_f1_capped_sweep.py $D --N 150 --kappa 3 >> $L 2>&1
$PY scripts/leakage/run_f3_matched_rerun.py --datasets pic_t5 --out results/pic_t5/f3_matched_rerun.csv >> $L 2>&1
$PY scripts/leakage/analyze_pairset_restriction.py --datasets pic_t5 --out results/pic_t5/pairset_restriction_audit.csv >> $L 2>&1
$PY scripts/crosspop/run_pareto_sweep_dataset.py $D --N 150 --kappa 3 --skip-f3 >> $L 2>&1
# (c) reported four infeasible cells, so the dense certificate of the header was run
# for them, with the settings of M6, and the table was summarised:
$PY scripts/leakage/run_f3_dense_matched.py --pic --warmstart --time-limit 3600 --thetas 0.005 0.0075 0.01 0.02 >> results/logs/pic_audit_dense.log 2>&1
$PY scripts/leakage/summarize_pic_audit.py >> $L 2>&1
