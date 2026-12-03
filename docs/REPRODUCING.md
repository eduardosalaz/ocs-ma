# Reproducing the manuscript

"How much genetic gain is lost by rounding optimum contributions to whole matings? A one-generation upper
bound for breeding programs of different size" (Salazar-Treviño and Gómez-Rocha).

Every table, figure and printed number of the article and its Supporting Information (SI) is generated from
the result files in `results/` by the scripts named below, and every solve writes a log under
`results/logs/`. All commands run from the repository root.

## 0. What needs which software

| Task | Needs |
|---|---|
| Recompute every printed number from the stored results (`scripts/release/verify_manuscript_numbers.py`) | Python with NumPy and pandas, and `amplpy` installed (imported by one helper; no licence or solver used) |
| Regenerate the tables (`scripts/analysis/make_*.py`) and figures (`make_paper_figures.py`) | Python with NumPy, pandas, matplotlib |
| Local search over single matings, coancestry floor (`local_search_counts.py`, `floor_multistart.py`) | Python with NumPy only (no solver) |
| Continuous OCS (stage 1) and integer OCS (`models/f3_marginal.mod`) | AMPL with Gurobi 13.0.1, through `amplpy` |
| Mate allocation and the other integer linear programs | AMPL with HiGHS (the free AMPL Community Edition is enough) |
| Bound with the integer structure and reduced integer OCS (SI Section S9), one stage-1 repair (SI Section S8) | `gurobipy` 13.0.3 |
| Simulated populations, optiSel comparisons | R 4.6.0 with MoBPS 1.13.15 and optiSel |
| The published GOCSMA pipeline (article Table 5) | Julia 1.11 with JuMP, COSMO and SCIP |

The relaxation bound only needs a solver for continuous OCS (a convex quadratically constrained problem);
any such solver can replace Gurobi for it.

## 1. Environment

```
python -m venv .venv
.venv/Scripts/python -m pip install amplpy numpy pandas matplotlib scipy requests gurobipy==13.0.3
.venv/Scripts/python -m amplpy.modules install highs gurobi
Rscript -e 'install.packages(c("MoBPS", "optiSel"))'     # only to regenerate populations / optiSel runs
julia julia/gocsma_env_setup.jl                            # only for article Table 5
```

On Linux or macOS use `.venv/bin/python`. Shell drivers call `.venv/Scripts/python.exe` unless the
variable `PY` is set, e.g. `PY=python bash scripts/leakage/run_round4.sh A`. The R scripts use the
default library path; set `OCS_R_LIB` to use another. Solver versions used: Gurobi 13.0.1 (AMPL module)
and 13.0.3 (`gurobipy`); HiGHS 1.11 (runs before 13 August 2026) and 1.14.0 (later runs); the integer
linear programs are solved to proven optimality, so the HiGHS version does not change results.

## 2. Data

| File | Provenance |
|---|---|
| `data/qtlmas2010.npz` | built by `scripts/prep/load_qtlmas2010.py` from the public QTLMAS2010 data (Szydłowski and Paczyńska 2011) as distributed with GOCSMA (`data/QTLMAS2010gen.txt`, `GOCSMA/tbv.txt`) |
| `data/mobps_field_500.npz`, `data/mobps_nucleus_500.npz` | `Rscript mobps/generate_mobps.R field_500` (resp. `nucleus_500`), seed 42, then `python mobps/load_mobps_to_npz.py mobps_<config>` |
| `data/mobps_<structure>_s{7,101,202}.npz` | replicate populations: `Rscript mobps/generate_mobps.R <config> <seed> <config>_s<seed>` |
| `data/mobps_smallprog_s<seed>.npz`, `data/mobps_smallrel_s<seed>.npz` | small candidate sets (25 sires, 75 dams), seeds 42, 7, 101, 202, 303: `Rscript mobps/generate_mobps.R smallprog <seed>` (resp. `smallrel`) |
| `data/mobps_small.npz` | the 200 + 200 population of the optiSel comparison (SI Table S2): `Rscript mobps/generate_mobps_small.R` |
| `data/pic_t5.npz` | PIC candidate cohort (215 sires, 476 dams) from File S1 of Cleveland et al. (2012) by `scripts/prep/build_pic.py`; the raw genotypes are not redistributed (`DATA_NOTICE.md`) |
| `data/pic_sub_s<seed>.npz` | 25 sires and 75 dams drawn from `pic_t5.npz`: `python scripts/leakage/make_small_subsets.py 42 7 101 202 303` |

All sets use the VanRaden method-1 genomic relationship matrix centred on the candidates.

## 3. Settings

Budgets theta in {0.005, 0.0075, 0.01, 0.015, 0.02, 0.03}; at most three matings per dam unless a folder
name contains `k1` (one per dam); `s10` adds a limit of N/10 matings per sire; contribution threshold
1e-4. Integer OCS: relative tolerance 1e-6, started from the local search's plan, 5 minutes per budget
on the four large sets and 2 minutes on the small sets; the small-set solves that stopped at 2 minutes
were run again, the 12 with the largest gaps for 20 minutes and the other 134 for 10
(`scripts/leakage/trial_long_small.py`), and the longer solve replaces the first in every table.
Reduced integer OCS (SI S9): 20 minutes, tolerance 1e-4. Result folders are `results/<set>[_<tag>]/`,
with `<tag>` such as `n30`, `cap1` (one per dam at the article sizes), `k1n50`, `k1s10n50`, `n30fs`
(budgets set from the floor). Every driver is resume-safe: rerunning skips finished cells.

## 4. Item-to-command map

Tables and numbers are written to `ocs_ma_paper/generated/` by

```
python scripts/analysis/make_main_tables.py
python scripts/analysis/make_si_tables.py
python scripts/analysis/make_round5.py
python scripts/analysis/make_optisel_rounding_table.py
python scripts/analysis/make_paper_figures.py g13 g14 g15    # then copy results/figures/g1[3-5]*.png to ocs_ma_paper/figures/
```

All of them read the result folders through `scripts/analysis/paper_frames.py`. The runs that produce
those folders are:

| Item | Runs | Main outputs |
|---|---|---|
| Article Table 2 (candidate sets) | `python scripts/prep/compute_kinship_stats.py` (PIC cells by `make_main_tables.py`) | `results/kinship_stats.csv` |
| Article Tables 3 and 4; SI Tables S4 and S5 (comparison at the stated budget, both dam settings) | `bash scripts/leakage/run_referee_followups.sh qtlmas`, `... mobps`, `... pic`, `... cap1`, `... bounds`; then `bash scripts/leakage/run_round3.sh A` and `... B` (local search, Lagrangian relaxation bound, integer OCS from the local-search plan); `bash scripts/leakage/run_round4.sh A` (integer OCS at the article sizes) | `f1_capped_sweep.csv` (capped pipeline), `f1_thetasafe_sweep.csv` (budget-search pipeline), `relaxation_ceilings.csv`, `local_search.csv`, `f3_marginal_lsstart.csv` |
| Article Figure 1; SI Tables S6 and S7 (number of matings varied, replicates) | `bash scripts/leakage/run_referee_followups.sh nsweep`, `bash scripts/leakage/run_nsweep_integer.sh`, `bash scripts/leakage/run_round3.sh B` | `results/<set>_n<N>/` |
| Article Figure 2; SI Table S8 (floor share) | `python scripts/leakage/floor_multistart.py` (after the runs above) | `results/<folder>/coancestry_floor.csv` |
| Article Figure 3; SI Table S9 (budgets set from the floor) | `bash scripts/leakage/run_floorshare.sh` | `results/<set>_n<N>fs/` |
| Section 3.3; SI Table S10 (one mating per dam, limit per sire) | `bash scripts/leakage/run_round4.sh B` | `results/<set>_k1n<N>/`, `results/<set>_k1s10n<N>/` |
| Section 3.4; SI Tables S11 and S12 (small candidate sets) | `THREADS=4 bash scripts/leakage/run_round4.sh C` (simulated small program), `bash scripts/leakage/run_small2.sh` (closely related sets and PIC subsamples), `python scripts/leakage/fix_relaxation_cell.py pic_sub_s303 k1n75 75 1 0.005`, then `python scripts/leakage/trial_long_small.py 12 1200 4` and `python scripts/leakage/trial_long_small.py 200 600 4` (longer reruns) | `results/{mobps_smallprog,mobps_smallrel,pic_sub}_s<seed>_<tag>/`, `f3_marginal_lsstart_t{20,10}_<theta>.csv` |
| SI Table S13; Section 3.2 (bound with the integer structure, reduced integer OCS) | `bash scripts/leakage/run_reduced.sh` | `results/<set>_n<N>/reduced_integer.csv` |
| SI Table S1 (status of every integer solve) | from the logs of the runs above, through `make_si_tables.py`; the one-hour diagnostic: `bash scripts/leakage/run_long_diagnostic.sh` | `results/logs/*_f3_marginal_lsstart_*.log`, `results/qtlmas2010_n30/f3_marginal_lsstart_long.csv` |
| SI Table S2 (continuous OCS against optiSel) | `Rscript mobps/run_optisel_qtlmas2010.R <dataset>` | `results/optisel_*.csv` |
| SI Table S3 (optiSel's rounding function on our contributions) | `python scripts/leakage/optisel_rounding.py data/<set>.npz --N <N> [--tag n<N>]` (calls `mobps/optisel_noffspring.R`) | `results/<set>[_n<N>]/optisel_rounding.csv` |
| Article Table 5; SI Section S2 (published GOCSMA pipeline) | `julia --project=julia/gocsma_env julia/audit_gocsma_julia.jl`; independent AMPL implementation: `python scripts/leakage/audit_gocsma_leakage.py` | `results/gocsma_julia_audit.csv`, `results/gocsma_leakage_audit.csv`, logs `results/logs/gocsma_julia_*.log` |
| SI Table S14 (uncapped control) | `python scripts/leakage/audit_f1_leakage.py` | `results/f1_leakage_audit.csv` |
| SI Tables S15 to S17, Figure S1 (mate-relationship model) | `python scripts/crosspop/run_f2_exact_structure.py`, `python scripts/crosspop/run_f2_replicate_stability.py`, `python scripts/qtlmas/run_f2_capsire_sweep.py`; Figure S1 also needs `python scripts/leakage/mate_integer_ocs_plans.py data/<set>.npz` | `results/f2_exact_structure.csv`, `f2_feasibility_floor.csv`, `f2_replicate_stability.csv`, `f2_capsire_sweep.csv`, `results/<set>/f3_marginal_nominal_mating.csv` |
| SI Section S12 (mating design at fixed counts) | `python scripts/leakage/mate_integer_ocs_plans.py data/qtlmas2010.npz` | `results/qtlmas2010/f3_marginal_nominal_mating.csv` |
| SI Section S4 (PIC cohort) | `python scripts/prep/build_pic.py`, `bash scripts/leakage/run_pic_audit.sh`, `python scripts/leakage/summarize_pic_audit.py` | `results/pic_t5/` |

## 5. Compiling, checking and packaging

```
cd ocs_ma_paper
latexmk -pdf -g main.tex && latexmk -pdf -g supporting_information.tex     # twice each: the two documents cross-reference
latexmk -pdf -g main.tex && latexmk -pdf -g supporting_information.tex
cd ..
python scripts/release/verify_manuscript_numbers.py   # recomputes the printed numbers from the result files
python scripts/release/build_word_draft.py            # Word version of the article
python scripts/release/build_release_artifact.py --zip
```

`verify_manuscript_numbers.py` is the release gate: it recomputes the numbers printed in the article and
the SI from the result files (836 checks at release) and exits with an error if any differs. It also runs
inside the released archive. Wall-clock times are read from the stored result files and logs.

## 6. Logs

Every solve writes `results/logs/<run>_<params>.log` (decimal point written `p`, e.g.
`pic_t5_n30_f3_marginal_lsstart_0p005.log`). `python scripts/analysis/summarize_solver_logs.py --glob
'<pattern>'` extracts status, gap, incumbent and bound from any set of logs.

## 7. Notes

- MoBPS generation is seeded, but MoBPS versions may change the populations; the `.npz` files used in the
  paper are included, so no regeneration is needed.
- The number of animals above the 1e-4 contribution threshold in a stage-1 solution can move by one or
  two between barrier runs; objectives agree to 1e-4 relative (SI Table S2).
- The upper bound reported throughout is the Lagrangian relaxation bound (`relaxation_ceilings.py`,
  `bound_kind = lagrangian`). Gurobi's own bound is used only where the article says so (SI Section S3).

## Appendix: earlier analyses kept in the archive

Results of analyses from an earlier, longer version of this study remain in `results/` and some are
still read by the number checks; the article does not report them. They used internal labels F1 to F5
(F1-clean = uncapped control, F1-capped = capped pipeline, theta-safe = budget-search pipeline, F2 =
mate-relationship model, F3 = group-coancestry model in mating variables, F4/F5 = both constraints and
operational restrictions); scripts and folders keep these names.

| Analysis | Command | Output |
|---|---|---|
| Joint models in mating variables on QTLMAS2010 (F3, sparse, SOCP) | `python scripts/qtlmas/run_f3_qtlmas2010.py`, `run_f3_sparse_qtlmas2010.py`, `run_f3_socp_qtlmas2010.py` | `results/f3*_qtlmas2010.npz` |
| Definiteness of G and the SOCP ridge | `python scripts/analysis/check_g_definiteness.py` | `results/g_definiteness.csv`, `results/g_ridge_effect.csv` |
| Sweeps of the joint models | `python scripts/qtlmas/run_pareto_sweep.py`, `scripts/crosspop/run_pareto_sweep_dataset.py`, `scripts/qtlmas/run_f4_pareto_sweep.py`, `scripts/qtlmas/run_f5_tight_sweep.py` | `results/*pareto_sweep.csv`, `results/f5_tight_sweep.csv` |
| Lexicographic tie-break of F3 | `python scripts/crosspop/run_f3_lex_sweep_dataset.py <npz>`, `python scripts/analysis/analyze_f3lex_distribution.py` | `results/<set>/f3_lex_sweep.csv`, `results/f3lex_distribution.csv` |
| Matched comparisons and certificates | `python scripts/leakage/run_f3_matched_rerun.py`, `summarize_matched_bounds.py`, `run_f3_dense_matched.py`, `summarize_dense_bounds.py` | `results/f3_matched_*.csv`, `results/f3_dense_matched*.csv` |
| Sensitivity to the dam limit, scalability | `python scripts/crosspop/run_capd_sensitivity.py`, `python scripts/qtlmas/run_scalability_qtlmas2010.py` | `results/capd_sensitivity.csv`, `results/scalability_qtlmas2010.csv` |
