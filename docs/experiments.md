# Experiments: Status

Living index of every experiment in the study. Status convention:
- done: code written, run, artifact saved
- partial: drafted or run but not at v1-paper-quality
- pending: not yet started

For mathematical formulations: `math_models.md`. For the command that
produces each table and figure: `REPRODUCING.md`. For results and
interpretation: the manuscript in `ocs_ma_paper/`.

Script names are given without their folder: Python drivers live under
`scripts/<group>/` (`lib`, `prep`, `qtlmas`, `crosspop`, `leakage`,
`analysis`, `release`), AMPL models under `models/`, the Julia audit
under `julia/`. Entries that were superseded by the constraint-leakage
audit (section M) are struck through and kept as the audit trail.

---

## A. Data and preprocessing

| # | Name | Script | Output | Status |
|---|---|---|---|---|
| A1 | QTLMAS2010 loader | `load_qtlmas2010.py` | `data/qtlmas2010.npz` | done |
| A2 | Per-dam Pareto pair preprocessing | `run_preprocessing.py` | `results/preprocessing_pairs.npz` | done (180× reduction) |
| A3 | Variable preprocessing under finite Cap_s validation | `validate_preprocessing_capsire.py` | `results/preprocessing_capsire_validation.csv` | done (within 0.1% at Cap_s ≥ 10; 0.3-0.4% loss at Cap_s ≤ 5; Table S8) |
| A4 | G-matrix kinship statistics across datasets | `compute_kinship_stats.py` | `results/kinship_stats.csv` | done (manuscript Table 7) |

---

## B. F1 (classical sequential)

| # | Name | Script | Status |
|---|---|---|---|
| B1 | F1 stage 1 (continuous OCS QCQP) at θ=0.01 | `run_f1_qtlmas2010.py` | done; reproduces the GOCSMA benchmark (binary-variant gain to two decimals, B2) |
| B2 | F1 stage 2, 3 variants (clean, GOCSMA-bin, GOCSMA-int) | `run_f1_stage2_qtlmas2010.py` | done; GOCSMA-bin matches paper (13.72 vs 13.73) |
| B3 | F1 sweep over θ (within Pareto sweep, QTLMAS2010) | `run_pareto_sweep.py` | done (6 θ values) |
| B4 | F1 stage 1 on any dataset .npz (cross-validation) | `run_f1_stage1_dataset.py` | done |
| B5 | F1-clean Pareto sweep on `mobps_field_500` and `mobps_nucleus_500` (added 2026-05-02) | `run_f1_pareto_sweep_dataset.py` | done; ~~F1-clean dominates F3 across all 18 cells~~ SUPERSEDED 2026-08-14: dominance was Cap_d leakage; see section M |
| B6 | F1-clean vs F3 matched-realised-parental analysis | `analyze_f1_vs_f3_matched_parental.py` | done; ~~F1-clean +0.21 to +1.04 TBV~~ SUPERSEDED 2026-08-14: see section M (also: QTLMAS realised parental was assumed = θ, never measured) |

---

## C. F2 (joint linear MIP)

| # | Name | Script | Status |
|---|---|---|---|
| C1 | F2 single-point at c̄_o=−0.10 | `run_f2_qtlmas2010.py` | done |
| C2 | F2 Cap_s sensitivity (5, 10, 15, 25, ∞): full Cartesian, exact | `run_f2_capsire_sweep.py` | done; against the capped pipeline: about +7% from joint optimization at comparable sire diversity, about +10 points from concentration (Table S10) |
| C3 | F2-sparse with preprocessing + validation vs full F2 | `run_f2_sparse_qtlmas2010.py` | done; 166× speedup in the archived run (0.32 s vs 53 s; an earlier run gave 42×), optimum preserved at Cap_s=∞ |
| C4 | F2 sweep over c̄_o (within Pareto sweep, two Cap_s) | `run_pareto_sweep.py` | done (6 c̄_o × 2 Cap_s) |

---

## D. F3 (joint MIQCQP, parental quadratic)

| # | Name | Script | Status |
|---|---|---|---|
| D1 | F3-MIQCQP dense single-point at θ_p=0.01 | `run_f3_qtlmas2010.py` | done (1 h time limit, final gap 0.18%) |
| D2 | F3-SOCP solo timing | `run_f3_socp_qtlmas2010.py` | done (1h timelimit; marginal advantage at QTLMAS scale) |
| D2b | Is the SOCP ridge needed? G definiteness + realised ridge effect | `check_g_definiteness.py` | done 2026-11-07: G is PSD rank n-1 (G1 = 0) on all cohorts; unperturbed Cholesky fails on MoBPS; ridge effect 2e-8 = 2 ppm of theta at solved w. Ridge sweep deferred to referee request |
| D3 | F3-sparse single-point at θ_p=0.01 | `run_f3_sparse_qtlmas2010.py` | done (1 h time limit, final gap 0.06% against 0.18% for dense) |
| D4 | F3 Pareto sweep over θ_p (sparse) | `run_f3_pareto_sweep.py` | done (5 of 6 hit the time limit; final gaps 0.02-0.15%, and 0.98% at θ_p=0.005; Table S1) |
| D5 | F3-LEX sweep on all three populations (added 2026-05-02) | `run_f3_lex_sweep_dataset.py` | done (3 pops × 6 θ_p values); F3-LEX gain == F3 gain to 12 decimals (verifies F3-factors-through-w proposition); pulls realised pair_a within ±0.01 of F1-clean's value |
| D6 | F3 free-axis isolation experiment (added 2026-05-03) | `run_f3_isolation.py` (uses `f3_isolation.mod`) | done; QTLMAS2010 at θ_p=0.01, fix w* from F3-sparse, solve three ILPs with marginals 2Nw* and (A) min Σ G_ij x_ij, (B) max, (C) feasibility. Gain identical to 10 decimals across all three (13.9761844997); realised pair_a from -0.128 to +0.234: width 0.362. Direct demonstration of Proposition 1's mechanism (same w*, different x*). Manuscript Figure G11. |

---

## E. F4 (joint MIQCQP, both constraints)

| # | Name | Script | Status |
|---|---|---|---|
| E1 | F4-sparse single-point at (θ_p=0.01, c̄_o=−0.05) | `run_f4_sparse_qtlmas2010.py` | done |
| E2 | F4-MIQCQP dense single-point | `run_f4_qtlmas2010.py` | done (1h timelimit; gap < 0.5%) |
| E3 | F4 2D Pareto sweep over (θ_p, c̄_o), 5×5 grid | `run_f4_pareto_sweep.py` | done; single binding edge at c̄_o=−0.12 |

---

## F. F5 (operational constraints)

| # | Name | Script | Status |
|---|---|---|---|
| F1 | F5-sparse single-point at defaults (P_s=30, n_s=3) | `run_f5_sparse_qtlmas2010.py` | done; zero gap from F4 (defaults don't bind) |
| F2 | F5 tight sweep over (max_sires, min_use_s) | `run_f5_tight_sweep.py` | done; operational gap quantified: 0.7% at P_s=15, 5.6% at P_s=10, 1.74% at n_s=10 |
| F3 | F5 with rare-lineage representation | -- | pending (no QTLMAS2010 designation; framed as trivial linear extension) |
| F4 | F5 with multiple relationship matrices (native vs migrant) | -- | pending (no QTLMAS2010 designation) |

---

## G. Pareto frontier figures

| # | Name | Script / source | Output | Status |
|---|---|---|---|---|
| G1 | F1+F2 Pareto sweep + plot | `run_pareto_sweep.py` | `results/pareto_sweep.png` + `pareto_sweep.csv` | done |
| G2 | F1+F2+F3 combined Pareto plot | `run_f3_pareto_sweep.py` end | `results/pareto_sweep_with_f3.png` | done |
| G3 | F4 2D heatmap | `run_f4_pareto_sweep.py` end | `results/f4_pareto_heatmap.png` | done |
| G4 | Three-panel Pareto across populations (field, QTLMAS, nucleus) | `make_paper_figures.py g4` | `results/figures/g4_three_panel_pareto.png` | done (Figure 5) |
| G5 | F2 feasibility envelope across populations | `make_paper_figures.py g5` | `results/figures/g5_f2_feasibility.png` | done (Figure 6) |
| G6 | Scalability (solve time and reduction vs candidate pairs) | `make_paper_figures.py g6` | `results/figures/g6_scalability.png` | done (Figure 7) |
| G7 | F5 operational cost curves (max_sires + min_use_s) | `make_paper_figures.py g7` | `results/figures/g7_f5_operational.png` | done (Figure S1) |
| G8 | Conceptual schematic (matings, w from x, the two coancestry pathways) | `make_paper_figures.py g8` | `results/figures/g8_schematic.png` | done (Figure 1) |
| G9 | F3 free-axis demonstration (3 variants, same gain, different pair_a) | `make_paper_figures.py g9` | `results/figures/g9_f3_free_axis.png` | done (Figure 2) |
| G10 | ~~F1-clean vs F3 at matched parental coancestry~~ | `make_paper_figures.py g10` | `results/figures/g10_f1_vs_f3_matched_parental.png` | superseded: uncapped comparison, not in the manuscript (section M) |
| G11 | F3 free-axis isolation at fixed w* | `make_paper_figures.py g11` | `results/figures/g11_f3_isolation.png` | done (Figure 3) |
| G12 | Leakage decomposition and corrected comparison | `make_paper_figures.py g12` | `results/figures/g12_leakage_decomposition.png` | done (Figure 4) |

---

## H. Scalability

| # | Name | Script | Status |
|---|---|---|---|
| H1 | Subsampled QTLMAS2010 at sizes (50, 100, 250, 500, 815) for F2/F3/F4-sparse | `run_scalability_qtlmas2010.py` | done; F2 0.03-0.11s, F3/F4 < 0.5% gap in 30-min budget |
| H2 | `mobps_large_1000` scaling stress test | `mobps/generate_mobps.R large_1000` | drafted, not run |
| H3 | F1 stage 1 QCQP at scale | -- | pending (low priority; F1 already cheap on 3,226-cohort) |

---

## I. Cross-dataset validation (MoBPS three-population study)

| # | Name | Script | Output | Status |
|---|---|---|---|---|
| I1 | MoBPS small smoke test (200×200) | `mobps/generate_mobps.R small` + pipeline | `data/mobps_small.npz`, `results/mobps_small/` | done |
| I2 | `mobps_field_500` (open breed, narrowest spread of G) full study | `mobps/generate_mobps.R field_500` + sweep | `results/mobps_field_500/` | done |
| I3 | `mobps_nucleus_500` (closed nucleus, intermediate spread of G) full study | `mobps/generate_mobps.R nucleus_500` + sweep | `results/mobps_nucleus_500/` | done |
| I4 | `mobps_large_1000` scaling test | `mobps/generate_mobps.R large_1000` + pipeline | -- | not run |

Three-population findings (corrected 2026-08-14; see section M):
F2 has a population-dependent feasibility cliff and a universal
single-sire degeneracy at loose bounds. The sequential pipeline and F3
both produce smooth Pareto curves across all three populations. The
earlier statement that F1-clean dominates F3 by 0.21-1.04 TBV in all 18
cells is retracted: the uncapped pipeline violates the dam cap in every
cell, and with the pipeline capped and the comparison made at matched
realised parental coancestry the two tie within solver tolerance on the
12 MoBPS cells, while dense F3 is certified at or above the capped
pipeline on the six QTLMAS2010 cells. The F3-factors-through-w
proposition (`math_models.md` §7.1) is what makes the uncapped result a
certificate of leakage. F3-LEX preserves F3 gain to 12 decimals.

---

## J. Comparisons against external baselines

| # | Name | Script | Status |
|---|---|---|---|
| J1 | optiSel (R, Wellmann 2019) at MoBPS-small | `mobps/run_optisel_qtlmas2010.R mobps_small` | done; 4-decimal agreement, identical 54-individual selection set |
| J1b | optiSel on `mobps_field_500` and `mobps_nucleus_500` (added 2026-05-03) | `mobps/run_optisel_qtlmas2010.R <pop>` | done; 4-decimal objective agreement on both. field_500: 92 vs 95 selected (3-animal difference at ρ threshold), alabama 335s. nucleus_500: 59 vs 57 selected (29+30 Gurobi after the 2026-11-07 regeneration vs 27+30 optiSel; the earlier "identical 57" was a stale transcription), alabama 298s. |
| J2 | optiSel at QTLMAS2010 scale | `mobps/run_optisel_qtlmas2010.R qtlmas2010 30 1800` | done: wall-time-bounded, not memory-bounded. With `trace=TRUE` and 30-min/solver wall caps, alabama (iter 17, RSS 1.7 GB), slsqp (no iter trace), and cccp (iter 8, dgap 48.4, RSS 3 GB) all hit wall. 2-hour alabama-only retry reached iter 21 with growing per-iter cost (1.8 to 5.7 min/iter). Earlier "OOM" framing was wrong; reported as wall-time-bounded in Supporting text S1. The GOCSMA replication already provides QTLMAS-scale solver-path validation. |
| J3 | AlphaMate (executable) at θ=0.01 | -- | pending (low priority: heuristic baseline; optiSel is the academic reference) |
| J4 | GOCSMA (Julia, Waldmann 2025): direct reference run | `GOCSMA/GOCSMAQTLMAS.jl` | superseded by M8, which runs the authentic Julia pipeline |

---

## K. Reproducibility infrastructure

| # | Name | Status |
|---|---|---|
| K1 | Per-solve Gurobi/HiGHS log files at `results/logs/` | done (every driver uses `solver_log_path()`) |
| K1b | Solver termination summary (final gap + termination reason per solve) | done (added 2026-05-02); `summarize_solver_logs.py` produces `results/f3_qtlmas_sweep_gaps.csv`, `f3_field_sweep_gaps.csv`, `f3_nucleus_sweep_gaps.csv`, `f4_sweep_gaps.csv`. Manuscript Tables 2 and 4 and Tables S1, S7 carry the per-cell gap and termination disclosure. |
| K2 | `run_all_experiments.py` orchestrator with summary CSV | done |
| K3 | Sparse model variants for F2, F3, F4, F5 (with preprocessing) | done |
| K4 | `ocs_utils.py` shared helpers | done |
| K5 | Reproducibility README (deps, install, run order, expected outputs) | done (`README.md`, `docs/REPRODUCING.md`) |
| K6 | Code license + cleanup | done (`LICENSE`, `DATA_NOTICE.md`, `CITATION.cff`) |
| K7 | Zenodo deposit | done (DOI 10.5281/zenodo.24038353; `build_release_artifact.py`, `zenodo_deposit.py`) |
| K9 | Release gate: recompute printed numbers from the result files | done (`verify_manuscript_numbers.py`, 808 checks) |
| K8 | bioRxiv preprint | posted on submission |

---

## L. Manuscript

| # | Name | Status |
|---|---|---|
| L1 | Manuscript sources (`ocs_ma_paper/`), rewritten to the leakage narrative | done (main text Tables 1-7, Figures 1-7; 43 double-spaced pages) |
| L2 | Supporting Information (Tables S1-S12, Figure S1, Supporting text S1-S9) | done (`supporting_information.tex`) |
| L3 | `experiments.md` (this document) | kept current |
| L4 | `math_models.md`, mathematical reference | done |
| L5 | References | done (22 entries) |
| L6 | Authors, affiliations, statements | done |
| L7 | Title | done ("Sequential and joint optimum contribution selection with mate allocation: an upper bound on the integer optimum and two checks on the final mating plan") |

---

## M. Constraint-leakage audit and corrected comparison (added 2026-08-12/14)

Triggered by referee-style feedback on the F1-vs-F3 dominance claim.
Full narrative in Section 3.5 of the manuscript.

| # | Name | Script | Output | Status |
|---|---|---|---|---|
| M1 | F1-clean leakage audit (Cap_d + realised θ, all 18 cells) | `audit_f1_leakage.py` | `results/f1_leakage_audit.csv` | done; Cap_d=3 violated in 18/18 cells (max dam use up to 147); θ drift ≤1.76% rel, rounding-only |
| M2 | F1-capped pipeline (stage-1 box constraints + capped rounding) | `f1_ocs_capped.mod`, `run_f1_capped_sweep.py` | `results/<ds>/f1_capped_sweep.csv` | done; caps hold by construction; enforcing the cap costs 0.02-1.0 TBV vs uncapped |
| M3 | F3-sparse at matched realised θ (30-min + 3-h ext) | `run_f3_matched_rerun.py` | `results/f3_matched_rerun.csv`, `_ext.csv` | done; MoBPS: tie within mipgap (12/12); QTLMAS: F3-sparse certifiably 0.04-0.09 below F1-capped (6/6) |
| M4 | Pair-set restriction audit (LP feasibility over frontier pairs) | `analyze_pairset_restriction.py`, `pairset_feasibility.mod` | `results/pairset_restriction_audit.csv` | done; infeasible in 6/6 QTLMAS cells + tight MoBPS; zero stranded dams; plans use 21-53 off-frontier matings |
| M5 | Certified bound intervals (best-of passes) | `summarize_matched_bounds.py` | `results/f3_matched_bounds.csv` | done; supplementary-ready |
| M6 | F3-dense ≥ F1-capped certificates (MIP warm start) | `run_f3_dense_matched.py --warmstart` | `results/f3_dense_matched.csv` | done; 6/6 certified; surplus found ≤ +0.007; θ=0.02/0.03 solved to optimality, 0.03 exact equality |
| M6b | Certified ceiling on the dense surplus (tightest dual bound, cold + warm-started passes) | `summarize_dense_bounds.py` | `results/f3_dense_matched_bounds.csv` | done 2026-11-07; ceiling 0.027 / 0.012 / 0.006 TBV at θ = 0.005 / 0.0075 / 0.01; < 0.004 in the solved cells |
| M7 | GOCSMA stage-2B θ-drift audit (AMPL replication) | `audit_gocsma_leakage.py` | `results/gocsma_leakage_audit.csv` | done; GOCSMA-int overspends θ at every level, up to +187% at θ=0.005 (authentic Julia pipeline, M8: +167%; the manuscript quotes +167%) |
| M8 | GOCSMA θ-drift audit, authentic Julia pipeline (COSMO+SCIP) | `audit_gocsma_julia.jl` | `results/gocsma_julia_audit.csv` | done; confirms AMPL replication (θ=0.01 to 4 decimals); int variant +167% at θ=0.005, +74% at canonical θ=0.01 (published gain 14.10 reproduced) |
| M9 | F3-LEX within-plan pair-relationship distribution (reviewer Q) | `analyze_f3lex_distribution.py` | `results/f3lex_distribution.csv` | done; tiebreaker removes the right tail rather than trading it: max pair G falls +0.048 to −0.052 (QTLMAS), +0.290 to −0.019 (nucleus); share of positive-G matings 2-5% to 0%; distribution ≈ F1-capped. Manuscript Table S4 |
| M10 | F2 cliff/degeneracy stability across MoBPS seed replicates | `run_f2_replicate_stability.py` (+ seeded `generate_mobps.R`) | `results/f2_replicate_stability.csv` | done; field cliff −0.04 in 4/4; nucleus −0.12 in 3/4 (−0.10 in one); degeneracy universal 1-3 sires, 67-100% share at slack bound. Table S5 |
| M12 | Leakage audit on real genotypes (PIC nucleus line, 215 sires + 476 dams) | `scripts/leakage/run_pic_audit.sh` | `results/pic_t5/` | done 2026-11-09; design fixed in the script header; dense certificate for the 4 pair-set-infeasible cells run separately (`run_f3_dense_matched.py --pic --warmstart --time-limit 3600 --thetas 0.005 0.0075 0.01 0.02`): surplus found at most +0.0004, dual-bound ceiling 0.0027 SD units; Table S12 and Supporting text S9 |
| M13 | F2 feasibility floor (closed form) and zero-gap plan structure, all cohorts | `run_f2_exact_structure.py` | `results/f2_feasibility_floor.csv`, `results/f2_exact_structure.csv` | done 2026-11-10; floors -0.060 (field), -0.123 (nucleus), -0.271 (QTLMAS), -0.162 (PIC); at the default 1e-4 gap the number of sires used at loose bounds is not determined (nucleus at c_bar_o = 0: 3 sires at the default gap, 2 sires at 97% share at zero gap); Table S5, Figures 5-6 and Section 3.8.1-3.8.3 use the zero-gap values |
| M14 | Realised parental coancestry of every F2 plan | `run_f2_exact_structure.py`, `run_f2_capsire_sweep.py` | `results/f2_exact_structure.csv`, `results/f2_capsire_sweep.csv` | done 2026-11-11; QTLMAS2010 uncapped F2: 0.026 to 0.127 along the frontier, 0.058 at c_bar_o = -0.10 (0.033 with Cap_s = 5) against the pipeline's 0.01 budget; Table S10, Section 3.2 |
| M15 | Per-cell decomposition of the uncapped lead | `decompose_uncapped_lead.py` | `results/uncapped_lead_decomposition.csv` | done 2026-11-11; dam cap = 96-100% of the lead on MoBPS, 64-96% on QTLMAS2010 for theta >= 0.0075, 3% at theta = 0.005; Table S13 |
| M16 | Theta-safe capped pipeline (rounded plan never exceeds theta) | `run_f1_thetasafe_sweep.py` | `results/<cohort>/f1_thetasafe_sweep.csv`, plan files | done 2026-11-11; costs up to 0.14 TBV vs F1-capped on QTLMAS2010 (theta = 0.005), at most 0.0014 on MoBPS |
| M17 | Relaxation ceilings (capped stage 1 is the continuous relaxation of dense F3) | `relaxation_ceilings.py` | `results/<cohort>/relaxation_ceilings.csv` | done 2026-11-11; at the stated theta: at most 0.054 TBV (0.45% of gain) on QTLMAS2010, 0.0009 (0.07%) on MoBPS; at the matched theta they equal the dense dual ceilings of Table 4 and are at most 0.0001 on MoBPS; Table S14, Section 3.5 |
| M19 | Rounding of the stage-1 contributions with optiSel's own `noffspring()` (deterministic and 100 random draws), four sets, six N, six budgets | `scripts/leakage/optisel_rounding.py` (calls `MoBPS/optisel_noffspring.R`; set `OCS_R_LIB`), table by `scripts/analysis/make_optisel_rounding_table.py` | `results/<cohort>[_nN]/optisel_rounding.csv`, `ocs_ma_paper/generated/si_optisel_rounding.tex` | done 2026-11-20; deterministic rule gives the bounded pipeline's group coancestry in 117 of 144 cells; random default over budget in 38 to 90% of draws, by up to 8.2% at N >= 150 and 121% at N = 30 (QTLMAS2010); Table S3, Results 3.2 |
| M18 | Dense F3 at the stated theta solved in mating counts (n_S + n_D integers, `models/f3_marginal.mod`), warm-started from the theta-safe plan, all three cohorts | `run_f3_marginal.py --mode nominal` (queue: `run_referee_followups.sh`) | `results/<cohort>/f3_marginal_nominal.csv`, count files | done 2026-11-11; improvement found over the theta-safe plan: 0.023, 0.010, 0.022, 0.012, 0.000, 0.001 TBV on QTLMAS2010 (at most 0.19% of gain; solver bounds 0.054 down to 0.001; one cell optimal, five at the 30 min limit), 0.0000 to 0.0008 on MoBPS (at most 0.06%; 7 of 12 cells optimal, bounds within 0.0004 of the plans found). The x-space attempt (`run_f3_dense_cert.py`) was stopped as superseded; Table S14, Section 3.5 |
| M19 | One mating per dam (on the MoBPS sets every dam mated exactly once, so only sire contributions are optimised): bounded and budget-respecting pipelines, relaxation bounds, integer OCS in mating counts | `run_referee_followups.sh cap1` (drivers with `--kappa 1 --tag cap1`) | `results/<set>_cap1/` | 2026-11-11; Table 3 of the article |
| M20 | Stated-budget comparison on the PIC line | `run_referee_followups.sh pic` | `results/pic_t5/f1_thetasafe_sweep.csv`, `relaxation_ceilings.csv`, `f3_marginal_nominal.csv` | 2026-11-11; Table 3 of the article |
| M21 | Article tables and quoted numbers generated from the result files, gains in genetic SD | `scripts/analysis/make_main_tables.py` | `ocs_ma_paper/generated/*.tex` | 2026-11-11 |
| M22 | Relaxation bounds recomputed from the dual objective of the barrier solve (breeding values centred, barqcptol 1e-10) for all seven set-and-setting combinations; integer OCS on the MoBPS sets rerun with breeding values centred so that the 1e-6 relative gap applies to the gain | `run_referee_followups.sh bounds` (`relaxation_ceilings.py`, `run_f3_marginal.py --center-mu`) | `results/<set>[_cap1]/relaxation_ceilings.csv`, `f3_marginal_nominal.csv`; superseded files in `superseded_round1/` | 2026-11-11, second review round |
| M23 | Number of matings varied within each candidate set (N = 30 to 600 on QTLMAS2010 and PIC, 50 to 1000 on MoBPS): pipelines and relaxation bound | `run_referee_followups.sh nsweep` | `results/<set>_n<N>/` | 2026-11-11; article Figure 1, Table S5; integer OCS at 100 matings or fewer by `run_nsweep_integer.sh` |
| M24 | Minimum-coancestry mating of the integer OCS solutions | `scripts/leakage/mate_integer_ocs_plans.py` | `results/<set>/f3_marginal_nominal_mating.csv` | 2026-11-11; article Figure 2 |
| M25 | Supporting Information tables generated in genetic SD | `scripts/analysis/make_si_tables.py` | `ocs_ma_paper/generated/si_*.tex` | 2026-11-11 |
| M26 | Round 3 (2026-11-12): local search on mating counts after rounding (`local_search_counts.py`), relaxation bound made rigorous as a Lagrangian bound (`relaxation_ceilings.py`, `bound_kind = lagrangian`), integer OCS at N <= 100 started from the local-search plan with QCP node relaxations, N = 100 and 150 added to the sweep, MoBPS replicates (seeds 7, 101, 202) at N = 50, 100, 500 | `run_round3.sh A`, `run_round3.sh B` | `results/<set>[_<tag>]/local_search.csv`, `f3_marginal_lsstart.csv` | done 2026-11-12; with 150 matings or more the bound is at most 0.45% of gain; at N = 30 up to 13.7%; the local search recovers a quarter to a half of the largest losses; the loss follows floor / theta (article Figure 2). The solver's own bound was beaten by a feasible plan once (field_500, one mating per dam, theta = 0.02), so the article uses the Lagrangian bound only |
| M27 | One-hour integer OCS solve on QTLMAS2010, N = 30, theta = 0.005 (largest gap left after the local search) | `run_long_diagnostic.sh` | `results/qtlmas2010_n30/f3_marginal_lsstart_long.csv` | 2026-11-12 |
| M28 | Round 4 (2026-11-18/19): integer OCS at the Table 1 sizes restarted from the local-search plans (5 min); number of matings varied with one mating per dam, without and with a limit of N/10 matings per sire (`--sire-cap`); small candidate sets (25 sires, 75 dams, five MoBPS replicates, `generate_mobps.R smallprog`) with integer OCS (2 min); coancestry floor from many starts; bound also reported for the repaired bounded plan | `run_round4.sh A`, `B`, `C`; `floor_multistart.py` | `results/<set>_k1n<N>/`, `results/<set>_k1s10n<N>/`, `results/mobps_smallprog_s<seed>_<tag>/`, `results/<folder>/coancestry_floor.csv`, `results/k1_sweep_summary.csv`, `results/smallprog_cells.csv`, `results/integer_solves_summary.csv` | done 2026-11-19; small sets: 131 of 180 integer solves proved optimal, the local search's plan optimal in 102 and within 0.19% of gain in the other 29; one mating per dam: bound at most 0.20% of gain from 150 matings, the sire limit changes the largest bounds by at most 0.05 points; QTLMAS2010, N = 30: 13.67% for the budget search, 6.85% for the repaired plan; 6 of 102 integer solves on the four main sets proved optimality |
| M29 | Round 5 (2026-11-19/20): (1, 2) bound that keeps the integer structure (diagonal split of G, piecewise interpolation of n^2, Lagrangian bound maximized exactly over integer counts), removal of candidates no better plan can use, integer OCS on the rest (gurobipy, 20 min) on PIC and QTLMAS2010 at N = 30, 60; (3) budgets set as floor/share, share 0.10 to 0.75, 14 folders; (4) small sets of two further structures (MoBPS `smallrel`, PIC subsamples re-centred with JGJ), 60 folders | `run_reduced.sh`, `run_floorshare.sh`, `run_small2.sh`, `make_small_subsets.py`, `generate_mobps.R smallrel`, `fix_relaxation_cell.py`; `make_round5.py` | `results/<set>_n<N>/reduced_integer.csv`, `results/<set>_n<N>fs/`, `results/pic_sub_s<seed>_<tag>/`, `results/mobps_smallrel_s<seed>_<tag>/`, `results/floorshare_cells.csv`, `results/reduced_integer_summary.csv`, figure g16 | done 2026-11-20; PIC: local search proved optimal (within 0.01%) at theta >= 0.015, bound left at theta 0.005 cut from 7.29% to 5.89% (N = 30) and 1.55% to 1.20% (N = 60); QTLMAS2010: strengthening gives nothing on the full set (eigenvalue near 0), removal leaves 41 to 709 candidates at theta >= 0.015 and bound left <= 0.60%; theta 0.005 still 6.45%; floor share orders the bound (rank corr 0.96 to 0.99) but at a fixed share the bound rises with N on PIC and MoBPS (x1.4 to x4.4 from share 0.3) and falls with N on QTLMAS2010 (x0.5 to x0.9); small sets: 393 of 539 solves finished, local search within 0.19% everywhere, true loss of the pipeline at most 3.35% |
| M11 | Cap_d sensitivity sweep {2,3,5,10} on QTLMAS at θ=0.01 | `run_capd_sensitivity.py` | `results/capd_sensitivity.csv` | done; leakage against every cap (max dam use 13); F1-capped gain 13.81 to 14.30 across the ladder; F3 free-axis width insensitive 0.34-0.37 and mildly widens as cap tightens (conjecture corrected); F2 degeneracy worsens as cap loosens (10 to 4 sires). Table S6 |

---

## Summary

Every lettered section above has final data except the items
marked pending or not run: F3/F4 of section F (rare-lineage and
multiple-relationship-matrix extensions, which need breed-specific
data), H2/I4 (`mobps_large_1000` scaling stress), H3 and J3. None of
them is used in the manuscript.

Superseded and kept as the audit trail: B5, B6 and G10 (the uncapped
F1-clean versus F3 comparison). The corrected comparison is section M.

---

*Last updated: 2026-11-10. The F1-vs-F3 dominance claim is retracted as
a Cap_d leakage artifact; the corrected comparison shows the capped
sequential pipeline ties joint F3 within solver tolerance, F3-sparse
pays a certified 0.04-0.09 TBV preprocessing cost on QTLMAS2010, and
GOCSMA's stage 2B overspends its θ budget by up to +167% (authentic
pipeline; +187% in the AMPL replication). HiGHS runs after 2026-08-13
use 1.14.0 (earlier: 1.11).*
