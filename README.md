# How much genetic gain is lost by rounding optimum contributions to whole matings? A one-generation upper bound for breeding programs of different size

Reproducibility archive for the manuscript by Eduardo Salazar-Treviño
([0009-0006-9872-4825](https://orcid.org/0009-0006-9872-4825)) and José Emmanuel Gómez-Rocha
([0000-0002-0295-3003](https://orcid.org/0000-0002-0295-3003)). The manuscript sources and the compiled
PDFs (article `main.pdf`, Supporting Information `supporting_information.pdf`) are in `ocs_ma_paper/`.
Every table, figure and printed number is produced by a named script from the result files in
`results/`, and every solve has its solver log in `results/logs/`.

**Archive and citation.** Version 1.0.0 is archived at Zenodo, DOI
[10.5281/zenodo.24038353](https://doi.org/10.5281/zenodo.24038353), the DOI cited in the manuscript's
data availability statement. Cite the manuscript for the results and the archive for code and data;
`CITATION.cff` is the machine-readable citation.

**Licence.** Code and documentation are MIT (`LICENSE`). The data files have their own terms
(`DATA_NOTICE.md`): QTLMAS2010 under its original terms, the MoBPS populations CC0, the files derived
from the PIC data CC BY 3.0.

## Check the numbers without any solver

```
python -m pip install numpy pandas amplpy
python scripts/release/verify_manuscript_numbers.py
```

(`amplpy` is only imported by one helper; no AMPL licence or solver is used.) This recomputes the numbers printed in the article and the Supporting Information from the stored
result files (836 checks) and writes `results/manuscript_number_check.csv`. The local search over single
matings (`scripts/leakage/local_search_counts.py`) also needs only NumPy.

## Regenerate tables and figures

```
python -m pip install matplotlib
python scripts/analysis/make_main_tables.py
python scripts/analysis/make_si_tables.py
python scripts/analysis/make_round5.py
python scripts/analysis/make_optisel_rounding_table.py
python scripts/analysis/make_paper_figures.py g13 g14 g15
```

## Rerun the optimizations

Continuous and integer OCS use AMPL with Gurobi 13.0.1 through `amplpy`; mate allocation and the other
integer linear programs use HiGHS (the free AMPL Community Edition is enough for these); the bound with
the integer structure uses `gurobipy` 13.0.3. Any solver for convex quadratically constrained problems
can compute the relaxation bound. R (MoBPS, optiSel) and Julia (the published GOCSMA pipeline) are only
needed to regenerate the populations and article Table 5; their outputs are included. The map from every
table and figure to the commands that produce it is in [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

## Layout

```
models/        AMPL models; models/f3_marginal.mod is integer OCS in mating counts
scripts/
  lib/         data loading, realized statistics, solver-log paths
  prep/        building the .npz candidate sets, kinship statistics
  leakage/     capped and budget-search pipelines, local search, relaxation bounds, integer OCS,
               coancestry floor, reduced solves, small-set reruns, checks on final plans
  analysis/    tables, figures and quoted numbers (all read results through paper_frames.py)
  crosspop/    drivers for the mate-relationship model on all sets
  qtlmas/      QTLMAS2010 drivers kept from an earlier version of the study
  release/     verify_manuscript_numbers.py, build_release_artifact.py, build_word_draft.py, zenodo_deposit.py
julia/         adaptation of the published GOCSMA script and its Julia environment
mobps/         MoBPS population generator, optiSel runners (R) and CSV/.npz helpers
data/          the candidate sets (.npz) and the QTLMAS2010 genotypes
GOCSMA/        QTLMAS2010 true breeding values as distributed with GOCSMA (tbv.txt)
results/       result files, figures and solver logs
ocs_ma_paper/  manuscript sources, figures, compiled PDFs, Word draft
docs/          REPRODUCING.md; math_models.md and experiments.md document an earlier, longer version of the
               study whose results remain in results/
```
