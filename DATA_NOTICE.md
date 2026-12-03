# Data notice

The MIT licence in `LICENSE` covers the code and documentation written for this study. The data files
below have the terms stated here.

**QTLMAS2010** (`data/QTLMAS2010gen.txt`, `GOCSMA/tbv.txt`). Genotypes and true breeding values of the
QTLMAS 2010 workshop dataset (Szydłowski and Paczyńska, BMC Proceedings 5(Suppl 3):S1, 2011), in the
form distributed with the GOCSMA code of Waldmann (2025, https://github.com/patwa67/GOCSMA). That
repository has no licence file; the two files are included unchanged so that the results can be
reproduced, remain under the terms of their original publication, and are not covered by the MIT
licence. `data/qtlmas2010.npz` is derived from them by `scripts/prep/load_qtlmas2010.py`. No other
GOCSMA material is included; `julia/audit_gocsma_julia.jl` is our adaptation of the published script
(see its header) and runs against a separate copy of the GOCSMA code.

**MoBPS-simulated populations** (`data/mobps_*.npz` and the genotype and metadata exports
`mobps/mobps_*_geno.csv`, `mobps/mobps_*_meta.csv`) were generated for this study and are released under
CC0 1.0.

**PIC line.** `data/pic_t5.npz` is derived from File S1 of Cleveland, Hickey and Forni (2012), A common
dataset for genomic analysis of livestock populations, G3 2:429-435, doi:10.1534/g3.111.001453,
published under CC BY 3.0. It holds the anonymised animal identifiers, sex inferred from the pedigree,
standardised breeding values and the genomic relationship matrix of 691 candidates. The five subsets
`data/pic_sub_s{42,7,101,202,303}.npz` (25 sires and 75 dams each, drawn by
`scripts/leakage/make_small_subsets.py`) are derived from `pic_t5.npz`. These files are under CC BY 3.0
as derivatives of File S1 and are not covered by the MIT licence. The raw genotypes are not
redistributed; `scripts/prep/build_pic.py` states their source and checksum and rebuilds
`pic_t5.npz` from them.
