# =============================================================================
# F2-sparse: F2 over a sparse subset of (sire, dam) pairs (MIP)
# =============================================================================
# Identical to F2 except x and a are defined only over a chosen set PAIRS,
# rather than the full Cartesian SIRES x DAMS. Used together with per-dam
# Pareto preprocessing (see ocs_utils.per_dam_pareto_mask) to shrink the
# variable count by ~180x on QTLMAS2010 without changing the optimum (under
# unconstrained per-sire capacity).
# =============================================================================

set SIRES;
set DAMS;
set PAIRS within {SIRES, DAMS};

# Derived sets for clean capacity constraints
set DAMS_OF {i in SIRES} := {j in DAMS: (i,j) in PAIRS};
set SIRES_OF {j in DAMS} := {i in SIRES: (i,j) in PAIRS};

param mu_s {SIRES};
param mu_d {DAMS};
param a {PAIRS};
param N integer > 0;
param c_bar;
param Cap_s {SIRES} integer > 0;
param Cap_d {DAMS} integer > 0;

var x {(i,j) in PAIRS} integer >= 0;

maximize Genetic_Gain:
    sum {(i,j) in PAIRS} ((mu_s[i] + mu_d[j]) / 2) * x[i,j];

subject to Offspring_Coancestry:
    (1/N) * sum {(i,j) in PAIRS} a[i,j] * x[i,j] <= c_bar;

subject to Total_Matings:
    sum {(i,j) in PAIRS} x[i,j] = N;

subject to Sire_Capacity {i in SIRES}:
    sum {j in DAMS_OF[i]} x[i,j] <= Cap_s[i];

subject to Dam_Capacity {j in DAMS}:
    sum {i in SIRES_OF[j]} x[i,j] <= Cap_d[j];
