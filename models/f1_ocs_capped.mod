# =============================================================================
# F1 Stage 1 capped: OCS QCQP with per-candidate contribution upper bounds
# =============================================================================
# Identical to f1_ocs.mod plus box constraints w[i] <= w_ub[i]. Setting
# w_ub[j] = Cap_d / (2N) for dams (and Cap_s / (2N) for sires) makes the
# continuous OCS respect the capacity limits that the joint formulations
# (F2-F5) impose on integer matings, so the rounded plan can satisfy them.
#
# Problem class: Convex QCQP (A is PSD)
# Requires: Gurobi, CPLEX, COPT, Xpress, or Mosek
# =============================================================================

set SIRES;
set DAMS;
set CANDIDATES = SIRES union DAMS;

param mu {CANDIDATES};                     # estimated breeding values
param A {CANDIDATES, CANDIDATES};          # additive relationship matrix
param c_bar >= 0;                          # max allowable group coancestry
param w_ub {CANDIDATES} default 0.5;       # per-candidate contribution cap

var w {i in CANDIDATES} >= 0, <= w_ub[i];  # genetic contributions

maximize Genetic_Gain:
    sum {i in CANDIDATES} mu[i] * w[i];

# Quadratic coancestry constraint: w' A w <= c_bar
subject to Coancestry_Bound:
    sum {i in CANDIDATES, j in CANDIDATES} A[i,j] * w[i] * w[j] <= c_bar;

# Gender contribution constraints
subject to Sire_Contribution:
    sum {i in SIRES} w[i] = 0.5;

subject to Dam_Contribution:
    sum {j in DAMS} w[j] = 0.5;
