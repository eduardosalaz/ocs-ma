# =============================================================================
# F1 Stage 1: Classical Optimal Contribution Selection (QCQP)
# =============================================================================
# Meuwissen (1997) formulation:
#   max  mu' w
#   s.t. w' A w <= c_bar   (group coancestry bound)
#        sum(w_sires) = 0.5
#        sum(w_dams)  = 0.5
#        w >= 0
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

var w {i in CANDIDATES} >= 0;              # genetic contributions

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
