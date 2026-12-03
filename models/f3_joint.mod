# =============================================================================
# F3: Joint OCS + MA with parental quadratic coancestry (MIQCQP)
# =============================================================================
# Replaces F2's linear offspring-coancestry constraint with the classical
# parental half-coancestry bound from Meuwissen (1997), but enforced jointly
# with integer mate allocation:
#
#   max  sum_{i,j} ((mu_s[i] + mu_d[j]) / 2) * x[i,j]
#   s.t. 0.5 w' A w <= theta             (parental half-coancestry)
#        w_i = (1/(2N)) sum_j x[i,j]      for i in SIRES
#        w_j = (1/(2N)) sum_i x[i,j]      for j in DAMS
#        sum_{i,j} x[i,j] = N
#        sum_j x[i,j] <= Cap_s[i]
#        sum_i x[i,j] <= Cap_d[j]
#        x >= 0 integer,  w >= 0
#
# Notes:
#   - The 1/(2N) scaling makes sum_{i in SIRES} w[i] = 0.5 and
#     sum_{j in DAMS} w[j] = 0.5, matching the OCS convention used in F1.
#   - A is the full relationship/genomic matrix indexed over all candidates
#     (sire-sire, sire-dam, dam-dam terms all enter the parental coancestry).
#   - Convex MIQCQP because A is PSD (G via VanRaden 1 is PSD by construction).
#     Requires Gurobi/CPLEX/Xpress.
# =============================================================================

set SIRES;
set DAMS;
set CANDIDATES = SIRES union DAMS;

param mu_s {SIRES};
param mu_d {DAMS};
param A {CANDIDATES, CANDIDATES};
param N integer > 0;
param theta >= 0;
param Cap_s {SIRES} integer > 0;
param Cap_d {DAMS} integer > 0;

var x {SIRES, DAMS} integer >= 0;
var w {CANDIDATES} >= 0;

maximize Genetic_Gain:
    sum {i in SIRES, j in DAMS} ((mu_s[i] + mu_d[j]) / 2) * x[i,j];

subject to Total_Matings:
    sum {i in SIRES, j in DAMS} x[i,j] = N;

subject to Sire_Capacity {i in SIRES}:
    sum {j in DAMS} x[i,j] <= Cap_s[i];

subject to Dam_Capacity {j in DAMS}:
    sum {i in SIRES} x[i,j] <= Cap_d[j];

subject to W_Sire_Link {i in SIRES}:
    w[i] = (1 / (2 * N)) * sum {j in DAMS} x[i,j];

subject to W_Dam_Link {j in DAMS}:
    w[j] = (1 / (2 * N)) * sum {i in SIRES} x[i,j];

subject to Parental_Coancestry:
    0.5 * sum {i in CANDIDATES, j in CANDIDATES} A[i,j] * w[i] * w[j] <= theta;
