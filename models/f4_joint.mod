# =============================================================================
# F4: Joint OCS + MA with BOTH offspring and parental coancestry (MIQCQP)
# =============================================================================
# Combines F2's linear offspring constraint with F3's quadratic parental
# constraint in a single joint formulation:
#
#   max  sum_{i,j} ((mu_s[i] + mu_d[j]) / 2) * x[i,j]
#   s.t. (1/N) sum_{i,j} A[i,j] x[i,j] <= c_bar_o     (linear, offspring)
#        0.5 w' A w <= theta_p                         (quadratic, parental)
#        w_i = (1/(2N)) sum_j x[i,j]      for i in SIRES
#        w_j = (1/(2N)) sum_i x[i,j]      for j in DAMS
#        sum_{i,j} x[i,j] = N
#        sum_j x[i,j] <= Cap_s[i]
#        sum_i x[i,j] <= Cap_d[j]
#        x >= 0 integer,  w >= 0
#
# Notes:
#   - The same matrix A is used for both constraints. The offspring constraint
#     uses only the sire-dam block A[i,j] for i in SIRES, j in DAMS; the
#     parental constraint uses the full bilinear w'Aw including sire-sire,
#     sire-dam, and dam-dam terms.
#   - Convex MIQCQP. Requires Gurobi/CPLEX/Xpress.
#   - Tests whether the two constraints meaningfully interact, i.e., whether
#     one dominates the other or both bind simultaneously at the optimum.
# =============================================================================

set SIRES;
set DAMS;
set CANDIDATES = SIRES union DAMS;

param mu_s {SIRES};
param mu_d {DAMS};
param A {CANDIDATES, CANDIDATES};
param N integer > 0;
param theta_p >= 0;                      # parental half-coancestry bound
param c_bar_o;                            # offspring relationship bound (may be negative)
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

subject to Offspring_Coancestry:
    (1 / N) * sum {i in SIRES, j in DAMS} A[i,j] * x[i,j] <= c_bar_o;

subject to Parental_Coancestry:
    0.5 * sum {i in CANDIDATES, j in CANDIDATES} A[i,j] * w[i] * w[j] <= theta_p;
