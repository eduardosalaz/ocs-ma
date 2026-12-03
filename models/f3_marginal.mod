# =============================================================================
# F3 in marginal space: integer optimum contribution selection
# =============================================================================
# By Proposition 1, the objective and the parental constraint of F3 depend on
# the mating plan x only through its marginals. Over the full pair set every
# pair of integer marginal vectors with equal totals is realised by some
# non-negative integer x (transportation fill), so dense F3 is equivalent to
#
#   max  (1/2) sum_k mu_k n_k                       (= N mu'w, w = n / (2N))
#   s.t. sum_{i in SIRES} n_i = N,  sum_{j in DAMS} n_j = N
#        n' A n <= 8 N^2 theta                      (= 0.5 w'Aw <= theta)
#        0 <= n_i <= Cap_s,  0 <= n_j <= Cap_d,     n integer
#
# with n_k the number of matings of candidate k. The mating plan is recovered
# afterwards by any transportation problem with these marginals (f1_ma.mod,
# which also applies the F3-LEX tiebreaker).
#
# Problem class: convex MIQCQP with |SIRES| + |DAMS| integer variables.
# Requires: Gurobi, CPLEX or Xpress.
# =============================================================================

set SIRES;
set DAMS;
set CANDIDATES = SIRES union DAMS;

param mu {CANDIDATES};
param A {CANDIDATES, CANDIDATES};
param N integer > 0;
param theta >= 0;
param Cap_s integer > 0;
param Cap_d integer > 0;

var n {k in CANDIDATES} integer >= 0;

maximize Genetic_Gain:
    0.5 * sum {k in CANDIDATES} mu[k] * n[k];

subject to Sire_Total:
    sum {i in SIRES} n[i] = N;

subject to Dam_Total:
    sum {j in DAMS} n[j] = N;

subject to Sire_Capacity {i in SIRES}:
    n[i] <= Cap_s;

subject to Dam_Capacity {j in DAMS}:
    n[j] <= Cap_d;

subject to Parental_Coancestry:
    sum {i in CANDIDATES, j in CANDIDATES} A[i,j] * n[i] * n[j] <= 8 * N * N * theta;
