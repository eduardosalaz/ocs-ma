# =============================================================================
# F3-SOCP: F3 reformulated via Cholesky factorization (joint OCS + MA, MIQCQP)
# =============================================================================
# Algebra: since G is PSD, write G = L L^T (Cholesky). Then
#     w' G w = w' L L^T w = ||L^T w||_2^2.
# Defining u = L^T w (linear linking), the parental constraint
#     0.5 * w' G w <= theta
# becomes the diagonal-Q (sum-of-squares / second-order cone) constraint
#     sum_k u_k^2 <= 2 * theta.
#
# Gurobi recognizes this as a rotated SOC, uses cone-specialized algorithms,
# and the LP/QP relaxation in B&B updates more cheaply than F3's dense Q.
#
# Parameter convention: store Lt = L^T (upper triangular). Then for each k,
#     u[k] = sum_i Lt[k,i] * w[i] = (Lt w)[k] = (L^T w)[k].
# =============================================================================

set SIRES;
set DAMS;
set CANDIDATES = SIRES union DAMS;

param mu_s {SIRES};
param mu_d {DAMS};
param Lt {CANDIDATES, CANDIDATES};      # upper triangular: G = Lt' Lt
param N integer > 0;
param theta >= 0;
param Cap_s {SIRES} integer > 0;
param Cap_d {DAMS} integer > 0;

var x {SIRES, DAMS} integer >= 0;
var w {CANDIDATES} >= 0;
var u {CANDIDATES};                       # u = L^T w  (free; signed)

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

subject to U_Linking {k in CANDIDATES}:
    u[k] = sum {i in CANDIDATES} Lt[k,i] * w[i];

subject to Parental_SOC:
    sum {k in CANDIDATES} u[k]^2 <= 2 * theta;
