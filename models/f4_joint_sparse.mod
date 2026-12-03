# =============================================================================
# F4-sparse: F4 (both constraints) over a sparse subset of pairs (MIQCQP)
# =============================================================================
# F3-sparse + the linear offspring-coancestry constraint from F2:
#
#   max  sum_{(i,j) in PAIRS} ((mu_s[i] + mu_d[j]) / 2) * x[i,j]
#   s.t. (1/N) sum_{(i,j) in PAIRS} A[i,j] x[i,j] <= c_bar_o     (linear)
#        0.5 w' A w <= theta_p                                    (quadratic)
#        x integer >= 0,  w >= 0,  caps + linking + total
# =============================================================================

set SIRES;
set DAMS;
set PAIRS within {SIRES, DAMS};
set CANDIDATES = SIRES union DAMS;

set DAMS_OF {i in SIRES} := {j in DAMS: (i,j) in PAIRS};
set SIRES_OF {j in DAMS} := {i in SIRES: (i,j) in PAIRS};

param mu_s {SIRES};
param mu_d {DAMS};
param A {CANDIDATES, CANDIDATES};
param N integer > 0;
param theta_p >= 0;
param c_bar_o;
param Cap_s {SIRES} integer > 0;
param Cap_d {DAMS} integer > 0;

var x {(i,j) in PAIRS} integer >= 0;
var w {CANDIDATES} >= 0;

maximize Genetic_Gain:
    sum {(i,j) in PAIRS} ((mu_s[i] + mu_d[j]) / 2) * x[i,j];

subject to Total_Matings:
    sum {(i,j) in PAIRS} x[i,j] = N;

subject to Sire_Capacity {i in SIRES}:
    sum {j in DAMS_OF[i]} x[i,j] <= Cap_s[i];

subject to Dam_Capacity {j in DAMS}:
    sum {i in SIRES_OF[j]} x[i,j] <= Cap_d[j];

subject to W_Sire_Link {i in SIRES}:
    w[i] = (1 / (2 * N)) * sum {j in DAMS_OF[i]} x[i,j];

subject to W_Dam_Link {j in DAMS}:
    w[j] = (1 / (2 * N)) * sum {i in SIRES_OF[j]} x[i,j];

subject to Offspring_Coancestry:
    (1 / N) * sum {(i,j) in PAIRS} A[i,j] * x[i,j] <= c_bar_o;

subject to Parental_Coancestry:
    0.5 * sum {i in CANDIDATES, j in CANDIDATES} A[i,j] * w[i] * w[j] <= theta_p;
