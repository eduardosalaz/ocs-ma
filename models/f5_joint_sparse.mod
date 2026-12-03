# =============================================================================
# F5-sparse: F4 + operational constraints (MIQCQP)
# =============================================================================
# Adds the operational constraints from scoping note section 3.6 on top of
# F4-sparse (both coancestry constraints, preprocessed pair set):
#
#   1. Minimum use threshold (semi-continuous):
#        if sire i is used at all, it gets at least min_use_s matings;
#        analogously for dams.
#      Modeled via binary indicators y_s, y_d and if-then-else implications.
#
#   2. Maximum number of selected parents:
#        sum_i y_s[i] <= max_sires
#        sum_j y_d[j] <= max_dams
#
# Skipped from scoping note 3.6 because QTLMAS2010 lacks the necessary
# designations:
#   - Multiple relationship matrices (native vs migrant)
#   - Rare lineage representation
# Both are trivial linear additions when the data is available.
#
# AMPL MP handles indicator constraints natively for Gurobi/CPLEX/Xpress
# without manual big-M reformulation.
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

# Operational
param min_use_s integer >= 0;       # min matings if sire used (0 disables)
param min_use_d integer >= 0;       # min matings if dam used  (0 disables)
param max_sires integer >= 1;       # max number of selected sires
param max_dams integer >= 1;        # max number of selected dams

var x {(i,j) in PAIRS} integer >= 0;
var w {CANDIDATES} >= 0;
var y_s {SIRES} binary;             # 1 if sire i is used
var y_d {DAMS} binary;              # 1 if dam j is used

maximize Genetic_Gain:
    sum {(i,j) in PAIRS} ((mu_s[i] + mu_d[j]) / 2) * x[i,j];

subject to Total_Matings:
    sum {(i,j) in PAIRS} x[i,j] = N;

subject to Sire_Capacity {i in SIRES}:
    sum {j in DAMS_OF[i]} x[i,j] <= Cap_s[i];

subject to Dam_Capacity {j in DAMS}:
    sum {i in SIRES_OF[j]} x[i,j] <= Cap_d[j];

# Sire usage indicator: binds y_s to whether sum_j x_ij is positive
subject to Sire_Use {i in SIRES}:
    y_s[i] = 1 ==> sum {j in DAMS_OF[i]} x[i,j] >= min_use_s
              else sum {j in DAMS_OF[i]} x[i,j] = 0;

# Dam usage indicator
subject to Dam_Use {j in DAMS}:
    y_d[j] = 1 ==> sum {i in SIRES_OF[j]} x[i,j] >= min_use_d
              else sum {i in SIRES_OF[j]} x[i,j] = 0;

# Caps on number of selected parents
subject to Max_Sires:
    sum {i in SIRES} y_s[i] <= max_sires;

subject to Max_Dams:
    sum {j in DAMS} y_d[j] <= max_dams;

# Contribution linking and coancestry constraints (same as F4)
subject to W_Sire_Link {i in SIRES}:
    w[i] = (1 / (2 * N)) * sum {j in DAMS_OF[i]} x[i,j];

subject to W_Dam_Link {j in DAMS}:
    w[j] = (1 / (2 * N)) * sum {i in SIRES_OF[j]} x[i,j];

subject to Offspring_Coancestry:
    (1 / N) * sum {(i,j) in PAIRS} A[i,j] * x[i,j] <= c_bar_o;

subject to Parental_Coancestry:
    0.5 * sum {i in CANDIDATES, j in CANDIDATES} A[i,j] * w[i] * w[j] <= theta_p;
