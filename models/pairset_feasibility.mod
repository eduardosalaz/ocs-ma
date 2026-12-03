# =============================================================================
# Pair-set feasibility: transportation LP over an allowed sparse pair set
# =============================================================================
# Given fixed integer marginals (the F1-capped plan's mating counts) and
# the per-dam Pareto-preprocessed pair set, decide whether ANY mating
# plan with those marginals is supported on the sparse pairs. If this LP
# is infeasible, the F1-capped contribution vector w lies outside
# F3-sparse's feasible w-space, which explains a Gurobi best bound below
# F1-capped's gain at matched theta.
#
# x is continuous: the constraint matrix is a transportation (network)
# matrix, hence totally unimodular; with integer marginals the LP is
# feasible iff the integer program is, and basic solutions are integral.
# The objective min sum a_ij x_ij additionally yields the most negative
# realised offspring relationship achievable at these marginals within
# the sparse pair set.
# =============================================================================

set SIRES_SEL;
set DAMS_SEL;
set ALLOWED within {SIRES_SEL, DAMS_SEL};

param a {ALLOWED};
param n_sire {SIRES_SEL} integer >= 0;
param n_dam  {DAMS_SEL}  integer >= 0;

var x {ALLOWED} >= 0;

minimize Offspring_Sum:
    sum {(i,j) in ALLOWED} a[i,j] * x[i,j];

subject to Sire_Matings {i in SIRES_SEL}:
    sum {j in DAMS_SEL: (i,j) in ALLOWED} x[i,j] = n_sire[i];

subject to Dam_Matings {j in DAMS_SEL}:
    sum {i in SIRES_SEL: (i,j) in ALLOWED} x[i,j] = n_dam[j];
