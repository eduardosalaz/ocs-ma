# =============================================================================
# F3 free-axis isolation: integer transportation with fixed marginals
# =============================================================================
# Given F3-optimal contributions w*, fix the per-sire and per-dam mating
# counts to 2N w*_i and 2N w*_j respectively (the marginals F3 chose),
# and solve an integer transportation problem with three secondary
# objectives controlled by `obj_sign`:
#   obj_sign = -1   minimise sum a_ij x_ij  (Problem A: most negative ā)
#   obj_sign = +1   maximise sum a_ij x_ij  (Problem B: most positive ā)
#   obj_sign =  0   trivial (feasibility / first solution)
# By Proposition 1, all three solutions have identical F3 gain
# (= N μ' w*) since gain depends on x only through the marginals.
# This is a pure ILP -- the per-dam cap of 3 is implicit in n_dam[j]≤3.
# =============================================================================

set SIRES_SEL;
set DAMS_SEL;

param a {SIRES_SEL, DAMS_SEL};
param n_sire {SIRES_SEL} integer >= 0;
param n_dam  {DAMS_SEL}  integer >= 0;
param obj_sign default 0;

var x {SIRES_SEL, DAMS_SEL} integer >= 0;

maximize Free_Axis_Probe:
    obj_sign * sum {i in SIRES_SEL, j in DAMS_SEL} a[i,j] * x[i,j];

subject to Sire_Matings {i in SIRES_SEL}:
    sum {j in DAMS_SEL} x[i,j] = n_sire[i];

subject to Dam_Matings {j in DAMS_SEL}:
    sum {i in SIRES_SEL} x[i,j] = n_dam[j];
