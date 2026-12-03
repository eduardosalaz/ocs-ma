# =============================================================================
# F1 Stage 2: Mate Allocation Given Fixed OCS Contributions (MIP)
# =============================================================================
# Given optimal contributions w* from Stage 1 (rounded to integer matings),
# assign specific sire-dam pairs to minimize expected offspring inbreeding.
#
#   min  sum_{i,j} a_ij * x_ij   (minimize offspring coancestry)
#   s.t. sum_j x_ij = n_i^s      (sire i contributes target matings)
#        sum_i x_ij = n_j^d      (dam j contributes target matings)
#        x_ij integer >= 0
#
# Problem class: Pure MIP (ILP)
# Requires: Any MIP solver (HiGHS, Gurobi, CPLEX, etc.)
# =============================================================================

set SIRES_SEL;                              # selected sires (w* > 0)
set DAMS_SEL;                               # selected dams  (w* > 0)

param a {SIRES_SEL, DAMS_SEL};              # relationship between sire i, dam j
param n_sire {SIRES_SEL} integer >= 0;      # target matings for each sire
param n_dam {DAMS_SEL} integer >= 0;        # target matings for each dam

var x {SIRES_SEL, DAMS_SEL} integer >= 0;   # matings between sire i and dam j

minimize Offspring_Coancestry:
    sum {i in SIRES_SEL, j in DAMS_SEL} a[i,j] * x[i,j];

# Each selected sire contributes exactly its target number of matings
subject to Sire_Matings {i in SIRES_SEL}:
    sum {j in DAMS_SEL} x[i,j] = n_sire[i];

# Each selected dam contributes exactly its target number of matings
subject to Dam_Matings {j in DAMS_SEL}:
    sum {i in SIRES_SEL} x[i,j] = n_dam[j];
