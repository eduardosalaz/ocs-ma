# =============================================================================
# F2: Joint Optimal Contribution Selection + Mate Allocation (MIP)
# =============================================================================
# When specific sire-dam pairs are decided, expected offspring inbreeding is
# linear in the mating plan x_ij, so this formulation needs no quadratic
# constraint (the parental quadratic w'Aw of classical OCS is a different
# metric, the group coancestry of the gene pool).
#
#   max  sum_{i,j} ((mu_i + mu_j)/2) * x_ij     (expected genetic merit)
#   s.t. (1/N) sum_{i,j} a_ij * x_ij <= c_bar   (offspring coancestry)
#        sum_{i,j} x_ij = N                       (total matings)
#        sum_j x_ij <= C_i  for sires             (sire capacity)
#        sum_i x_ij <= K_j  for dams              (dam capacity)
#        x_ij integer >= 0
#
# Problem class: Pure MIP (ILP)
# Requires: Any MIP solver (HiGHS, Gurobi, CPLEX, etc.)
# =============================================================================

set SIRES;
set DAMS;

param mu_s {SIRES};                         # EBV for sires
param mu_d {DAMS};                          # EBV for dams
param a {SIRES, DAMS};                      # relationship coeff between sire i, dam j
param N integer > 0;                        # total number of matings
param c_bar;                                # max allowable offspring relationship (may be negative)
param Cap_s {SIRES} integer > 0;            # sire capacity (max matings)
param Cap_d {DAMS} integer > 0;             # dam capacity (max matings)

var x {SIRES, DAMS} integer >= 0;           # matings between sire i and dam j

maximize Genetic_Gain:
    sum {i in SIRES, j in DAMS} ((mu_s[i] + mu_d[j]) / 2) * x[i,j];

# Linear offspring coancestry constraint
subject to Offspring_Coancestry:
    (1/N) * sum {i in SIRES, j in DAMS} a[i,j] * x[i,j] <= c_bar;

# Total matings
subject to Total_Matings:
    sum {i in SIRES, j in DAMS} x[i,j] = N;

# Sire capacity
subject to Sire_Capacity {i in SIRES}:
    sum {j in DAMS} x[i,j] <= Cap_s[i];

# Dam capacity
subject to Dam_Capacity {j in DAMS}:
    sum {i in SIRES} x[i,j] <= Cap_d[j];
