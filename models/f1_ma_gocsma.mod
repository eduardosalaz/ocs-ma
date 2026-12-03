# =============================================================================
# F1 Stage 2 (GOCSMA flavor): OC-weighted mate allocation
# =============================================================================
# Reproduces GOCSMA (Waldmann 2025, GOCSMAQTLMAS.jl) MA stage:
#
#   min  sum_{i,j} c_d[i] * H[i,j] * c_s[j] * M[i,j]   (OC-weighted coancestry)
#   s.t. sum_j M[i,j] <= kappa_d  for each dam i        (per-dam mating cap)
#        0 <= M[i,j] <= M_cap                            (M_cap=1 binary, 3 integer)
#        M integer
#
# Notes:
#   - GOCSMA's "binary" variant uses M_cap=1, "integer" variant uses M_cap=3.
#   - GOCSMA also includes sum_i M[i,j] >= kappa_s with kappa_s=0, which is
#     trivially satisfied, omitted here.
#   - No fixed total-matings constraint; the optimizer chooses how many pairs
#     get matched. Many H values are negative for unrelated/distant pairs, so
#     M will be set to its upper bound on those.
# =============================================================================

set DAMS_SEL;
set SIRES_SEL;

param H {DAMS_SEL, SIRES_SEL};                 # G submatrix indexed [dam, sire]
param c_d {DAMS_SEL};                          # OC contributions for dams
param c_s {SIRES_SEL};                         # OC contributions for sires
param kappa_d integer >= 1;                    # max matings per dam (=3 in GOCSMA)
param M_cap integer >= 1;                      # 1 = binary regime, 3 = integer regime

var M {DAMS_SEL, SIRES_SEL} integer >= 0, <= M_cap;

minimize OC_Weighted_Coancestry:
    sum {i in DAMS_SEL, j in SIRES_SEL} c_d[i] * H[i,j] * c_s[j] * M[i,j];

subject to Dam_Cap {i in DAMS_SEL}:
    sum {j in SIRES_SEL} M[i,j] <= kappa_d;
