# Mathematical Models: Joint OCS + Mate Allocation

Canonical mathematical reference for all formulations and improvements
in the study. The `.mod` files in `models/` implement these definitions
verbatim; `experiments.md` and the manuscript (`ocs_ma_paper/`) cite back
here. Empirical statements in this file were brought in line with the
manuscript on 2026-11-10; where the two differ, the manuscript governs.

---

## 1. Notation and setup

### 1.1 Sets and indices

| Symbol | Meaning |
|---|---|
| $S$ | Set of candidate sires (males), $|S| = n_S$ |
| $D$ | Set of candidate dams (females), $|D| = n_D$ |
| $C = S \cup D$ | All candidates, $|C| = n = n_S + n_D$, disjoint union |
| $i \in S$ | Index over sires |
| $j \in D$ | Index over dams |
| $k \in C$ | Index over all candidates |
| $\mathcal{P} \subseteq S \times D$ | Pair set (full Cartesian or preprocessed subset) |

### 1.2 Decision variables

| Symbol | Domain | Meaning |
|---|---|---|
| $x_{ij}$ | $\mathbb{Z}_{\ge 0}$ | Number of matings between sire $i$ and dam $j$ |
| $w_i$ | $\mathbb{R}_{\ge 0}$ | Genetic contribution of candidate $i$ to next generation |
| $y_i^s, y_j^d$ | $\{0,1\}$ | Use indicators (F5 only): 1 if candidate is used |
| $u_k$ | $\mathbb{R}$ | SOCP auxiliary (signed): $u = L^\top w$ where $G = LL^\top$ |
| $c_i$ | $\mathbb{R}_{\ge 0}$ | Continuous OCS contributions in F1 stage 1 (analogue of $w$) |

### 1.3 Parameters

| Symbol | Meaning |
|---|---|
| $\boldsymbol{\mu} \in \mathbb{R}^n$ | True (or estimated) breeding values per candidate |
| $\mathbf{G} \in \mathbb{R}^{n \times n}$ | Genomic relationship matrix (PSD, VanRaden 1) |
| $a_{ij} := G_{ij}$ | Sire-dam relationship coefficient |
| $N$ | Total number of matings (offspring count for the next generation) |
| $\mathrm{Cap}_s[i]$ | Maximum matings for sire $i$ (default $\infty \equiv N$) |
| $\mathrm{Cap}_d[j] = \kappa_d$ | Maximum matings for dam $j$ (default 3) |
| $\theta$, $\theta_p$ | Half-coancestry bound (parental, OCS-style) |
| $\bar{c}_o$ | Bound on offspring relationship $a$ (linear-MIP-style) |
| $\rho$ | Selection threshold for sub-numerical contributions ($10^{-4}$ in GOCSMA) |
| $\underline{n}_s, \underline{n}_d$ | F5 minimum-use thresholds (semi-continuous) |
| $P_s, P_d$ | F5 max selected parents |

### 1.4 Common objective (all joint formulations F2-F5)

$$
\boxed{\;\max_{x} \; \sum_{(i,j) \in \mathcal{P}} \frac{\mu_i + \mu_j}{2}\, x_{ij}\;}
$$

This is expected total offspring TBV: each mating $(i,j)$ produces an
offspring of expected breeding value $\tfrac12(\mu_i + \mu_j)$, and there
are $x_{ij}$ such offspring.

### 1.5 Common constraints (all joint formulations F2-F5)

$$
\sum_{(i,j) \in \mathcal{P}} x_{ij} = N \qquad \text{(total matings)}
$$

$$
\sum_{j: (i,j) \in \mathcal{P}} x_{ij} \le \mathrm{Cap}_s[i] \quad \forall\, i \in S
\qquad \text{(per-sire cap)}
$$

$$
\sum_{i: (i,j) \in \mathcal{P}} x_{ij} \le \mathrm{Cap}_d[j] \quad \forall\, j \in D
\qquad \text{(per-dam cap)}
$$

$$
x_{ij} \in \mathbb{Z}_{\ge 0} \quad \forall\, (i,j) \in \mathcal{P}.
$$

---

## 2. Genomic relationship matrix (VanRaden 1)

Let $X \in \{0,1,2\}^{n \times m}$ be the allele-dosage matrix
($n$ individuals, $m$ SNPs) and $\mathbf{p} \in \mathbb{R}^m$ the vector
of allele-1 frequencies, $p_k = (1/2n)\sum_i X_{ik}$.

Centered dosage matrix:

$$
Z_{ik} = X_{ik} - 2 p_k \quad \Leftrightarrow \quad \mathbf{Z} = \mathbf{X} - 2 \mathbf{p}^\top
$$

**Genomic relationship matrix** (VanRaden 2008, formulation 1):

$$
\boxed{\;\mathbf{G} = \frac{\mathbf{Z}\,\mathbf{Z}^\top}{2 \sum_{k=1}^{m} p_k(1-p_k)}\;}
$$

$\mathbf{G}$ is symmetric and PSD by construction (it is a Gram matrix
divided by a positive scalar). Diagonal $G_{ii} \approx 1 + F_i$ where
$F_i$ is the inbreeding coefficient of individual $i$. Off-diagonal
$G_{ij}$ is approximately twice the kinship coefficient between $i$
and $j$ (i.e., the additive genetic relationship).

For QTLMAS2010 with $n = 3{,}226$, $m = 9{,}723$, the denominator is
$2\sum p(1-p) = 3741.36$.

---

## 3. The linearization observation

This section motivates F2.

### 3.1 Group coancestry (gives F1's quadratic form)

The bilinear form of classical OCS (Meuwissen 1997),

$$
\tfrac{1}{2}\, \mathbf{c}^\top \mathbf{G}\, \mathbf{c},
$$

is the group coancestry of the selected parents: the expected
relationship of two gametes drawn at random, with replacement, from the
contribution-weighted parent pool. It averages over self-pairs and
within-sex pairs as well as sire-dam pairs, so it is a diversity metric
of the next generation's gene pool, not the expected relationship of an
offspring's two parents. It is quadratic in $\mathbf{c}$ because
mate identity does not enter it.

### 3.2 Decided-mating realization (gives F2's linear form)

Now suppose mate allocations $x_{ij}$ are decided. The offspring
between sire $i$ and dam $j$ has expected inbreeding (= parental
kinship) equal to $\tfrac{1}{2}\,G_{ij}$. Total expected inbreeding
summed over all $N$ offspring:

$$
\sum_{ij} \tfrac{1}{2}\, G_{ij}\, x_{ij}
$$

**Average offspring inbreeding per offspring**:

$$
\bar{F}_{\text{offspring}} = \frac{1}{2N} \sum_{(i,j) \in \mathcal{P}} G_{ij}\, x_{ij}
$$

**Average offspring relationship** (the metric we plot in Pareto frontiers):

$$
\boxed{\;\bar{a}_{\text{offspring}} = \frac{1}{N} \sum_{(i,j) \in \mathcal{P}} G_{ij}\, x_{ij} = 2\,\bar{F}_{\text{offspring}}\;}
$$

Both are linear in $\mathbf{x}$.

### 3.3 Two distinct metrics

Once specific sire-dam pairs are chosen, offspring inbreeding needs no
average over the gene pool: the linear form
$\frac{1}{N}\sum G_{ij}\,x_{ij}$ evaluates it exactly for any decided
plan. This is why F2 is a pure MIP.

The parental and offspring metrics are different quantities, not two
estimates of one. Write $\mathbf{w} = (\mathbf{w}_s, \mathbf{w}_d)$ with
$\mathbf{1}^\top\mathbf{w}_s = \mathbf{1}^\top\mathbf{w}_d = \tfrac12$
and partition $\mathbf{G}$ into its sire-sire, sire-dam and dam-dam
blocks. Then

$$
\tfrac{1}{2}\mathbf{w}^\top\mathbf{G}\mathbf{w}
= \tfrac{1}{2}\mathbf{w}_s^\top\mathbf{G}_{ss}\mathbf{w}_s
+ \mathbf{w}_s^\top\mathbf{G}_{sd}\mathbf{w}_d
+ \tfrac{1}{2}\mathbf{w}_d^\top\mathbf{G}_{dd}\mathbf{w}_d,
$$

whereas under random mating stratified by sex (sire $i$ drawn with
probability $2w_i$, dam $j$ independently with probability $2w_j$) the
expected relationship of a mated pair is
$\mathbb{E}[G_{ij}] = 4\,\mathbf{w}_s^\top\mathbf{G}_{sd}\mathbf{w}_d$.
The two share the cross-sex term and nothing else: the parental metric
also carries the within-sire and within-dam blocks, self-relationships
included, and no mating plan makes the two equal in general. (An earlier
version of this section stated that they agree under random mating; that
was wrong and is corrected here and in Section 2.3 of the manuscript.)

---

## 4. Coancestry conventions

Two conventions appear in the breeding literature:

| Convention | Formula | Range |
|---|---|---|
| Half-coancestry / kinship $f_{ij}$ | $G_{ij}/2$ | $[0, 1]$ for related, $\in \mathbb{R}$ for VanRaden-1 centered |
| Full relationship $a_{ij}$ | $G_{ij}$ | $\in \mathbb{R}$ |

Inbreeding of an offspring with parents $i, j$:
$F_{\text{offspring}}(i,j) = f_{ij} = a_{ij}/2 = G_{ij}/2$.

We use the half-coancestry convention for the parental constraint
(matches Meuwissen 1997 and GOCSMA 2025):

$$
\tfrac{1}{2}\, \mathbf{w}^\top \mathbf{G}\, \mathbf{w} \le \theta_p
$$

We use the full-relationship convention for the offspring linear
constraint, since average pair relationship $\bar{a}$ is the natural
metric on the Pareto frontier:

$$
\frac{1}{N}\sum G_{ij}\, x_{ij} \le \bar{c}_o
$$

The two operate at different scales and **must not be compared at equal
bound values across formulations**. The Pareto frontier (gain vs.
realized $\bar{a}_{\text{offspring}}$) is the only valid comparison axis.

The stage-1 model `models/f1_ocs.mod` (and `f1_ocs_capped.mod`) keeps the older $\mathbf{w}^\top\mathbf{A}\,\mathbf{w} \le \bar{c}$
form (unscaled). To run it in the half-coancestry convention with bound
$\theta$, pass $\bar{c} = 2\theta$.

---

## 5. F1: Classical sequential

**Stage 1: continuous OCS QCQP (Meuwissen 1997).**

$$
\begin{aligned}
\max_{\mathbf{c}} \quad & \boldsymbol{\mu}^\top \mathbf{c} \\
\text{s.t.} \quad & \tfrac{1}{2}\, \mathbf{c}^\top \mathbf{G}\, \mathbf{c} \le \theta \\
& \sum_{i \in S} c_i = \tfrac{1}{2} \\
& \sum_{j \in D} c_j = \tfrac{1}{2} \\
& c_i \ge 0 \quad \forall\, i \in C.
\end{aligned}
$$

Convex QCQP. Solved by Gurobi/CPLEX/COPT/Mosek/Xpress.

**Post-Stage-1 thresholding (GOCSMA convention):**

For $\rho = 10^{-4}$, set $c_i \leftarrow 0$ if $c_i \le \rho$, then
renormalize each sex to sum $\tfrac{1}{2}$. Necessary because barrier-style
solvers do not produce exact zeros. The selected set is
$\{i: c_i > \rho\}$.

**Largest-residual integer rounding** (for F1-clean stage 2):

Given target total $N$ and contributions $\{c_i\}_{i \in S_{\text{sel}}}$,
let $r_i = 2 N c_i$ (a real number).

1. $n_i^s := \lfloor r_i \rfloor$ for each sire.
2. Distribute deficit $N - \sum_i n_i^s$ to the sires with the largest
   fractional residuals $r_i - \lfloor r_i \rfloor$.

Same procedure for dams. Sums match exactly: $\sum_i n_i^s = \sum_j n_j^d = N$.

**Stage 2A: F1-clean (pure ILP):**

$$
\begin{aligned}
\min_{x} \quad & \sum_{i \in S_{\text{sel}}} \sum_{j \in D_{\text{sel}}} a_{ij}\, x_{ij} \\
\text{s.t.} \quad & \sum_{j} x_{ij} = n_i^s \quad \forall\, i \in S_{\text{sel}} \\
& \sum_{i} x_{ij} = n_j^d \quad \forall\, j \in D_{\text{sel}} \\
& x_{ij} \in \mathbb{Z}_{\ge 0}.
\end{aligned}
$$

Pure MIP. Solved by HiGHS or any LP/MIP solver.

**Stage 2B: F1-GOCSMA (Waldmann 2025).**

Define $H_{ji} := G_{j,i}$ for selected dams $j$ and sires $i$. Let
$\boldsymbol{c}_d, \boldsymbol{c}_s$ be the OCS contributions of selected dams and sires.

$$
\begin{aligned}
\min_{M} \quad & \sum_{i,j} c_d[j]\, H_{ji}\, c_s[i]\, M_{ji} \\
\text{s.t.} \quad & \sum_i M_{ji} \le \kappa_d \quad \forall\, j \in D_{\text{sel}} \\
& M_{ji} \in \{0, 1, \ldots, M_{\text{cap}}\}.
\end{aligned}
$$

$M_{\text{cap}} = 1$ (binary) or $M_{\text{cap}} = 3$ (integer). No
fixed total, the optimizer picks how many matings to use. No per-sire
constraint (GOCSMA's $\kappa_s = 0$ is trivially satisfied by $M \ge 0$).

Pure MIP. Solved by HiGHS / SCIP / Gurobi.

**Stage 1C + 2C: F1-capped (added 2026-08-12).**

Neither stage above sees the per-dam capacity that the joint
formulations enforce: stage 1 is capacity-blind and largest-residual
rounding can assign a dam any number of matings. F1-capped closes the
gap with two changes (`models/f1_ocs_capped.mod`,
`scripts/leakage/run_f1_capped_sweep.py`). Stage 1 adds box constraints

$$
c_j \le \frac{\mathrm{Cap}_d}{2N} \quad \forall\, j \in D,
\qquad
c_i \le \frac{\mathrm{Cap}_s}{2N} \quad \forall\, i \in S,
$$

and the dam-side rounding is made cap-respecting: entries are floored
and clipped at $\mathrm{Cap}_d$, and the deficit is distributed by
largest fractional residual among entries strictly below the cap.
Stage 2 is the F1-clean ILP unchanged. The plan satisfies
$\mathrm{Cap}_d$ by construction and its realised parental coancestry
sits within rounding distance of $\theta$. This is the pipeline variant
used in every capacity-matched comparison; uncapped F1-clean violates
$\mathrm{Cap}_d = 3$ in all 18 cells of the study's sweep.

---

## 6. F2: Joint linear MIP

Replace the parental quadratic constraint with the linear offspring
constraint derived in Section 3.2:

$$
\begin{aligned}
\max_{x} \quad & \sum_{(i,j) \in \mathcal{P}} \frac{\mu_i + \mu_j}{2}\, x_{ij} \\
\text{s.t.} \quad & \frac{1}{N} \sum_{(i,j) \in \mathcal{P}} a_{ij}\, x_{ij} \le \bar{c}_o
   \qquad \text{(linear offspring coancestry)} \\
& \sum_{(i,j)} x_{ij} = N \\
& \sum_j x_{ij} \le \mathrm{Cap}_s[i] \quad \forall\, i \in S \\
& \sum_i x_{ij} \le \mathrm{Cap}_d[j] \quad \forall\, j \in D \\
& x_{ij} \in \mathbb{Z}_{\ge 0}.
\end{aligned}
$$

**Problem class: pure MIP.** Solvable by HiGHS, Gurobi, CPLEX, etc.

**Why no contributions $\mathbf{w}$ appear.** In F2, contributions are
fully determined by $\mathbf{x}$ via $w_i = \frac{1}{2N}\sum_j x_{ij}$.
Since no constraint references $\mathbf{w}$, the linking is unnecessary.

---

## 7. F3: Joint MIQCQP with parental quadratic

Restore the classical parental constraint, but with $\mathbf{w}$ defined
as a linear function of integer $\mathbf{x}$:

$$
\begin{aligned}
\max_{x, w} \quad & \sum_{(i,j) \in \mathcal{P}} \frac{\mu_i + \mu_j}{2}\, x_{ij} \\
\text{s.t.} \quad & \tfrac{1}{2}\, \mathbf{w}^\top \mathbf{G}\, \mathbf{w} \le \theta_p
   \qquad \text{(parental half-coancestry)} \\
& w_i = \frac{1}{2N} \sum_{j: (i,j) \in \mathcal{P}} x_{ij} \quad \forall\, i \in S \\
& w_j = \frac{1}{2N} \sum_{i: (i,j) \in \mathcal{P}} x_{ij} \quad \forall\, j \in D \\
& \sum_{(i,j)} x_{ij} = N, \quad \sum_j x_{ij} \le \mathrm{Cap}_s[i], \quad \sum_i x_{ij} \le \mathrm{Cap}_d[j] \\
& x_{ij} \in \mathbb{Z}_{\ge 0}, \quad w_k \ge 0.
\end{aligned}
$$

**Why $w_i = (1/(2N))\sum_j x_{ij}$.** Each offspring inherits half its
genome from each parent; total parental "slots" in $N$ offspring is $2N$.
Sire $i$ supplies $\sum_j x_{ij}$ of those slots, so its contribution
fraction is $w_i^{\text{sire}} = (\sum_j x_{ij})/(2N)$. Sum over sires:
$\sum_{i \in S} w_i = (1/(2N)) \cdot N = \tfrac{1}{2}$. Same for dams.

**Problem class: convex MIQCQP** ($\mathbf{G}$ is PSD). Solvable by
Gurobi, CPLEX, Xpress.

### 7.1 Proposition: F3 factors through $\mathbf{w}$

**Claim.** The F3 objective and the parental constraint depend on
$\mathbf{x}$ only through the contribution vector $\mathbf{w}$.
Consequently, given any F3-optimum $(\mathbf{w}^*, \mathbf{x}^*)$,
every integer transportation matrix $\mathbf{x}' \in \mathbb{Z}_{\ge 0}^{|\mathcal{P}|}$
that satisfies

$$
\sum_{j: (i,j) \in \mathcal{P}} x'_{ij} = 2N\, w^*_i \quad \forall i \in S,
\qquad
\sum_{i: (i,j) \in \mathcal{P}} x'_{ij} = 2N\, w^*_j \quad \forall j \in D,
$$

the per-dam cap, and (when active) the per-sire cap, is also
F3-optimal.

**Proof.** Rewrite the objective:

$$
\sum_{(i,j) \in \mathcal{P}} \frac{\mu_i + \mu_j}{2}\, x_{ij}
= \tfrac{1}{2}\sum_{i \in S} \mu_i \sum_{j} x_{ij}
+ \tfrac{1}{2}\sum_{j \in D} \mu_j \sum_{i} x_{ij}
= N\, \boldsymbol{\mu}^\top \mathbf{w},
$$

using the linking constraints $\sum_j x_{ij} = 2N w_i$ and
$\sum_i x_{ij} = 2N w_j$. Hence the objective depends only on
$\mathbf{w}$. The parental constraint $\tfrac{1}{2}\mathbf{w}^\top
\mathbf{G}\,\mathbf{w} \le \theta_p$ also depends only on $\mathbf{w}$.
The total-matings equality $\sum_{ij} x_{ij} = N$ is implied by
$\sum_{i \in S} w_i = \sum_{j \in D} w_j = \tfrac{1}{2}$, which the
linking constraints enforce. The remaining structural constraints on
$\mathbf{x}$ (per-dam cap, per-sire cap, integrality) are exactly
those listed in the proposition. $\blacksquare$

### 7.2 Consequences

1. **Free offspring axis.** The realized
   $\bar{a}_{\text{offspring}} = (1/N)\sum G_{ij} x_{ij}$ varies across
   the integer transportation polytope with marginals $2N\mathbf{w}^*$.
   F3 has a large but finite family of equal-gain integer optima (the
   integer points of that polytope) differing only in offspring
   inbreeding; the continuous relaxation has a continuum of them. The empirical observation (dense vs sparse vs
   SOCP F3 producing $\bar{a}_{\text{offspring}}$ values from $-0.111$
   to $+0.008$ at $\theta_p = 0.01$ on QTLMAS2010) is exhibiting these
   alternate optima. F4 closes the freedom.

   Direct demonstration (`run_f3_isolation.py`, added 2026-05-03):
   fix $\mathbf{w}^*$ from F3-sparse and solve three integer
   transportation ILPs with marginals $2N\mathbf{w}^*$ and (A) min,
   (B) max, (C) trivial objective on $\sum G_{ij} x_{ij}$. Gain
   identical to 10 decimals across A/B/C ($13.9761844997$); realised
   $\bar{a}$ ranges from $-0.128$ (A) through $+0.007$ (C) to $+0.234$
   (B), a free-axis width of $0.362$ at this single $\mathbf{w}^*$,
   broader than the entire spread of the three F3 solver variants.
   Confirms the proposition's specific mechanism (same $\mathbf{w}^*$,
   different $\mathbf{x}^*$) rather than the weaker "consistent with"
   reading.

2. **F3-LEX as natural tiebreaker.** Augment F3 with a lexicographic
   secondary objective $\min \sum a_{ij} x_{ij}$. By the proposition,
   F3-LEX preserves F3 gain exactly. Operationally, F3-LEX given
   $(\mathbf{w}^*, \mathbf{x}^*)$ from F3 reduces to the pure-ILP
   transportation problem of F1 stage 2 (`f1_ma.mod`) with marginals
   $n_i^s = 2N w_i^*$, $n_j^d = 2N w_j^*$. Empirical verification
   across 18 cells (3 populations × 6 $\theta_p$ values): F3-LEX gain
   matches F3 gain to 12+ significant figures, and pulls realised
   $\bar{a}_{\text{offspring}}$ to essentially the capped pipeline's
   value. In practice $\mathbf{w}^*$ is a MIP-gap-tolerant incumbent,
   so the lexicographic solve is exact given the first-stage solution,
   not given the first-stage problem.

3. **Audit instrument (replaces the retracted "F1-clean dominates F3"
   reading, 2026-08-14).** F3-gain is
   $N\boldsymbol{\mu}^\top\mathbf{w}$ restricted to integer-marginal
   $\mathbf{w}$ (each $w_i$ a multiple of $1/(2N)$), and the sequential
   pipeline's final integer plan lives on the same grid. Over the full
   pair set, a pipeline plan that satisfies F3's constraints is
   F3-feasible, so the pipeline can outperform F3 only if its plan
   leaves F3's feasible set. The uncapped F1-clean recipe lands 0.21-1.04
   TBV ahead of F3-sparse in all 18 sweep cells; the audit shows its
   plans violate $\mathrm{Cap}_d$ in every cell, so that margin is
   constraint leakage. With the pipeline capped and the comparison made
   at matched realised parental coancestry, F3-sparse ties it within
   solver tolerance on the 12 MoBPS cells and dense F3 is certified at or
   above it on the six QTLMAS2010 cells (surplus found at most 0.007 TBV,
   dual-bound ceiling 0.027 TBV). The continuous stage-1 optimum is an
   upper bound on both, not evidence for either.

---

## 8. F4: Both constraints

F3 plus the F2 offspring constraint:

$$
\begin{aligned}
\max_{x, w} \quad & \sum_{(i,j) \in \mathcal{P}} \frac{\mu_i + \mu_j}{2}\, x_{ij} \\
\text{s.t.} \quad & \tfrac{1}{2}\, \mathbf{w}^\top \mathbf{G}\, \mathbf{w} \le \theta_p \quad \text{(parental)} \\
& \frac{1}{N} \sum_{(i,j) \in \mathcal{P}} a_{ij}\, x_{ij} \le \bar{c}_o \quad \text{(offspring)} \\
& w_i = \frac{1}{2N} \sum_j x_{ij}, \quad w_j = \frac{1}{2N} \sum_i x_{ij} \\
& \sum_{(i,j)} x_{ij} = N, \quad \sum_j x_{ij} \le \mathrm{Cap}_s[i], \quad \sum_i x_{ij} \le \mathrm{Cap}_d[j] \\
& x \in \mathbb{Z}_{\ge 0}^{|\mathcal{P}|}, \quad w \in \mathbb{R}_{\ge 0}^n.
\end{aligned}
$$

**Problem class: convex MIQCQP.**

Tests whether the parental and offspring constraints are *complementary*
(both bind at the optimum and each captures information the other does
not) or *redundant* (one always dominates).

---

## 9. F5: Operational extensions

Built on F4 (or, conditionally, the best of F2-F4). Adds:

**Use indicators with semi-continuous lower bounds:**

$$
y_i^s = 1 \;\Longrightarrow\; \sum_{j: (i,j) \in \mathcal{P}} x_{ij} \ge \underline{n}_s
\qquad
y_i^s = 0 \;\Longrightarrow\; \sum_{j} x_{ij} = 0
\qquad \forall\, i \in S
$$

Same for dams with bound $\underline{n}_d$. AMPL's MP layer handles the
implication form natively for Gurobi/CPLEX/Xpress without manual big-M
reformulation.

**Caps on number of selected parents:**

$$
\sum_{i \in S} y_i^s \le P_s, \qquad \sum_{j \in D} y_j^d \le P_d.
$$

**Pending (require breed-specific data not in QTLMAS2010):**

- *Multiple relationship matrices:*
  $\frac{1}{N}\sum a_{ij}^{\text{native}}\,x_{ij} \le \bar{c}_{\text{native}}$
  and migrant-contribution bound $\sum w_i\, m_i \le \bar{m}$.
- *Rare-lineage representation:*
  $\sum_j x_{i^\star, j} \ge r$ for designated conservation sires.

Both are linear additions; trivial once the parameters are available.

---

## 10. Improvement 1: SOCP reformulation of the parental constraint

### 10.1 Algebra

Since $\mathbf{G}$ is PSD, factor

$$
\mathbf{G} = \mathbf{L}\mathbf{L}^\top
$$

where $\mathbf{L}$ is lower-triangular (Cholesky factor). Define

$$
\mathbf{u} := \mathbf{L}^\top \mathbf{w} \quad \in \mathbb{R}^n.
$$

Then

$$
\mathbf{w}^\top \mathbf{G}\, \mathbf{w}
= \mathbf{w}^\top \mathbf{L}\mathbf{L}^\top \mathbf{w}
= (\mathbf{L}^\top \mathbf{w})^\top (\mathbf{L}^\top \mathbf{w})
= \|\mathbf{u}\|_2^2.
$$

The parental constraint becomes:

$$
\boxed{\;\sum_{k \in C} u_k^2 \le 2 \theta_p\;}
$$

a rotated second-order cone with diagonal $\mathbf{Q}$ in the new
$\mathbf{u}$ variables.

### 10.2 Reformulated F3 (substitute for F3's parental constraint)

Add to the F3 model:

- $n$ new continuous variables $u_k$, free in sign.
- $n$ linear linking constraints
  $u_k = \sum_i (\mathbf{L}^\top)_{k,i}\, w_i = \sum_i L_{i,k}\, w_i$.
- Replace $\tfrac{1}{2}\,\mathbf{w}^\top\mathbf{G}\,\mathbf{w} \le \theta_p$
  with $\sum_k u_k^2 \le 2\theta_p$.

### 10.3 Numerical Cholesky

A VanRaden-1 matrix built from column-centred genotypes annihilates the
all-ones vector ($\mathbf{Z}^\top\mathbf{1} = \mathbf{0}$, hence
$\mathbf{G}\mathbf{1} = \mathbf{0}$), so $\mathbf{G}$ is PSD of rank at
most $n-1$ on every cohort, whatever the number of SNPs. The ridge is
therefore structurally required, not a precaution
(`scripts/analysis/check_g_definiteness.py`: smallest eigenvalue
$8 \times 10^{-14}$ on QTLMAS2010 and $-10^{-14}$ on both MoBPS cohorts,
where the unperturbed factorisation fails):

$$
\mathbf{L} = \mathrm{chol}(\mathbf{G} + \varepsilon\, \mathbf{I}), \quad \varepsilon = 10^{-6}.
$$

The factorisation $\mathbf{L}\mathbf{L}^\top = \mathbf{G} + \varepsilon\mathbf{I}$
is itself accurate to machine epsilon, but the *modelling* perturbation
is $\varepsilon$, six orders larger. The constraint actually imposed
is $\tfrac{1}{2}\mathbf{w}^\top(\mathbf{G} + \varepsilon\mathbf{I})\mathbf{w} \le \theta_p$,
which differs from the unperturbed $\tfrac{1}{2}\mathbf{w}^\top\mathbf{G}\mathbf{w} \le \theta_p$
by $|\mathbf{w}^\top\mathbf{L}\mathbf{L}^\top\mathbf{w} - \mathbf{w}^\top\mathbf{G}\mathbf{w}|
\le \varepsilon\|\mathbf{w}\|_2^2$. With $\|\mathbf{w}\|_2^2 \in [1/n, 1]$
and $\theta_p \approx 0.01$, the worst-case relative shrinkage of the
feasibility region is bounded by $\sim 10^{-4}$. At the solved
contribution vectors $\|\mathbf{w}\|_2^2 \approx 0.02$, so the realised
perturbation is $2 \times 10^{-8}$, two parts per million of $\theta_p$:
small enough not to affect any reported gain to four decimals, but not at
machine precision.

### 10.4 Why it can be faster

Gurobi recognizes diagonal-Q quadratic constraints as second-order
cones and applies cone-aware barrier algorithms. Branching nodes update
incrementally rather than recomputing the dense bilinear form. Yamashita,
Mullin & Safarina (2018) report 2-10× speedups on OCS-shaped problems.

The gain depends on the data: dense $\mathbf{G}$ (every entry nonzero,
as in QTLMAS2010) gives a dense $\mathbf{L}$, so the reformulated
problem has a similar memory footprint. The wins come from solver
internals, not data sparsity.

---

## 11. Improvement 2: Per-dam Pareto pair preprocessing

### 11.1 Definition

For each dam $j \in D$, sire $i$ is Pareto-frontier for $j$ if no
other sire $i' \ne i$ satisfies

$$
\mu_{i'} \ge \mu_i \;\;\text{AND}\;\; G_{i',j} \le G_{ij}
\quad\text{with at least one inequality strict.}
$$

Pairs $(i,j)$ where $i$ is non-frontier for $j$ are *dominated*. The
preprocessed pair set is

$$
\mathcal{P} = \{(i,j) \in S \times D : i \text{ is on dam } j\text{'s Pareto frontier}\}.
$$

### 11.2 Theorem (exact under unconstrained per-sire capacity, F2 only)

**Claim.** For F2 with $\mathrm{Cap}_s[i] = \infty$ for all sires, every
optimum $\mathbf{x}^*$ can be transformed into an optimum that uses
only frontier pairs without changing the objective.

**Proof.** Suppose $\mathbf{x}^*$ is optimal and $x^*_{ij} > 0$ for some
non-frontier pair $(i,j)$. By definition there exists a sire $i' \ne i$
with $\mu_{i'} \ge \mu_i$ and $G_{i',j} \le G_{ij}$, at least one strict.
Construct $\mathbf{x}'$ from $\mathbf{x}^*$:

$$
x'_{ij} = x^*_{ij} - 1, \quad x'_{i',j} = x^*_{i',j} + 1, \quad
x'_{kl} = x^*_{kl} \text{ otherwise.}
$$

Feasibility of $\mathbf{x}'$:

- *Total matings:* $\sum x'_{kl} = \sum x^*_{kl} = N$.
- *Sire $i$ cap:* $\sum_l x'_{il} = \sum_l x^*_{il} - 1$, still feasible.
- *Sire $i'$ cap:* $\sum_l x'_{i'l} = \sum_l x^*_{i'l} + 1 \le \mathrm{Cap}_s[i'] = \infty$.
- *Dam $j$ cap:* $\sum_k x'_{kj} = \sum_k x^*_{kj}$, unchanged.
- *Offspring coancestry:* $\sum a_{kl} x'_{kl} = \sum a_{kl} x^*_{kl} + (G_{i',j} - G_{ij}) \le \sum a_{kl} x^*_{kl}$.

Objective change:
$\sum \tfrac{\mu_k+\mu_l}{2} x'_{kl} - \sum \tfrac{\mu_k+\mu_l}{2} x^*_{kl}
= \tfrac{1}{2}(\mu_{i'} - \mu_i) \ge 0.$

So $\mathbf{x}'$ is feasible and at least as good.

**Termination.** The lexicographic pair $\bigl(\sum \tfrac{\mu_k+\mu_l}{2} x_{kl},\;
-\sum G_{kl} x_{kl}\bigr)$ strictly increases on every swap: the first
component when $\mu_{i'} > \mu_i$, the second when $\mu_{i'} = \mu_i$ but
$G_{i',j} < G_{ij}$ (Pareto dominance guarantees at least one strict
inequality). Since the integer transportation polytope is finite, the
lex value takes finitely many values and iteration terminates at an
optimum supported on $\mathcal{P}$. $\blacksquare$

### 11.3 What the theorem does *not* cover

The proof's swap argument requires the parental coancestry constraint
to be either absent (F2) or unaffected by the swap (which it is not
in F3/F4). Specifically, swapping one unit of $(i,j) \to (i',j)$ shifts

$$
\Delta w_i = -\frac{1}{2N}, \quad \Delta w_{i'} = +\frac{1}{2N}, \quad \Delta w_k = 0 \text{ otherwise.}
$$

The change in the parental form $\tfrac{1}{2}\mathbf{w}^\top\mathbf{G}\mathbf{w}$ is

$$
\Delta\!\left[\tfrac{1}{2} \mathbf{w}^\top \mathbf{G} \mathbf{w}\right] = \frac{1}{2N}(G_{i',\cdot}\mathbf{w} - G_{i,\cdot}\mathbf{w}) + O(N^{-2})
$$

which is not signed by the dominance relation. So **per-dam Pareto
preprocessing is exact for F2 and a heuristic for F3 / F4 / F5**.
Empirically, F2-sparse and F2-full reach the same optimum within solver
tolerance. For F3 the earlier reading ("no optimum is lost in our data")
is falsified at matched marginals: with $\theta_p$ set to the capped
pipeline's realised parental coancestry, F3-sparse sits a
bound-certified 0.04-0.09 TBV below F1-capped on QTLMAS2010 (up to 0.22
at $\theta = 0.005$, pending convergence), and the transportation LP
over frontier pairs with F1-capped's marginals is infeasible in all six
QTLMAS2010 cells. On the two MoBPS populations the cost is zero within
tolerance. Warm-starting dense F3 from the capped plan recovers it.

For a Cap_s-bounded version of F2, the same proof breaks because the
swap can violate $\mathrm{Cap}_s[i']$. The preprocessing remains a
heuristic in that case.

**Empirical validation under finite Cap_s** (`validate_preprocessing_capsire.py`,
QTLMAS2010, F2 with $\bar{c}_o = -0.10$):

| Cap_s | F2-full obj | F2-sparse obj | rel gap | verdict |
|---|---|---|---|---|
| 3   | 4871.39 | 4853.22 | 0.37% | heuristic loses |
| 5   | 4951.78 | 4935.33 | 0.33% | heuristic loses |
| 10  | 5048.85 | 5044.47 | 0.09% | preserved |
| 15  | 5094.25 | 5091.73 | 0.05% | preserved |
| 20  | 5118.66 | 5118.63 | 0.00% | preserved |

The heuristic regime is sharply localized: meaningful (~0.3%) optimality
loss only at $\mathrm{Cap}_s \le 5$; agreement to within 0.1% for
$\mathrm{Cap}_s \ge 10$. All single-point and sweep results in this
study use $\mathrm{Cap}_s = N$ (effectively unbounded), so all F2
numbers are exact under the theorem; for F3-F5 there is no such
guarantee (see above).

### 11.4 Algorithm

Skyline / 2D Pareto frontier in $O(n_S \log n_S)$ per dam.

```
sort sires by mu descending
walk through; sire i is on the frontier iff G[i,j] is strictly less
than the running minimum G over all previously-seen sires
```

Vectorized in numpy: 0.07s on QTLMAS2010 (1631 sires × 1595 dams).

### 11.5 Empirical reduction on QTLMAS2010

| Quantity | Value |
|---|---|
| Full Cartesian $\|S \times D\|$ | $2{,}601{,}445$ |
| Kept pairs $\|\mathcal{P}\|$ | $14{,}398$ |
| Reduction factor | $180.7\times$ |
| Per-dam frontier size | min 1, median 9, mean 9.0, max 24 |
| Sires non-frontier for *every* dam (droppable) | 530 / 1631 |

F2-sparse vs. F2-full on the same instance: same optimum within the MIP
gap, 166× solve speedup in the archived run (0.32 s against 53 s;
an earlier run gave 42×).

**Reduction scales linearly with population size** (subsample sweep on
QTLMAS2010, `run_scalability_qtlmas2010.py`):

| size | $\|S \times D\|$ | $\|\mathcal{P}\|$ | reduction |
|---|---|---|---|
| 50×50 | 2,500 | 240 | 10.4× |
| 100×100 | 10,000 | 611 | 16.4× |
| 250×250 | 62,500 | 1,595 | 39.2× |
| 500×500 | 250,000 | 3,673 | 68.1× |
| 815×797 | 649,555 | 6,534 | 99.4× |

The structural reason: per-dam frontier size grows logarithmically with
$|S|$, so total kept pairs scale as $|D| \cdot O(\log |S|)$, whereas
the full Cartesian scales as $|S| \cdot |D|$. Reduction factor scales
as $|S| / O(\log |S|)$, slightly sub-linear in $|S|$.

---

## 12. Realized post-hoc metrics

After solving, compute these from the integer $\mathbf{x}^*$ and the
induced $\mathbf{w}^*$:

$$
\bar{a}_{\text{offspring}} = \frac{1}{N}\sum_{(i,j)} G_{ij}\, x^*_{ij}
$$

$$
\bar{F}_{\text{offspring}} = \frac{\bar{a}_{\text{offspring}}}{2}
$$

$$
\theta_p^{\text{realized}} = \tfrac{1}{2}\, (\mathbf{w}^*)^\top \mathbf{G}\, \mathbf{w}^*
$$

$$
\overline{\mathrm{TBV}}_{\text{offspring}} = \frac{1}{N}\sum_{(i,j)} \frac{\mu_i + \mu_j}{2}\, x^*_{ij}
$$

$$
\Delta\hat{u} = \overline{\mathrm{TBV}}_{\text{offspring}} - \overline{\mathrm{TBV}}_{\text{population}}
$$

The last quantity is genetic gain, the main objective.
"Population mean" uses the full $n$-individual TBV mean, including
non-selected animals (matches GOCSMA's reporting convention).

For Pareto-frontier comparisons across formulations, plot
$\Delta\hat{u}$ on the y-axis and $\bar{a}_{\text{offspring}}$ on the
x-axis. Do not compare at equal bound values, F1's $\theta$ and
F2's $\bar{c}_o$ live in different unit systems.

---

## 13. Formulation summary

| | F1-stage1 | F1-stage2 (clean) | F1-stage2 (GOCSMA) | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|---|---|
| Variables | $\mathbf{c}$ continuous | $\mathbf{x}$ integer | $\mathbf{M}$ integer | $\mathbf{x}$ integer | $\mathbf{x}, \mathbf{w}$ | $\mathbf{x}, \mathbf{w}$ | $\mathbf{x}, \mathbf{w}, \mathbf{y}$ |
| Objective | $\boldsymbol{\mu}^\top\mathbf{c}$ | $\min \sum a_{ij} x_{ij}$ | $\min \mathbf{c}_d^\top(\mathbf{H}\odot\mathbf{M})\mathbf{c}_s$ | $\max \sum \tfrac{\mu_i+\mu_j}{2} x_{ij}$ | (same as F2) | (same as F2) | (same as F2) |
| Parental quad | $\frac{1}{2}\mathbf{c}^\top\mathbf{G}\mathbf{c}\le\theta$ | -- | -- | -- | $\frac{1}{2}\mathbf{w}^\top\mathbf{G}\mathbf{w}\le\theta_p$ | yes | yes |
| Offspring linear | -- | implicit (target $n_i, n_j$) | -- | $\frac{1}{N}\sum a_{ij}x_{ij}\le\bar{c}_o$ | -- | yes | yes |
| Sex balance | $\sum_S c=\sum_D c=\tfrac12$ | -- | -- | via linking | via linking | via linking | via linking |
| Use indicators | -- | -- | -- | -- | -- | -- | $y \cdot \min$-use, $\sum y \le P$ |
| Problem class | convex QCQP | ILP (MIP) | MIP | MIP | MIQCQP | MIQCQP | MIQCQP + indicator |
| Required solver | Gurobi/CPLEX/COPT/Xpress/Mosek | any LP/MIP | any LP/MIP | any LP/MIP | Gurobi/CPLEX/Xpress | Gurobi/CPLEX/Xpress | Gurobi/CPLEX/Xpress |

---

## 14. Cross-references

- AMPL `.mod` files in `models/` implement these definitions verbatim:
  `f1_ocs.mod`, `f1_ocs_capped.mod`, `f1_ma.mod`, `f1_ma_gocsma.mod`,
  `f2_joint.mod`, `f2_joint_sparse.mod`, `f3_joint.mod`,
  `f3_joint_sparse.mod`, `f3_socp.mod`, `f4_joint.mod`,
  `f4_joint_sparse.mod`, `f5_joint_sparse.mod`, plus the two probes
  `f3_isolation.mod` and `pairset_feasibility.mod`.
- Empirical results and discussion: the manuscript in `ocs_ma_paper/`.
- Experiment index, scripts and outputs: `experiments.md`.
- Commands for each table and figure, install and run order: `REPRODUCING.md`.

---

*Canonical math reference. Update this file whenever a formulation changes.*
