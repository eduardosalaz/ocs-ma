"""Recompute one relaxation-bound row whose AMPL/Gurobi barrier solve failed (round 5).

pic_sub_s303_k1n75 at theta 0.005 (75 matings, one per dam, 75 dams: every dam is used
once, so the feasible set is thin and the barrier with barqcptol=1e-10 stopped with a
failure). Stage 1 is solved here with gurobipy at default tolerances; the Lagrangian bound
of relaxation_ceilings.lagrangian_bound is valid for any point and multiplier, so the row is
a valid upper bound whatever the precision of this solve.

Usage:
    python scripts/leakage/fix_relaxation_cell.py pic_sub_s303 k1n75 75 1 0.005
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import gurobipy as gp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / d) for d in ("lib", "crosspop", "leakage")]
from run_pareto_sweep_dataset import build_data  # noqa: E402
from relaxation_ceilings import lagrangian_bound  # noqa: E402

ds, tag, N, kappa, theta = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
d = build_data(ROOT / "data" / f"{ds}.npz")
G, sex = d["G"], d["sex"]
mu = d["mu"] - d["pop_mean"]
ub = np.where(sex == 0, kappa / (2.0 * N), 0.5)
m = gp.Model()
m.Params.OutputFlag = 0
m.Params.QCPDual = 1
w = m.addMVar(len(sex), lb=0.0, ub=ub)
for sv in (0, 1):
    m.addConstr(w[np.nonzero(sex == sv)[0]].sum() == 0.5)
q = m.addConstr(w @ G @ w <= 2.0 * theta)
m.setObjective(mu @ w, gp.GRB.MAXIMIZE)
m.optimize()
lam = abs(float(q.QCPi))
w0 = np.clip(w.X, 0.0, ub)
eig_neg = max(0.0, -float(np.linalg.eigvalsh(G)[0]))
relax = lagrangian_bound(mu, G, w0, lam, 2.0 * theta, sex, ub, eig_neg)
p = ROOT / "results" / f"{ds}_{tag}" / "relaxation_ceilings.csv"
rc = pd.read_csv(p)
i = rc.index[(rc.kind == "nominal") & np.isclose(rc.theta_grid, theta)][0]
plan = float(rc.loc[i, "plan_gain"])
rc.loc[i, ["status", "solver_status", "bound_kind", "relaxation_gain_primal", "multiplier", "bound_minus_primal",
           "relaxation_gain", "ceiling", "ceiling_pct_of_gain"]] = [
    "solved", "failure; gurobipy rerun (fix_relaxation_cell.py)", "lagrangian", m.ObjVal, lam, relax - m.ObjVal,
    relax, relax - plan, 100.0 * (relax - plan) / plan]
rc.to_csv(p, index=False)
print(f"gurobi status {m.Status}, primal {m.ObjVal:.6f}, multiplier {lam:.4g}, bound {relax:.6f}, plan {plan:.6f}")
