"""Relaxation ceilings on dense F3: how far the joint optimum can lie above a pipeline plan.

Every w that is feasible for dense F3 at a given theta (integer marginals, dam
contributions at most Cap_d/(2N), per-sex sums 1/2, 0.5 w'Gw <= theta) is
feasible for the capped stage-1 QCQP at the same theta, whose variables are
continuous. Since F3's gain is N mu'w (Proposition 1), the stage-1 optimum is
an upper bound on dense F3's optimum. The difference between that bound and a
pipeline plan's gain is therefore a certified ceiling on what joint
optimisation could add over that plan, and it needs one convex solve instead
of a mixed-integer one.

Two ceilings per cell:
  matched   stage 1 at F1-capped's realised theta, against the F1-capped plan;
  nominal   stage 1 at the grid theta, against the theta-safe plan
            (run_f1_thetasafe_sweep.py), i.e. at the stated budget.

Usage:
    python scripts/leakage/relaxation_ceilings.py data/mobps_field_500.npz --N 500
    python scripts/leakage/relaxation_ceilings.py data/qtlmas2010.npz --N 150

The bound is a Lagrangian bound that holds whatever the precision of the
solve. With f(w) = mu'w (breeding values centred, so f is the gain), the
constraint w'Gw <= c and the polytope P of contributions (sex sums 1/2, upper
bounds per animal), weak duality gives, for any lambda >= 0,

    max_{w in P, w'Gw <= c} f(w)  <=  lambda c + max_{w in P} h(w),
    h(w) = mu'w - lambda w'Gw,

and since h is concave (G is positive semidefinite) its linearization at any
point w0 bounds it from above:

    max_{w in P} h(w)  <=  h(w0) + max_{w in P} grad h(w0)'(w - w0).

The last maximum is a fractional knapsack per sex. w0 and lambda are the
solver's solution and the multiplier of the coancestry constraint (qcp:dual);
neither needs to be exact for the bound to hold. A term
lambda * max(0, -lambda_min(G)) * 2 covers the rounding-level negative
eigenvalues of G (||w - w0||^2 <= 2 on P).

Resume-safe: one CSV row per (theta, kind); finished rows are skipped. Rows
written by earlier versions (bound_kind other than "lagrangian") are
recomputed.

Saves:
    results/<dataset>/relaxation_ceilings.csv
"""
from pathlib import Path
import argparse
import re
import time
import numpy as np
import pandas as pd
from amplpy import AMPL

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import solver_log_path
from run_pareto_sweep_dataset import build_data

ROOT = Path(__file__).resolve().parents[2]
_NUM = r"([-+]?[0-9.]+e[-+][0-9]+)"
ITER = re.compile(r"^\s*\d+\s+" + _NUM + r"\s+" + _NUM + r"\s+\S+\s+\S+\s+\S+\s+\d+s\s*$", re.M)


def last_primal_dual(log_path):
    """Primal and dual objective of the last barrier iteration in a Gurobi log."""
    hits = ITER.findall(Path(log_path).read_text(errors="replace"))
    if not hits:
        return None
    return float(hits[-1][0]), float(hits[-1][1])


import os as _os
THETAS = ([float(_x) for _x in _os.environ["OCS_THETAS"].split(",")] if _os.environ.get("OCS_THETAS")
          else [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03])  # OCS_THETAS overrides the grid (floor-share design, round 5)


def knapsack_max(g, ub, total):
    """max g'v subject to sum v = total, 0 <= v <= ub (fractional knapsack)."""
    order = np.argsort(-g)
    v = np.zeros_like(g)
    left = total
    for k in order:
        if left <= 0:
            break
        take = min(ub[k], left)
        v[k] = take
        left -= take
    if left > 1e-12:
        raise ValueError("knapsack: upper bounds too small for the sex total")
    return float(g @ v)


def lagrangian_bound(mu_c, G, w0, lam, c, sex, ub, eig_neg):
    gw = G @ w0
    h0 = float(mu_c @ w0 - lam * w0 @ gw)
    grad = mu_c - 2.0 * lam * gw
    lin = sum(knapsack_max(grad[sex == sv], ub[sex == sv], 0.5) for sv in (0, 1)) - float(grad @ w0)
    return lam * c + h0 + lin + lam * eig_neg * 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="path to dataset .npz")
    ap.add_argument("--N", type=int, required=True, help="total matings")
    ap.add_argument("--kappa", type=int, default=3, help="max matings per dam")
    ap.add_argument("--tag", default="", help="suffix for the results folder, e.g. cap1 -> results/<dataset>_cap1 (keeps runs with another --kappa apart)")
    ap.add_argument("--sire-cap", type=int, default=0, help="max matings per sire (0 = no limit)")
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem
    if args.tag:
        dataset = f"{dataset}_{args.tag}"
    out_dir = ROOT / "results" / dataset
    out_csv = out_dir / "relaxation_ceilings.csv"
    N, kappa = args.N, args.kappa
    scap = args.sire_cap or N

    rows, done = [], set()
    if out_csv.exists():
        rows = [r for r in pd.read_csv(out_csv).to_dict("records")
                if r.get("status") == "solved" and r.get("bound_kind") == "lagrangian"]
        done = {(round(float(r["theta_grid"]), 6), r["kind"]) for r in rows}
        print(f"resume: {len(done)} rows done")

    todo = []
    cap = pd.read_csv(out_dir / "f1_capped_sweep.csv")
    for _, r in cap[cap.status == "solved"].iterrows():
        todo.append((float(r["theta"]), "matched", float(r["real_parental"]), float(r["genetic_gain"])))
    ts_path = out_dir / "f1_thetasafe_sweep.csv"
    tsg = {}
    if ts_path.exists():
        ts = pd.read_csv(ts_path)
        tsg = {round(float(r["theta"]), 6): float(r["genetic_gain"]) for _, r in ts[ts.status == "solved"].iterrows()}
    for t in THETAS:  # the relaxation at the stated budget does not depend on any plan
        todo.append((t, "nominal", t, tsg.get(round(t, 6), float("nan"))))
    todo = [t for t in todo if (round(t[0], 6), t[1]) not in done]
    if not todo:
        print("all rows done")
        return

    d = build_data(npz_path)
    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs_capped.mod"))
    a1.set["SIRES"] = d["sire_ids"]
    a1.set["DAMS"] = d["dam_ids"]
    a1.param["mu"] = dict(zip(d["str_ids"], (d["mu"] - d["pop_mean"]).tolist()))  # objective = gain
    a1.get_parameter("A").set_values(pd.DataFrame(d["G"], index=d["str_ids"], columns=d["str_ids"]))
    a1.param["w_ub"] = {**{s: min(0.5, scap / (2.0 * N)) for s in d["sire_ids"]},
                        **{dd: kappa / (2.0 * N) for dd in d["dam_ids"]}}
    a1.option["solver"] = "gurobi"
    G, sex, ids = d["G"], d["sex"], d["str_ids"]
    mu_c = d["mu"] - d["pop_mean"]
    ub = np.where(sex == 0, kappa / (2.0 * N), min(0.5, scap / (2.0 * N)))
    eig_neg = max(0.0, -float(np.linalg.eigvalsh(G)[0]))

    for theta_grid, kind, theta_used, plan_gain in todo:
        log = solver_log_path(f"{dataset}_relaxation_{kind}", theta_grid)
        Path(log).unlink(missing_ok=True)
        a1.option["gurobi_options"] = f"outlev=0 timelimit=900 barqcptol=1e-10 qcpdual=1 logfile={log}"
        a1.param["c_bar"] = 2.0 * theta_used
        t0 = time.time()
        a1.solve()
        row = {"dataset": dataset, "theta_grid": theta_grid, "kind": kind, "theta_used": theta_used,
               "status": a1.solve_result, "plan_gain": plan_gain, "time_s": time.time() - t0}
        # "solved?" is Gurobi stopping short of the tight barrier tolerance. The Lagrangian
        # bound holds for any point and multiplier, so the row is used and the solver's
        # status is kept in solver_status.
        row["solver_status"] = a1.solve_result
        if a1.solve_result in ("solved", "solved?"):
            row["status"] = "solved"
            primal = a1.get_objective("Genetic_Gain").value()
            wdf = a1.get_variable("w").get_values().to_pandas()
            wdf.columns = ["w"]
            w0 = np.clip(wdf["w"].reindex(ids).to_numpy(), 0.0, ub)
            lam = abs(float(a1.get_constraint("Coancestry_Bound").dual()))
            relax_gain = lagrangian_bound(mu_c, G, w0, lam, 2.0 * theta_used, sex, ub, eig_neg)
            pdv = last_primal_dual(log)
            row.update({"bound_kind": "lagrangian", "relaxation_gain_primal": primal, "multiplier": lam,
                        "bound_minus_primal": relax_gain - primal,
                        "barrier_dual_objective": pdv[1] if pdv else float("nan"),
                        "relaxation_gain": relax_gain, "ceiling": relax_gain - plan_gain,
                        "ceiling_pct_of_gain": 100.0 * (relax_gain - plan_gain) / plan_gain})
            print(f"  theta={theta_grid} {kind}: relaxation {relax_gain:.4f}, plan {plan_gain:.4f}, "
                  f"ceiling {relax_gain - plan_gain:.4f} ({row['ceiling_pct_of_gain']:.2f}% of gain)")
        else:
            print(f"  theta={theta_grid} {kind}: stage 1 {a1.solve_result}")
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    a1.close()
    print(f"saved -> {out_csv}")


if __name__ == "__main__":
    main()
