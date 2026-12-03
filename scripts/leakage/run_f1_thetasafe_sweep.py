"""Theta-safe capped pipeline: F1-capped whose integer plan never exceeds theta.

F1-capped holds the dam cap but its rounded plan can realise a parental
coancestry above the stage-1 budget (up to +4.4% in this study). This
driver closes that channel as well: for each grid theta it lowers the
stage-1 budget theta' until the rounded, cap-respecting plan satisfies
0.5 w'Gw <= theta, then refines theta' upward by bisection to recover
gain. The accepted plan satisfies every constraint of dense F3 at the
nominal theta, so it is a feasible start for that model and the two can
be compared at the stated budget, not at a realised one.

Gain and realised coancestry depend on the plan only through its
marginals, so stage 2 (the allocation ILP) is solved once, for the
accepted marginals.

Usage:
    python scripts/leakage/run_f1_thetasafe_sweep.py data/qtlmas2010.npz --N 150
    python scripts/leakage/run_f1_thetasafe_sweep.py data/mobps_field_500.npz --N 500

Resume-safe: one CSV row and one plan file per finished theta; finished
thetas are skipped.

Saves:
    results/<dataset>/f1_thetasafe_sweep.csv
    results/<dataset>/f1_thetasafe_plan_<theta>.npz   (sire, dam, count arrays)
"""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
from amplpy import AMPL

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import (
    threshold_and_renormalize, round_to_target, round_to_target_capped,
    solver_log_path,
)
from run_pareto_sweep_dataset import build_data

ROOT = Path(__file__).resolve().parents[2]
import os as _os
THETA_VALUES = ([float(_x) for _x in _os.environ["OCS_THETAS"].split(",")] if _os.environ.get("OCS_THETAS")
          else [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03])  # OCS_THETAS overrides the grid (floor-share design, round 5)
RHO = 1e-4


def plan_path(out_dir, theta):
    return out_dir / f"f1_thetasafe_plan_{str(theta).replace('.', 'p')}.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="path to dataset .npz")
    ap.add_argument("--N", type=int, required=True, help="total matings")
    ap.add_argument("--kappa", type=int, default=3, help="max matings per dam")
    ap.add_argument("--max-shrink", type=int, default=12,
                    help="max downward steps of the stage-1 budget")
    ap.add_argument("--refine", type=int, default=4,
                    help="bisection steps back toward the nominal budget")
    ap.add_argument("--tag", default="", help="suffix for the results folder, e.g. cap1 -> results/<dataset>_cap1 (keeps runs with another --kappa apart)")
    ap.add_argument("--sire-cap", type=int, default=0, help="max matings per sire (0 = no limit)")
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem
    if args.tag:
        dataset = f"{dataset}_{args.tag}"
    out_dir = ROOT / "results" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "f1_thetasafe_sweep.csv"
    N, kappa = args.N, args.kappa
    scap = args.sire_cap or N

    rows, done = [], set()
    if csv_path.exists():
        prev = pd.read_csv(csv_path)
        rows = prev.to_dict("records")
        done = {round(float(r["theta"]), 6) for r in rows
                if r.get("status") == "solved" and plan_path(out_dir, float(r["theta"])).exists()}
        rows = [r for r in rows if round(float(r["theta"]), 6) in done]
        print(f"resume: thetas {sorted(done)} done")
    todo = [t for t in THETA_VALUES if round(t, 6) not in done]
    if not todo:
        print("all thetas done")
        return

    d = build_data(npz_path)
    sex, mu, G, str_ids = d["sex"], d["mu"], d["G"], d["str_ids"]
    n = d["n"]

    capped = {}
    f1c_path = out_dir / "f1_capped_sweep.csv"
    if f1c_path.exists():
        f1c = pd.read_csv(f1c_path)
        capped = {round(float(r["theta"]), 6): (float(r["genetic_gain"]), float(r["real_parental"]))
                  for _, r in f1c.iterrows() if r["status"] == "solved"}

    print(f"building F1 stage 1 capped on {dataset}")
    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs_capped.mod"))
    a1.set["SIRES"] = d["sire_ids"]
    a1.set["DAMS"] = d["dam_ids"]
    a1.param["mu"] = dict(zip(str_ids, mu.tolist()))
    a1.get_parameter("A").set_values(pd.DataFrame(G, index=str_ids, columns=str_ids))
    a1.param["w_ub"] = {**{s: min(0.5, scap / (2.0 * N)) for s in d["sire_ids"]},
                        **{dd: kappa / (2.0 * N) for dd in d["dam_ids"]}}
    a1.option["solver"] = "gurobi"

    def marginals(theta_stage1, log):
        """Stage 1 at theta_stage1 plus cap-respecting rounding.

        Returns None if stage 1 or the rounding fails, otherwise a dict
        with the integer marginals, realised coancestry and gain."""
        a1.option["gurobi_options"] = f"outlev=0 timelimit=600 logfile={log}"
        a1.param["c_bar"] = 2.0 * theta_stage1
        a1.solve()
        if a1.solve_result != "solved":
            return None
        w_df = a1.get_variable("w").get_values().to_pandas()
        w_df.columns = ["c"]
        c = w_df["c"].reindex(str_ids).to_numpy()
        c_post = threshold_and_renormalize(c, sex, RHO)
        sel_s = np.where((sex == 1) & (c_post > 0))[0]
        sel_d = np.where((sex == 0) & (c_post > 0))[0]
        try:
            n_s = (round_to_target_capped(c_post[sel_s] * 2.0 * N, N, scap) if args.sire_cap
                   else round_to_target(c_post[sel_s] * 2.0 * N, N))
            n_d = round_to_target_capped(c_post[sel_d] * 2.0 * N, N, kappa)
        except ValueError:
            return None
        ks, kd = sel_s[n_s > 0], sel_d[n_d > 0]
        n_s, n_d = n_s[n_s > 0], n_d[n_d > 0]
        w = np.zeros(n)
        w[ks] = n_s / (2.0 * N)
        w[kd] = n_d / (2.0 * N)
        return dict(theta_stage1=theta_stage1, ks=ks, kd=kd, n_s=n_s, n_d=n_d,
                    real=0.5 * float(w @ G @ w), gain=float(mu @ w) - d["pop_mean"])

    for theta in todo:
        print(f"\n--- theta-safe capped pipeline, theta={theta} ---")
        log = solver_log_path(f"{dataset}_f1_thetasafe", theta)
        t0 = time.time()
        tol = theta * (1.0 + 1e-12)
        best, last_bad, iters = None, None, 0
        t_stage = theta
        for _ in range(args.max_shrink):
            iters += 1
            m = marginals(t_stage, log)
            if m is None:
                break
            print(f"  stage-1 budget {t_stage:.6f}: realised {m['real']:.6f} "
                  f"({100 * (m['real'] / theta - 1):+.2f}%), gain {m['gain']:.4f}")
            if m["real"] <= tol:
                best = m
                break
            last_bad = t_stage
            t_stage = t_stage * (theta / m["real"]) * 0.9995
        if best is None:
            print("  no feasible plan found")
            rows.append({"dataset": dataset, "theta": theta, "status": "no_feasible",
                         "iterations": iters})
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            continue
        # rounding is not monotone in the budget: try to move back toward theta
        lo, hi = best["theta_stage1"], last_bad
        for _ in range(args.refine if hi is not None else 0):
            iters += 1
            mid = 0.5 * (lo + hi)
            m = marginals(mid, log)
            if m is not None and m["real"] <= tol:
                lo = mid
                if m["gain"] > best["gain"]:
                    best = m
                    print(f"  refined: budget {mid:.6f}, realised {m['real']:.6f}, gain {m['gain']:.4f}")
            else:
                hi = mid

        # stage 2 once, for the accepted marginals
        sel_s = [str_ids[k] for k in best["ks"]]
        sel_dm = [str_ids[k] for k in best["kd"]]
        G_sd = G[np.ix_(best["ks"], best["kd"])]
        a2 = AMPL()
        a2.read(str(ROOT / "models" / "f1_ma.mod"))
        a2.set["SIRES_SEL"] = sel_s
        a2.set["DAMS_SEL"] = sel_dm
        a2.param["a"] = {(s, dd): float(G_sd[i, j])
                         for i, s in enumerate(sel_s) for j, dd in enumerate(sel_dm)}
        a2.param["n_sire"] = dict(zip(sel_s, best["n_s"].tolist()))
        a2.param["n_dam"] = dict(zip(sel_dm, best["n_d"].tolist()))
        a2.option["solver"] = "highs"
        a2.option["highs_options"] = f"outlev=0 logfile={solver_log_path(f'{dataset}_f1_thetasafe_ma', theta)}"
        a2.solve()
        if a2.solve_result != "solved":
            print(f"  stage 2 FAILED: {a2.solve_result}")
            rows.append({"dataset": dataset, "theta": theta, "status": f"stage2_{a2.solve_result}",
                         "iterations": iters})
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            a2.close()
            continue
        x_df = a2.get_variable("x").get_values().to_pandas()
        x_df.columns = ["x"]
        a2.close()
        ps, pd_, pc = [], [], []
        pair_a = 0.0
        si = {s: i for i, s in enumerate(sel_s)}
        di = {dd: j for j, dd in enumerate(sel_dm)}
        for (s, dd), r in x_df.iterrows():
            v = int(round(r["x"]))
            if v > 0:
                ps.append(s); pd_.append(dd); pc.append(v)
                pair_a += G_sd[si[s], di[dd]] * v
        np.savez(plan_path(out_dir, theta), sire=np.array(ps), dam=np.array(pd_),
                 count=np.array(pc, dtype=int), theta=theta, N=N, kappa=kappa)

        cap_gain, cap_real = capped.get(round(theta, 6), (np.nan, np.nan))
        rows.append({
            "dataset": dataset, "theta": theta, "status": "solved",
            "theta_stage1": best["theta_stage1"], "iterations": iters,
            "real_parental": best["real"], "genetic_gain": best["gain"],
            "avg_pair_a": pair_a / N,
            "sires_used": int(len(best["n_s"])), "dams_used": int(len(best["n_d"])),
            "max_dam_use": int(best["n_d"].max()),
            "f1_capped_gain": cap_gain, "f1_capped_real_parental": cap_real,
            "cost_vs_capped": cap_gain - best["gain"],
            "time_s": time.time() - t0,
        })
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"  accepted: stage-1 budget {best['theta_stage1']:.6f}, realised {best['real']:.6f} "
              f"<= {theta}, gain {best['gain']:.4f} (F1-capped {cap_gain:.4f})")

    a1.close()
    print(f"\nsaved -> {csv_path}")


if __name__ == "__main__":
    main()
