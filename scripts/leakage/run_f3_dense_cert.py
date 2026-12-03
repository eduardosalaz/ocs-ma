"""Dense F3 certificates on any cohort, warm-started from a pipeline plan.

Two modes, both solving F3 over the full Cartesian pair set with a
sequential plan passed as the MIP start, so the incumbent can only
improve on that plan and the solver's dual bound caps how far the joint
optimum can lie above it.

  matched   theta = F1-capped's realised parental coancestry per cell,
            start = the F1-capped plan (as in run_f3_dense_matched.py,
            which covers QTLMAS2010 and the PIC line; this driver adds
            any other cohort).
  nominal   theta = the grid value, start = the theta-safe capped plan
            of run_f1_thetasafe_sweep.py, whose realised coancestry does
            not exceed the grid value. This compares sequential and
            joint at the stated budget.

Usage:
    python scripts/leakage/run_f3_dense_cert.py data/mobps_field_500.npz --N 500 --mode matched
    python scripts/leakage/run_f3_dense_cert.py data/qtlmas2010.npz --N 150 --mode nominal --time-limit 3000

Resume-safe: one CSV row per finished cell (status solved or limit);
finished cells are skipped. A cell interrupted mid-solve is simply
re-run.

Saves:
    results/<dataset>/f3_dense_<mode>.csv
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
from run_f3_dense_matched import f1_capped_plan

ROOT = Path(__file__).resolve().parents[2]
BEST = re.compile(r"Best objective\s+([-+0-9.eE]+),\s+best bound\s+([-+0-9.eE]+)")


def last_bound(log_path):
    """Dual bound of the last solve recorded in a Gurobi log, or None."""
    try:
        hits = BEST.findall(Path(log_path).read_text(errors="replace"))
    except OSError:
        return None
    return float(hits[-1][1]) if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="path to dataset .npz")
    ap.add_argument("--N", type=int, required=True, help="total matings")
    ap.add_argument("--kappa", type=int, default=3, help="max matings per dam")
    ap.add_argument("--mode", choices=["matched", "nominal"], required=True)
    ap.add_argument("--time-limit", type=int, default=3600)
    ap.add_argument("--threads", type=int, default=0, help="Gurobi threads (0 = default)")
    ap.add_argument("--mipgap", type=float, default=None,
                    help="relative MIP gap (default: solver default 1e-4)")
    ap.add_argument("--thetas", nargs="*", type=float, default=None)
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem
    out_dir = ROOT / "results" / dataset
    out_csv = out_dir / f"f3_dense_{args.mode}.csv"
    N, kappa = args.N, args.kappa

    rows, done = [], set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows = [r for r in prev.to_dict("records") if r.get("status") in ("solved", "limit")]
        done = {round(float(r["theta_grid"]), 6) for r in rows}
        print(f"resume: {sorted(done)} done")

    src = out_dir / ("f1_capped_sweep.csv" if args.mode == "matched" else "f1_thetasafe_sweep.csv")
    f1 = pd.read_csv(src)
    f1 = f1[f1["status"] == "solved"]
    todo = []
    for _, r in f1.iterrows():
        tg = float(r["theta"])
        if round(tg, 6) in done or (args.thetas is not None and tg not in args.thetas):
            continue
        theta_used = float(r["real_parental"]) if args.mode == "matched" else tg
        todo.append((tg, theta_used, float(r["genetic_gain"]), float(r["real_parental"])))
    if not todo:
        print("all cells done")
        return

    print(f"building dense F3 on {dataset}")
    t0 = time.time()
    d = build_data(npz_path)
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f3_joint.mod"))
    ampl.set["SIRES"] = d["sire_ids"]
    ampl.set["DAMS"] = d["dam_ids"]
    ampl.param["mu_s"] = dict(zip(d["sire_ids"], d["mu_s"].tolist()))
    ampl.param["mu_d"] = dict(zip(d["dam_ids"], d["mu_d"].tolist()))
    ampl.get_parameter("A").set_values(
        pd.DataFrame(d["G"], index=d["str_ids"], columns=d["str_ids"]))
    ampl.param["N"] = N
    ampl.param["Cap_s"] = {s: N for s in d["sire_ids"]}
    ampl.param["Cap_d"] = {dd: kappa for dd in d["dam_ids"]}
    ampl.option["solver"] = "gurobi"
    print(f"  setup {time.time() - t0:.1f}s ({d['n_s']}x{d['n_d']} integer vars)")
    mu_map = dict(zip(d["str_ids"], d["mu"]))

    for theta_grid, theta_used, start_gain_csv, start_real in todo:
        print(f"\n--- dense F3 ({args.mode}): grid theta={theta_grid}, constraint theta={theta_used:.6f} ---")
        if args.mode == "matched":
            plan, _ = f1_capped_plan(d, theta_grid, N, kappa)
        else:
            z = np.load(out_dir / f"f1_thetasafe_plan_{str(theta_grid).replace('.', 'p')}.npz",
                        allow_pickle=True)
            plan = {(str(s), str(dd)): int(c) for s, dd, c in zip(z["sire"], z["dam"], z["count"])}
        start_gain = sum((mu_map[s] + mu_map[dd]) / 2.0 * v for (s, dd), v in plan.items()) / N - d["pop_mean"]
        if abs(start_gain - start_gain_csv) > 1e-6:
            print(f"  note: start gain {start_gain:.6f} vs CSV {start_gain_csv:.6f}")

        log = solver_log_path(f"{dataset}_f3_dense_{args.mode}_ws", theta_grid)
        opts = f"outlev=0 timelimit={args.time_limit} logfile={log}"
        if args.threads:
            opts += f" threads={args.threads}"
        if args.mipgap is not None:
            opts += f" mipgap={args.mipgap}"
        ampl.option["gurobi_options"] = opts
        ampl.param["theta"] = theta_used

        # MIP start: x and a consistent w (stale w makes Gurobi reject the start)
        ampl.eval("let {i in SIRES, j in DAMS} x[i,j] := 0;")
        marg = {}
        for (s, dd), v in plan.items():
            ampl.eval(f"let x['{s}','{dd}'] := {v};")
            marg[s] = marg.get(s, 0) + v
            marg[dd] = marg.get(dd, 0) + v
        ampl.eval("let {k in CANDIDATES} w[k] := 0;")
        for k, v in marg.items():
            ampl.eval(f"let w['{k}'] := {v / (2.0 * N)!r};")

        t0 = time.time()
        ampl.solve()
        elapsed = time.time() - t0
        result = ampl.solve_result
        row = {"dataset": dataset, "mode": args.mode, "theta_grid": theta_grid,
               "theta_used": theta_used, "status": result, "solve_time": elapsed,
               "start_gain": start_gain, "start_real_parental": start_real}
        if result in ("solved", "limit"):
            gain = ampl.get_objective("Genetic_Gain").value() / N - d["pop_mean"]
            bound = last_bound(log)
            bound_gain = bound / N - d["pop_mean"] if bound is not None else np.nan
            row.update({
                "f3_dense_gain": gain, "f3_dense_bound_gain": bound_gain,
                "surplus_found": gain - start_gain,
                "surplus_ceiling": bound_gain - start_gain,
                "start_accepted": bool(gain >= start_gain - 1e-6),
            })
            print(f"  [{result}] start {start_gain:.4f}  incumbent {gain:.4f}  bound {bound_gain:.4f}  "
                  f"found {gain - start_gain:+.4f}  ceiling {bound_gain - start_gain:.4f}  ({elapsed:.0f}s)")
        else:
            print(f"  FAILED: {result}")
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    ampl.close()
    print(f"\nsaved -> {out_csv}")


if __name__ == "__main__":
    main()
