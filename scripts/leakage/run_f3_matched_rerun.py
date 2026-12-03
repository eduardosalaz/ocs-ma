"""F3-sparse re-solve at F1-capped's realised parental coancestry.

Referee step 2, second half. For each cell of the 3 x 6 sweep, sets
F3-sparse's theta_p to the realised 0.5 w'Gw of the F1-capped plan for
that cell (from results/<dataset>/f1_capped_sweep.csv). Since the
F1-capped plan respects Cap_d and satisfies the parental bound at its
own realised value, it is a feasible point of F3 (modulo the sparse
pair-set heuristic), so a fully solved F3 must match or beat it.
The F3-minus-F1 gap is then the true heuristic cost of the pipeline.

Resume support: cells already present in the output CSV with status in
{solved, limit} are skipped on restart.

Usage:
    python scripts/leakage/run_f3_matched_rerun.py            # all three datasets
    python scripts/leakage/run_f3_matched_rerun.py --datasets mobps_field_500

    # extended pass: re-solve only the cells the main pass left at
    # 'limit', with a longer budget, into a separate CSV
    python scripts/leakage/run_f3_matched_rerun.py --redo-limit --time-limit 10800 \\
        --out results/f3_matched_rerun_ext.csv

Saves:
    results/f3_matched_rerun.csv (or --out)
"""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import solver_log_path
from run_pareto_sweep_dataset import build_data, setup_f3, extract_M, realized

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "qtlmas2010": ("data/qtlmas2010.npz", 150),
    "mobps_field_500": ("data/mobps_field_500.npz", 500),
    "mobps_nucleus_500": ("data/mobps_nucleus_500.npz", 500),
    "pic_t5": ("data/pic_t5.npz", 150),  # real genotypes, run only on request
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["qtlmas2010", "mobps_field_500", "mobps_nucleus_500"],
                    help="subset of datasets to run")
    ap.add_argument("--kappa", type=int, default=3)
    ap.add_argument("--time-limit", type=int, default=1800)
    ap.add_argument("--out", default=None,
                    help="output CSV (default results/f3_matched_rerun.csv)")
    ap.add_argument("--redo-limit", action="store_true",
                    help="re-solve only cells whose status in the main CSV "
                         "is 'limit' (use with --out and a longer "
                         "--time-limit)")
    args = ap.parse_args()

    main_csv = ROOT / "results" / "f3_matched_rerun.csv"
    out_csv = Path(args.out).resolve() if args.out else main_csv
    limit_cells = None
    if args.redo_limit:
        prev_main = pd.read_csv(main_csv)
        limit_cells = {(r["dataset"], round(float(r["theta_grid"]), 6))
                       for _, r in prev_main.iterrows()
                       if r["status"] == "limit"}
        print(f"redo-limit: {len(limit_cells)} unconverged cells to re-solve "
              f"at timelimit={args.time_limit}s")
    rows = []
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = {(r["dataset"], round(float(r["theta_grid"]), 6))
                for r in rows if r.get("status") in ("solved", "limit")}
        print(f"resume: {len(done)} cells already done")

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    for name in args.datasets:
        npz_rel, N = DATASETS[name]
        capped_csv = ROOT / "results" / name / "f1_capped_sweep.csv"
        f1 = pd.read_csv(capped_csv)
        f1 = f1[f1["status"] == "solved"]
        todo = [(float(r["theta"]), float(r["real_parental"]),
                 float(r["genetic_gain"]))
                for _, r in f1.iterrows()
                if (name, round(float(r["theta"]), 6)) not in done
                and (limit_cells is None
                     or (name, round(float(r["theta"]), 6)) in limit_cells)]
        if not todo:
            print(f"\n=== {name}: all cells done, skipping ===")
            continue

        print(f"\n=== {name} (N={N}): {len(todo)} cells ===")
        d = build_data(ROOT / npz_rel)
        ampl = setup_f3(d, N, args.kappa)
        ampl.option["solver"] = "gurobi"

        for theta_grid, theta_matched, f1_gain in todo:
            print(f"\n--- F3 matched: grid theta={theta_grid} -> "
                  f"theta_p={theta_matched:.6f} (F1-capped gain {f1_gain:.4f}) ---")
            log_tag = "_ext" if args.redo_limit else ""
            log = solver_log_path(f"{name}_f3_matched{log_tag}", theta_grid)
            ampl.option["gurobi_options"] = (
                f"outlev=0 timelimit={args.time_limit} logfile={log}"
            )
            ampl.param["theta"] = theta_matched
            t0 = time.time()
            ampl.solve()
            elapsed = time.time() - t0
            if ampl.solve_result not in ("solved", "limit"):
                print(f"  FAILED: {ampl.solve_result}")
                rows.append({"dataset": name, "theta_grid": theta_grid,
                             "theta_matched": theta_matched,
                             "status": ampl.solve_result,
                             "solve_time": elapsed, "f1_capped_gain": f1_gain})
                flush()
                continue
            M = extract_M(ampl, d)
            w = np.zeros(d["n"])
            for k, pos in enumerate(d["sire_pos"]):
                w[pos] = M[:, k].sum() / (2.0 * N)
            for k, pos in enumerate(d["dam_pos"]):
                w[pos] = M[k, :].sum() / (2.0 * N)
            real_parental = 0.5 * float(w @ d["G"] @ w)
            stats = realized(M, d["G_ds"], d["mu_d"], d["mu_s"], d["pop_mean"])
            gap = stats["genetic_gain"] - f1_gain
            rows.append({
                "dataset": name, "theta_grid": theta_grid,
                "theta_matched": theta_matched,
                "status": ampl.solve_result, "solve_time": elapsed,
                "real_parental": real_parental,
                "f1_capped_gain": f1_gain,
                "f3_gain": stats["genetic_gain"],
                "f3_minus_f1capped": gap,
                **{k: v for k, v in stats.items() if k != "genetic_gain"},
            })
            flush()
            print(f"  F3 gain={stats['genetic_gain']:.4f}  "
                  f"F3-F1capped={gap:+.4f}  "
                  f"parental={real_parental:.6f}  "
                  f"sires={stats['sires_used']}  ({elapsed:.1f}s)  "
                  f"[{ampl.solve_result}]")
        ampl.close()

    df = pd.DataFrame(rows)
    print(f"\nsaved -> {out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
