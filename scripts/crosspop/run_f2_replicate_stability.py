"""F2 cliff/degeneracy stability across MoBPS simulation replicates.

Reviewer request: Findings 1-2 of the three-population study rest on
one realization per structure; show the feasibility-cliff location and
the single-sire degeneracy pattern are stable across seeds. For every
replicate .npz matching data/mobps_<structure>_s*.npz (plus the
original seed-42 population), run the standard F2-sparse c_bar_o sweep
and record feasibility, gain, sires used, and max single-sire share.

Usage:
    python scripts/crosspop/run_f2_replicate_stability.py

Writes results/f2_replicate_stability.csv (resume-safe: existing
(dataset, c_bar_o) rows are skipped).
"""
from pathlib import Path
import glob
import time
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import solver_log_path
from run_pareto_sweep_dataset import build_data, setup_f2, extract_M, realized

ROOT = Path(__file__).resolve().parents[2]
CBAR_O_VALUES = [-0.15, -0.12, -0.10, -0.07, -0.04, 0.0]
N = 500
KAPPA = 3


def main():
    out_csv = ROOT / "results" / "f2_replicate_stability.csv"
    rows = []
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = {(r["dataset"], round(float(r["c_bar_o"]), 4)) for r in rows}
        print(f"resume: {len(done)} cells done")

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    datasets = []
    for structure in ("field_500", "nucleus_500"):
        datasets.append((f"mobps_{structure}", "s42_original"))
        for p in sorted(glob.glob(str(ROOT / "data" /
                                      f"mobps_{structure}_s*.npz"))):
            name = Path(p).stem
            datasets.append((name, name.rsplit("_", 1)[-1]))

    for name, seed_tag in datasets:
        npz = ROOT / "data" / f"{name}.npz"
        if not npz.exists():
            print(f"skip {name}: npz missing")
            continue
        todo = [c for c in CBAR_O_VALUES
                if (name, round(c, 4)) not in done]
        if not todo:
            print(f"{name}: all cells done")
            continue
        print(f"\n=== {name} ({seed_tag}) ===")
        d = build_data(npz)
        ampl = setup_f2(d, N, KAPPA)
        ampl.option["solver"] = "gurobi"
        for cbo in todo:
            log = solver_log_path(f"{name}_f2_replicate", cbo)
            ampl.option["gurobi_options"] = (
                f"outlev=0 timelimit=600 logfile={log}")
            ampl.param["c_bar"] = cbo
            t0 = time.time()
            ampl.solve()
            elapsed = time.time() - t0
            status = ampl.solve_result
            row = {"dataset": name, "seed": seed_tag, "c_bar_o": cbo,
                   "status": status, "solve_time": elapsed}
            if status in ("solved", "limit"):
                M = extract_M(ampl, d)
                stats = realized(M, d["G_ds"], d["mu_d"], d["mu_s"],
                                 d["pop_mean"])
                row.update({
                    "genetic_gain": stats["genetic_gain"],
                    "sires_used": stats["sires_used"],
                    "max_share_pct":
                        100.0 * stats["max_sire_use"] / stats["total_matings"],
                })
                print(f"  c_bar_o={cbo}: gain={stats['genetic_gain']:.4f} "
                      f"sires={stats['sires_used']} "
                      f"max_share={row['max_share_pct']:.0f}% "
                      f"({elapsed:.1f}s)")
            else:
                print(f"  c_bar_o={cbo}: {status} ({elapsed:.1f}s)")
            rows.append(row)
            flush()
        ampl.close()

    df = pd.DataFrame(rows)
    print(f"\nsaved -> {out_csv}")
    ok = df[df.status.isin(("solved", "limit"))]
    cliff = ok.groupby("dataset")["c_bar_o"].min()
    print("\ncliff location (most negative feasible c_bar_o on grid):")
    print(cliff.to_string())


if __name__ == "__main__":
    main()
