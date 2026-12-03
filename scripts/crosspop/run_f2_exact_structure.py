"""F2 feasibility floor and exact (zero-gap) plan structure.

Two checks on the F2 findings of the cross-population study.

1. Feasibility floor. With no per-sire cap, the lowest attainable mean
   pair relationship is closed-form: each dam's best partner is the sire
   with the smallest G_ij, and the plan fills the ceil(N / Cap_d) dams
   with the smallest such minima at Cap_d matings each. F2 is feasible
   at c_bar_o exactly when c_bar_o is at or above this floor, so the
   floor locates the feasibility cliff without reference to a grid.

2. Exact structure. The standard sweeps stop at the default relative MIP
   gap of 1e-4. That tolerance is negligible for gain but not for the
   number of sires a plan uses at loose bounds, where many plans lie
   within the gap. Every feasible (dataset, c_bar_o) cell is re-solved
   here with the gap set to zero.

Usage:
    python scripts/crosspop/run_f2_exact_structure.py

Writes results/f2_feasibility_floor.csv and results/f2_exact_structure.csv
(resume-safe: existing (dataset, c_bar_o) rows are skipped). Each solved row
also records the realised parental coancestry 0.5 w'Gw of the plan.
"""
from pathlib import Path
import glob
import math
import time
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import solver_log_path
from run_pareto_sweep_dataset import build_data, setup_f2, extract_M, realized

ROOT = Path(__file__).resolve().parents[2]
CBAR_O_VALUES = [-0.15, -0.12, -0.10, -0.07, -0.04, 0.0]
KAPPA = 3


def datasets():
    out = [("qtlmas2010", 150), ("mobps_field_500", 500), ("mobps_nucleus_500", 500)]
    for structure in ("field_500", "nucleus_500"):
        for p in sorted(glob.glob(str(ROOT / "data" / f"mobps_{structure}_s*.npz"))):
            out.append((Path(p).stem, 500))
    out.append(("pic_t5", 150))
    return out


def feasibility_floor(G_ds, N, kappa):
    """Lowest attainable (1/N) sum G_ij x_ij under the dam cap, no sire cap.

    G_ds is dams x sires."""
    best = np.sort(G_ds.min(axis=1))
    full, rem = divmod(N, kappa)
    total = kappa * best[:full].sum() + (rem * best[full] if rem else 0.0)
    return float(total / N), int(math.ceil(N / kappa))


def main():
    floor_csv = ROOT / "results" / "f2_feasibility_floor.csv"
    out_csv = ROOT / "results" / "f2_exact_structure.csv"
    rows, done = [], set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = {(r["dataset"], round(float(r["c_bar_o"]), 4)) for r in rows}
        print(f"resume: {len(done)} cells done")
    floors = []

    for name, N in datasets():
        npz = ROOT / "data" / f"{name}.npz"
        if not npz.exists():
            print(f"skip {name}: npz missing")
            continue
        d = build_data(npz)
        floor, n_dams = feasibility_floor(d["G_ds"], N, KAPPA)
        floors.append({"dataset": name, "N": N, "cap_d": KAPPA, "dams_needed": n_dams,
                       "floor_abar": floor})
        print(f"\n=== {name} (N={N}) floor = {floor:.4f} ===")
        todo = [c for c in CBAR_O_VALUES if (name, round(c, 4)) not in done]
        if not todo:
            continue
        ampl = setup_f2(d, N, KAPPA)
        ampl.option["solver"] = "gurobi"
        for cbo in todo:
            row = {"dataset": name, "N": N, "c_bar_o": cbo}
            if cbo < floor - 1e-9:
                row["status"] = "infeasible_by_floor"
                print(f"  c_bar_o={cbo}: below the floor, infeasible")
                rows.append(row)
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                continue
            log = solver_log_path(f"{name}_f2_exact", cbo)
            ampl.option["gurobi_options"] = (
                f"outlev=0 mipgap=0 mipgapabs=0 timelimit=600 logfile={log}")
            ampl.param["c_bar"] = cbo
            t0 = time.time()
            ampl.solve()
            row["solve_time"] = time.time() - t0
            row["status"] = ampl.solve_result
            if row["status"] in ("solved", "limit"):
                M = extract_M(ampl, d)
                st = realized(M, d["G_ds"], d["mu_d"], d["mu_s"], d["pop_mean"])
                # realised parental coancestry 0.5 w'Gw of the plan (M is dams x sires)
                w = np.zeros(d["n"])
                w[d["sire_pos"]] = M.sum(axis=0) / (2.0 * N)
                w[d["dam_pos"]] = M.sum(axis=1) / (2.0 * N)
                row["real_parental"] = 0.5 * float(w @ d["G"] @ w)
                row.update({
                    "genetic_gain": st["genetic_gain"],
                    "avg_pair_a": st["avg_pair_a"],
                    "sires_used": st["sires_used"],
                    "max_sire_use": st["max_sire_use"],
                    "max_share_pct": 100.0 * st["max_sire_use"] / st["total_matings"],
                    "bound_active": bool(st["avg_pair_a"] > cbo - 1e-4),
                })
                print(f"  c_bar_o={cbo}: {row['status']} gain={st['genetic_gain']:.4f} "
                      f"abar={st['avg_pair_a']:.4f} theta_p={row['real_parental']:.4f} sires={st['sires_used']} "
                      f"max_share={row['max_share_pct']:.0f}% ({row['solve_time']:.1f}s)")
            else:
                print(f"  c_bar_o={cbo}: {row['status']}")
            rows.append(row)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        ampl.close()

    pd.DataFrame(floors).to_csv(floor_csv, index=False)
    print(f"\nsaved -> {floor_csv}\nsaved -> {out_csv}")


if __name__ == "__main__":
    main()
