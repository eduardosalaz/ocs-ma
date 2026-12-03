"""One row per theta of the PIC audit: the numbers of Table S12 and Supporting text S9.

Joins results/pic_t5/*.csv with the Gurobi logs (certified bounds) and writes
results/pic_t5/pic_audit_summary.csv. Run from the repository root.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "pic_t5"
LOGS = ROOT / "results" / "logs"
N = 150


def tag(theta):
    return str(theta).replace(".", "p")


def incumbent_bound(name, pop_mean):
    """Last 'Best objective, best bound' of a Gurobi log, in gain units."""
    text = (LOGS / name).read_text(encoding="utf-8", errors="replace")
    inc, bound = re.findall(r"Best objective ([\d.e+-]+), best bound ([\d.e+-]+)", text)[-1]
    return float(inc) / N - pop_mean, float(bound) / N - pop_mean


def main():
    pop_mean = float(np.load(ROOT / "data" / "pic_t5.npz")["mu"].mean())
    leak = pd.read_csv(R / "f1_leakage_audit.csv").set_index("theta")
    clean = pd.read_csv(R / "f1_pareto_sweep.csv").set_index("theta")
    capped = pd.read_csv(R / "f1_capped_sweep.csv").set_index("theta")
    sparse = pd.read_csv(R / "f3_matched_rerun.csv").set_index("theta_grid")
    pairs = pd.read_csv(R / "pairset_restriction_audit.csv").set_index("theta")
    dense = pd.read_csv(R / "f3_dense_matched.csv").set_index("theta_grid")
    rows = []
    for th in leak.index:
        f1 = float(capped.loc[th, "genetic_gain"])
        inc, bound = incumbent_bound(f"pic_t5_f3_matched_{tag(th)}.log", pop_mean)
        row = {"theta": th, "dams_used": leak.loc[th, "dams_used"], "max_dam_use": leak.loc[th, "max_dam_use"],
               "dams_over_cap": leak.loc[th, "dams_over_cap"], "excess_matings": leak.loc[th, "excess_matings_over_cap"],
               "drift_pct": leak.loc[th, "overshoot_rel_pct"], "f1_clean_gain": clean.loc[th, "genetic_gain"],
               "f1_capped_gain": f1, "f1_capped_theta": capped.loc[th, "real_parental"],
               "f1_capped_max_dam_use": capped.loc[th, "max_dam_use"],
               "f3_sparse_status": sparse.loc[th, "status"], "f3_sparse_gain": sparse.loc[th, "f3_gain"],
               "f3_sparse_bound": bound, "f3_sparse_minus_f1_pct": 100 * (sparse.loc[th, "f3_gain"] - f1) / f1,
               "frontier_lp_feasible": bool(pairs.loc[th, "sparse_marginals_feasible"]),
               "off_frontier_matings": pairs.loc[th, "plan_matings_off_frontier"]}
        if th in dense.index:
            dinc, dbound = incumbent_bound(f"pic_t5_f3_dense_matched_ws_{tag(th)}.log", pop_mean)
            row.update(f3_dense_status=dense.loc[th, "status"], f3_dense_gain=dense.loc[th, "f3_dense_gain"],
                       f3_dense_bound=dbound, f3_dense_surplus=dense.loc[th, "f3_dense_gain"] - f1, f3_dense_ceiling=dbound - f1)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(R / "pic_audit_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(df.round(5).T.to_string())


if __name__ == "__main__":
    main()
