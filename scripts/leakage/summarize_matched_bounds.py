"""Per-cell certified intervals for the matched F3 re-solves.

Joins results/f3_matched_rerun.csv (+ the extended pass and the dense
runs when present) with the Gurobi logs to report, per cell and in gain
units, the certified interval [incumbent, best bound] for F3's optimum
and the resulting interval for F3 minus F1-capped. A negative interval
upper end proves F1-capped's plan is infeasible for that F3 variant
(the pair-set restriction); the extended/dense columns then show how
each follow-up resolves it.

Usage:
    python scripts/leakage/summarize_matched_bounds.py

Saves:
    results/f3_matched_bounds.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage", "analysis")]  # shared helpers and cross-imported drivers
from summarize_solver_logs import summarise_log
from ocs_utils import load_data

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "results" / "logs"

DATASETS = {
    "qtlmas2010": ("data/qtlmas2010.npz", 150),
    "mobps_field_500": ("data/mobps_field_500.npz", 500),
    "mobps_nucleus_500": ("data/mobps_nucleus_500.npz", 500),
}


def theta_tag(theta):
    s = str(theta)
    if s.startswith("-"):
        s = "n" + s[1:]
    return s.replace(".", "p")


def log_bounds(name):
    p = LOGS / name
    if not p.exists():
        return None
    info = summarise_log(p)
    if "best_obj" in info and "best_bound" in info:
        return info
    return None


def main():
    pop_mean = {ds: float(load_data(ROOT / npz)["mu"].mean())
                for ds, (npz, _) in DATASETS.items()}
    n_matings = {ds: n for ds, (_, n) in DATASETS.items()}

    main_df = pd.read_csv(ROOT / "results" / "f3_matched_rerun.csv")
    ext_path = ROOT / "results" / "f3_matched_rerun_ext.csv"
    ext_df = pd.read_csv(ext_path) if ext_path.exists() else pd.DataFrame()
    dense_path = ROOT / "results" / "f3_dense_matched.csv"
    dense_df = (pd.read_csv(dense_path)
                if dense_path.exists() else pd.DataFrame())

    rows = []
    for _, r in main_df.iterrows():
        ds = r["dataset"]
        th = float(r["theta_grid"])
        N = n_matings[ds]
        pm = pop_mean[ds]
        f1_gain = float(r["f1_capped_gain"])
        row = {"dataset": ds, "theta_grid": th, "f1_capped_gain": f1_gain,
               "sparse_status": r["status"]}

        # main sparse pass: incumbent from CSV, bound from log
        if "f3_gain" in r and np.isfinite(r.get("f3_gain", np.nan)):
            row["f3_sparse_gain"] = float(r["f3_gain"])
        info = log_bounds(f"{ds}_f3_matched_{theta_tag(th)}.log")
        if info:
            row["f3_sparse_bound_gain"] = info["best_bound"] / N - pm
            row["diff_low"] = row.get("f3_sparse_gain", np.nan) - f1_gain
            row["diff_high"] = row["f3_sparse_bound_gain"] - f1_gain

        # extended pass overrides
        if len(ext_df):
            e = ext_df[(ext_df.dataset == ds)
                       & (np.isclose(ext_df.theta_grid.astype(float), th))]
            if len(e):
                e = e.iloc[-1]
                row["ext_status"] = e["status"]
                if np.isfinite(e.get("f3_gain", np.nan)):
                    row["f3_sparse_ext_gain"] = float(e["f3_gain"])
                info = log_bounds(f"{ds}_f3_matched_ext_{theta_tag(th)}.log")
                if info:
                    row["f3_sparse_ext_bound_gain"] = (
                        info["best_bound"] / N - pm)

        # best-of across sparse passes: max incumbent, min (tightest) bound
        incumbents = [row.get(k) for k in ("f3_sparse_gain",
                                           "f3_sparse_ext_gain")]
        incumbents = [v for v in incumbents if v is not None
                      and np.isfinite(v)]
        bounds = [row.get(k) for k in ("f3_sparse_bound_gain",
                                       "f3_sparse_ext_bound_gain")]
        bounds = [v for v in bounds if v is not None and np.isfinite(v)]
        if incumbents:
            row["f3_sparse_best_gain"] = max(incumbents)
            row["diff_low"] = row["f3_sparse_best_gain"] - f1_gain
        if bounds:
            row["f3_sparse_best_bound"] = min(bounds)
            row["diff_high"] = row["f3_sparse_best_bound"] - f1_gain

        # dense pass
        if len(dense_df):
            e = dense_df[(dense_df.dataset == ds)
                         & (np.isclose(dense_df.theta_grid.astype(float), th))]
            if len(e):
                e = e.iloc[-1]
                row["dense_status"] = e["status"]
                if np.isfinite(e.get("f3_dense_gain", np.nan)):
                    row["f3_dense_gain"] = float(e["f3_dense_gain"])
                    row["dense_certificate"] = bool(
                        e.get("certificate_reached", False))
        rows.append(row)

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "f3_matched_bounds.csv"
    df.to_csv(out, index=False)
    print(f"saved -> {out}")
    with pd.option_context("display.max_columns", None, "display.width", 250,
                           "display.float_format", "{:.4f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
