"""Does the per-dam Pareto pair set exclude the F1-capped plans?

The matched F3-sparse re-solves show Gurobi best bounds BELOW F1-capped's
gain on QTLMAS cells. Since Cap_d and theta are matched there, the only
remaining channel is the sparse pair set: F3-sparse only sees per-dam
Pareto-frontier pairs, while F1-capped's stage 2 allocates over the full
selected grid. This script quantifies that channel per cell:

  1. re-derives the F1-capped marginals (stage 1 capped QCQP + threshold
     + capped rounding, identical to run_f1_capped_sweep.py);
  2. re-solves stage 2 and counts how many matings the F1-capped plan
     places on pairs OUTSIDE the Pareto mask;
  3. solves a transportation LP over the sparse pairs with the F1-capped
     marginals: infeasible => w_F1 provably outside F3-sparse's w-space;
     feasible => reports the most negative pair_a achievable there;
  4. counts "stranded" dams (selected dams with no frontier pair to any
     selected sire), the direct cause of infeasibility when present.

Writes results/pairset_restriction_audit.csv.

Usage:
    python scripts/leakage/analyze_pairset_restriction.py
    python scripts/leakage/analyze_pairset_restriction.py --datasets qtlmas2010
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
THETA_VALUES = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
RHO = 1e-4

DATASETS = {
    "qtlmas2010": ("data/qtlmas2010.npz", 150),
    "mobps_field_500": ("data/mobps_field_500.npz", 500),
    "mobps_nucleus_500": ("data/mobps_nucleus_500.npz", 500),
    "pic_t5": ("data/pic_t5.npz", 150),  # real genotypes, run only on request
}


def audit_dataset(name, npz_rel, N, kappa, rows):
    print(f"\n=== {name} (N={N}) ===")
    d = build_data(ROOT / npz_rel)
    sex = d["sex"]
    G = d["G"]
    mu = d["mu"]
    str_ids = d["str_ids"]
    keep = d["keep"]                      # (n_s, n_d) Pareto mask
    pos_to_s = {int(p): k for k, p in enumerate(d["sire_pos"])}
    pos_to_d = {int(p): k for k, p in enumerate(d["dam_pos"])}
    capped_csv = pd.read_csv(ROOT / "results" / name / "f1_capped_sweep.csv")
    capped_gain = {round(float(r["theta"]), 6): float(r["genetic_gain"])
                   for _, r in capped_csv.iterrows()
                   if r["status"] == "solved"}

    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs_capped.mod"))
    a1.set["SIRES"] = d["sire_ids"]
    a1.set["DAMS"] = d["dam_ids"]
    a1.param["mu"] = dict(zip(str_ids, mu.tolist()))
    a1.get_parameter("A").set_values(
        pd.DataFrame(G, index=str_ids, columns=str_ids))
    a1.param["w_ub"] = {**{s: 0.5 for s in d["sire_ids"]},
                        **{dd: kappa / (2.0 * N) for dd in d["dam_ids"]}}
    a1.option["solver"] = "gurobi"

    for theta in THETA_VALUES:
        log = solver_log_path(f"{name}_pairset_stage1", theta)
        a1.option["gurobi_options"] = f"outlev=0 timelimit=600 logfile={log}"
        a1.param["c_bar"] = 2.0 * theta
        t0 = time.time()
        a1.solve()
        if a1.solve_result != "solved":
            print(f"  theta={theta}: stage1 {a1.solve_result}, skipped")
            continue
        w_df = a1.get_variable("w").get_values().to_pandas()
        w_df.columns = ["c"]
        c = w_df["c"].reindex(str_ids).to_numpy()
        c_post = threshold_and_renormalize(c, sex, RHO)
        sel_s = np.where((sex == 1) & (c_post > 0))[0]
        sel_d = np.where((sex == 0) & (c_post > 0))[0]
        n_s_int = round_to_target(c_post[sel_s] * 2.0 * N, N)
        n_d_int = round_to_target_capped(c_post[sel_d] * 2.0 * N, N, kappa)
        keep_s = sel_s[n_s_int > 0]
        keep_d = sel_d[n_d_int > 0]
        n_s_int = n_s_int[n_s_int > 0]
        n_d_int = n_d_int[n_d_int > 0]

        # sanity: reproduce the published capped gain from marginals
        gain = (float(mu[keep_s] @ n_s_int + mu[keep_d] @ n_d_int)
                / (2.0 * N)) - d["pop_mean"]
        pub = capped_gain.get(round(theta, 6), np.nan)
        if not np.isclose(gain, pub, atol=1e-6):
            print(f"  theta={theta}: WARNING marginal gain {gain:.6f} != "
                  f"published capped gain {pub:.6f} (nondeterministic "
                  f"stage 1?); results still valid for these marginals")

        s_local = np.array([pos_to_s[int(p)] for p in keep_s])
        d_local = np.array([pos_to_d[int(p)] for p in keep_d])
        keep_sub = keep[np.ix_(s_local, d_local)]     # allowed mask, selected

        # stranded dams: no frontier pair to any selected sire
        stranded = int((~keep_sub.any(axis=0)).sum())

        # (2) F1-capped plan's off-frontier usage: re-solve stage 2
        sel_sires_c = [str_ids[k] for k in keep_s]
        sel_dams_c = [str_ids[k] for k in keep_d]
        G_sub_sd = G[np.ix_(keep_s, keep_d)]
        a2 = AMPL()
        a2.read(str(ROOT / "models" / "f1_ma.mod"))
        a2.set["SIRES_SEL"] = sel_sires_c
        a2.set["DAMS_SEL"] = sel_dams_c
        a2.param["a"] = {(s, dd): float(G_sub_sd[i, j])
                         for i, s in enumerate(sel_sires_c)
                         for j, dd in enumerate(sel_dams_c)}
        a2.param["n_sire"] = dict(zip(sel_sires_c, n_s_int.tolist()))
        a2.param["n_dam"] = dict(zip(sel_dams_c, n_d_int.tolist()))
        a2.option["solver"] = "highs"
        a2.option["highs_options"] = "outlev=0"
        a2.solve()
        off_frontier_matings = np.nan
        if a2.solve_result == "solved":
            x_df = a2.get_variable("x").get_values().to_pandas()
            x_df.columns = ["x"]
            ssi = {s: i for i, s in enumerate(sel_sires_c)}
            ddi = {dd: j for j, dd in enumerate(sel_dams_c)}
            M_sd = np.zeros((len(sel_sires_c), len(sel_dams_c)), dtype=int)
            for (s, dd), r in x_df.iterrows():
                v = int(round(r["x"]))
                if v > 0:
                    M_sd[ssi[s], ddi[dd]] = v
            off_frontier_matings = int(M_sd[~keep_sub].sum())
        a2.close()

        # (3) transportation LP over sparse pairs at F1-capped marginals
        allowed = [(sel_sires_c[i], sel_dams_c[j])
                   for i, j in zip(*np.where(keep_sub))]
        sparse_feasible = False
        min_pair_a_sparse = np.nan
        if stranded == 0 and allowed:
            a3 = AMPL()
            a3.read(str(ROOT / "models" / "pairset_feasibility.mod"))
            a3.set["SIRES_SEL"] = sel_sires_c
            a3.set["DAMS_SEL"] = sel_dams_c
            a3.set["ALLOWED"] = allowed
            a3.param["a"] = {(sel_sires_c[i], sel_dams_c[j]):
                             float(G_sub_sd[i, j])
                             for i, j in zip(*np.where(keep_sub))}
            a3.param["n_sire"] = dict(zip(sel_sires_c, n_s_int.tolist()))
            a3.param["n_dam"] = dict(zip(sel_dams_c, n_d_int.tolist()))
            a3.option["solver"] = "highs"
            a3.option["highs_options"] = "outlev=0"
            a3.solve()
            if a3.solve_result == "solved":
                sparse_feasible = True
                min_pair_a_sparse = (
                    a3.get_objective("Offspring_Sum").value() / N)
            a3.close()

        rows.append({
            "dataset": name, "theta": theta,
            "n_sel_sires": len(sel_sires_c), "n_sel_dams": len(sel_dams_c),
            "allowed_pairs": len(allowed),
            "full_grid_pairs": len(sel_sires_c) * len(sel_dams_c),
            "stranded_dams": stranded,
            "plan_matings_off_frontier": off_frontier_matings,
            "plan_share_off_frontier":
                (off_frontier_matings / N
                 if np.isfinite(off_frontier_matings) else np.nan),
            "sparse_marginals_feasible": sparse_feasible,
            "min_pair_a_sparse": min_pair_a_sparse,
            "f1_capped_gain": pub,
            "stage1_time": round(time.time() - t0, 1),
        })
        feas = "FEASIBLE" if sparse_feasible else "INFEASIBLE"
        print(f"  theta={theta}: off-frontier matings="
              f"{off_frontier_matings}/{N}  stranded_dams={stranded}  "
              f"sparse marginals {feas}"
              + (f"  min_pair_a={min_pair_a_sparse:.4f}"
                 if sparse_feasible else ""))
    a1.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["qtlmas2010", "mobps_field_500", "mobps_nucleus_500"])
    ap.add_argument("--out", default=None, help="output CSV (default results/pairset_restriction_audit.csv)")
    ap.add_argument("--kappa", type=int, default=3)
    args = ap.parse_args()

    rows = []
    for name in args.datasets:
        npz_rel, N = DATASETS[name]
        audit_dataset(name, npz_rel, N, args.kappa, rows)

    df = pd.DataFrame(rows)
    out = Path(args.out).resolve() if args.out else ROOT / "results" / "pairset_restriction_audit.csv"
    df.to_csv(out, index=False)
    print(f"\nsaved -> {out}")
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
