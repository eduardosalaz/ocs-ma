"""F1 (sequential) Pareto sweep over theta on a generic dataset .npz.

Solves F1 stage 1 (continuous QCQP) at each theta in a sweep grid,
followed by F1-clean stage 2 (pure ILP). Companion to
run_pareto_sweep_dataset.py (F2/F3) so the three-panel cross-population
Pareto figure has a sequential-pipeline anchor.

Usage:
    python scripts/crosspop/run_f1_pareto_sweep_dataset.py data/mobps_field_500.npz \\
        --N 500 --kappa 3

Saves:
    results/<dataset>/f1_pareto_sweep.csv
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
    load_data, split_by_sex, threshold_and_renormalize,
    round_to_target, realized_stats, solver_log_path,
)

ROOT = Path(__file__).resolve().parents[2]
THETA_VALUES = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
RHO = 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="path to dataset .npz")
    ap.add_argument("--N", type=int, default=None,
                    help="total matings (default: n_dams)")
    ap.add_argument("--kappa", type=int, default=3,
                    help="max matings per dam (informational only: the "
                         "uncapped F1-clean pipeline does not enforce it, "
                         "which is the dam-cap leakage audited in "
                         "scripts/leakage/audit_f1_leakage.py; use "
                         "scripts/leakage/run_f1_capped_sweep.py for a "
                         "cap-respecting pipeline)")
    ap.add_argument("--time-limit", type=int, default=1800,
                    help="per-solve Gurobi/HiGHS timelimit (seconds)")
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem
    out_dir = ROOT / "results" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "f1_pareto_sweep.csv"

    print(f"loading {npz_path}")
    d = load_data(npz_path)
    sex, mu, G = d["sex"], d["mu"], d["G"]
    pop_mean = float(mu.mean())
    n = len(sex)
    str_ids = [f"i{int(k)}" for k in d["ids"]]

    sire_pos, dam_pos = split_by_sex(sex)
    sire_ids = [str_ids[k] for k in sire_pos]
    dam_ids = [str_ids[k] for k in dam_pos]
    n_s, n_d = len(sire_ids), len(dam_ids)
    N = args.N or n_d
    print(f"  n={n}  sires={n_s}  dams={n_d}  pop_mean={pop_mean:.4f}")
    print(f"  N={N}, kappa_d={args.kappa}, theta sweep = {THETA_VALUES}")

    rows = []

    def flush():
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    # -----------------------------------------------------------------
    # Build F1 stage 1 once; reuse across the theta sweep.
    # -----------------------------------------------------------------
    print("\nbuilding F1 stage 1 (QCQP) once")
    t0 = time.time()
    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs.mod"))
    a1.set["SIRES"] = sire_ids
    a1.set["DAMS"] = dam_ids
    a1.param["mu"] = dict(zip(str_ids, mu.tolist()))
    df_G = pd.DataFrame(G, index=str_ids, columns=str_ids)
    a1.get_parameter("A").set_values(df_G)
    a1.option["solver"] = "gurobi"
    print(f"  setup time: {time.time() - t0:.1f}s")

    # -----------------------------------------------------------------
    # Sweep
    # -----------------------------------------------------------------
    for theta in THETA_VALUES:
        print(f"\n--- F1 theta={theta} ---")
        log = solver_log_path(f"{dataset}_f1_sweep", theta)
        a1.option["gurobi_options"] = (
            f"outlev=0 timelimit={args.time_limit} logfile={log}"
        )
        a1.param["c_bar"] = 2.0 * theta
        t0 = time.time()
        a1.solve()
        et1 = time.time() - t0

        if a1.solve_result != "solved":
            print(f"  stage1 FAILED: {a1.solve_result}")
            rows.append({
                "formulation": "F1-clean", "theta": theta,
                "status": f"stage1_{a1.solve_result}",
                "stage1_time": et1, "stage2_time": None,
            })
            flush()
            continue

        w_df = a1.get_variable("w").get_values().to_pandas()
        w_df.columns = ["c"]
        c = w_df["c"].reindex(str_ids).to_numpy()
        c_post = threshold_and_renormalize(c, sex, RHO)
        sum_s = float(c_post[sex == 1].sum())
        sum_d = float(c_post[sex == 0].sum())
        if sum_s <= 0 or sum_d <= 0:
            # stage 1 returned all-zero contributions for one sex
            # (very tight theta); skip stage 2.
            print(f"  stage1 produced empty selection: sum_s={sum_s} sum_d={sum_d}")
            rows.append({
                "formulation": "F1-clean", "theta": theta,
                "status": "stage1_empty", "stage1_time": et1,
                "stage2_time": None,
            })
            flush()
            continue

        sel_mask_s = (sex == 1) & (c_post > 0)
        sel_mask_d = (sex == 0) & (c_post > 0)
        sire_pos_sel = np.where(sel_mask_s)[0]
        dam_pos_sel = np.where(sel_mask_d)[0]
        sel_sires = [str_ids[k] for k in sire_pos_sel]
        sel_dams = [str_ids[k] for k in dam_pos_sel]
        print(f"  stage1: {et1:.1f}s, sel sires={len(sel_sires)} "
              f"dams={len(sel_dams)}")

        # -- Largest-residual integer rounding --
        raw_s = c_post[sire_pos_sel] * 2.0 * N
        raw_d = c_post[dam_pos_sel] * 2.0 * N
        n_s_int = round_to_target(raw_s, N)
        n_d_int = round_to_target(raw_d, N)

        keep_s = n_s_int > 0
        keep_d = n_d_int > 0
        sel_sires_c = [sel_sires[i] for i in np.where(keep_s)[0]]
        sel_dams_c  = [sel_dams[i]  for i in np.where(keep_d)[0]]
        n_s_dict = {sel_sires_c[k]: int(n_s_int[keep_s][k])
                    for k in range(len(sel_sires_c))}
        n_d_dict = {sel_dams_c[k]: int(n_d_int[keep_d][k])
                    for k in range(len(sel_dams_c))}

        # G submatrices for selected animals
        sire_pos_kept = sire_pos_sel[keep_s]
        dam_pos_kept  = dam_pos_sel[keep_d]
        G_sub_sd = G[np.ix_(sire_pos_kept, dam_pos_kept)]
        a_dict = {(s, dd): float(G_sub_sd[i, j])
                  for i, s in enumerate(sel_sires_c)
                  for j, dd in enumerate(sel_dams_c)}

        # -- F1-clean stage 2 (pure ILP) --
        a2 = AMPL()
        a2.read(str(ROOT / "models" / "f1_ma.mod"))
        a2.set["SIRES_SEL"] = sel_sires_c
        a2.set["DAMS_SEL"] = sel_dams_c
        a2.param["a"] = a_dict
        a2.param["n_sire"] = n_s_dict
        a2.param["n_dam"]  = n_d_dict
        log2 = solver_log_path(f"{dataset}_f1_clean", theta)
        a2.option["solver"] = "highs"
        a2.option["highs_options"] = (
            f"outlev=0 timelimit={args.time_limit} logfile={log2}"
        )
        t0 = time.time()
        a2.solve()
        et2 = time.time() - t0

        if a2.solve_result != "solved":
            print(f"  stage2 FAILED: {a2.solve_result}")
            rows.append({
                "formulation": "F1-clean", "theta": theta,
                "status": f"stage2_{a2.solve_result}",
                "stage1_time": et1, "stage2_time": et2,
            })
            flush()
            continue

        # Build M (n_dams_sel x n_sires_sel) and compute realised stats
        x_df = a2.get_variable("x").get_values().to_pandas()
        x_df.columns = ["x"]
        ss_idx = {s: i for i, s in enumerate(sel_sires_c)}
        dd_idx = {ddx: i for i, ddx in enumerate(sel_dams_c)}
        M = np.zeros((len(sel_dams_c), len(sel_sires_c)), dtype=int)
        for (s, ddx), r in x_df.iterrows():
            v = int(round(r["x"]))
            if v > 0:
                M[dd_idx[ddx], ss_idx[s]] = v

        mu_s_kept = mu[sire_pos_kept]
        mu_d_kept = mu[dam_pos_kept]
        G_sub_ds  = G_sub_sd.T
        stats = realized_stats(M, G_sub_ds, mu_d_kept, mu_s_kept, pop_mean)

        # Realised parental coancestry on the FULL population's w
        # (sires not selected get w = 0).
        w_real = np.zeros(n)
        for k_local, pos in enumerate(sire_pos_kept):
            w_real[pos] = M[:, k_local].sum() / (2.0 * N)
        for k_local, pos in enumerate(dam_pos_kept):
            w_real[pos] = M[k_local, :].sum() / (2.0 * N)
        real_parental = 0.5 * float(w_real @ G @ w_real)

        rows.append({
            "formulation": "F1-clean", "theta": theta,
            "status": "solved",
            "stage1_time": et1, "stage2_time": et2,
            "real_parental": real_parental,
            "stage1_obj_muTc": float(a1.get_objective("Genetic_Gain").value()),
            "n_sel_sires": len(sel_sires_c),
            "n_sel_dams":  len(sel_dams_c),
            **stats,
        })
        flush()
        print(f"  stage2: {et2:.1f}s")
        print(f"  gain={stats['genetic_gain']:.4f}  "
              f"pair_a={stats['avg_pair_a']:.4f}  "
              f"parental={real_parental:.6f}  "
              f"sires={stats['sires_used']}")

    df = pd.DataFrame(rows)
    print(f"\nsaved -> {csv_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
