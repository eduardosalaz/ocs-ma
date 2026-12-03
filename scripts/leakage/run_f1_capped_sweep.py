"""F1-clean-capped Pareto sweep: sequential pipeline with Cap_d respected.

Referee step 2 (constraint-leakage rewrite). Identical to
run_f1_pareto_sweep_dataset.py except the pipeline respects the dam
capacity that F2-F5 enforce on integer matings:

  - stage 1 solves the capped QCQP (f1_ocs_capped.mod) with
    w_ub[dam] = kappa / (2N), w_ub[sire] = Cap_s / (2N) = 0.5;
  - the rounding step is cap-respecting (round_to_target_capped), so
    no dam receives more than kappa matings.

By construction the resulting plan is feasible for F3 at theta equal
to its own realised parental coancestry (modulo the sparse pair-set
heuristic), so a fully solved F3 must match or beat it (Proposition 1).

Usage:
    python scripts/leakage/run_f1_capped_sweep.py data/qtlmas2010.npz --N 150
    python scripts/leakage/run_f1_capped_sweep.py data/mobps_field_500.npz --N 500

Saves:
    results/<dataset>/f1_capped_sweep.csv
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
    round_to_target, round_to_target_capped, realized_stats,
    solver_log_path,
)

ROOT = Path(__file__).resolve().parents[2]
import os as _os
THETA_VALUES = ([float(_x) for _x in _os.environ["OCS_THETAS"].split(",")] if _os.environ.get("OCS_THETAS")
          else [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03])  # OCS_THETAS overrides the grid (floor-share design, round 5)
RHO = 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="path to dataset .npz")
    ap.add_argument("--N", type=int, default=None,
                    help="total matings (default: n_dams)")
    ap.add_argument("--kappa", type=int, default=3,
                    help="max matings per dam (enforced in stage 1 box "
                         "constraints and in the rounding step)")
    ap.add_argument("--time-limit", type=int, default=1800,
                    help="per-solve Gurobi/HiGHS timelimit (seconds)")
    ap.add_argument("--tag", default="", help="suffix for the results folder, e.g. cap1 -> results/<dataset>_cap1 (keeps runs with another --kappa apart)")
    ap.add_argument("--sire-cap", type=int, default=0, help="max matings per sire (0 = no limit)")
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem
    if args.tag:
        dataset = f"{dataset}_{args.tag}"
    out_dir = ROOT / "results" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "f1_capped_sweep.csv"

    print(f"loading {npz_path}")
    d = load_data(npz_path)
    sex, mu, G = d["sex"], d["mu"], d["G"]
    pop_mean = float(mu.mean())
    n = len(sex)
    str_ids = [f"i{int(k)}" for k in d["ids"]]

    sire_pos, dam_pos = split_by_sex(sex)
    sire_ids = [str_ids[k] for k in sire_pos]
    dam_ids = [str_ids[k] for k in dam_pos]
    N = args.N or len(dam_ids)
    kappa = args.kappa
    scap = args.sire_cap or N
    print(f"  n={n}  sires={len(sire_ids)}  dams={len(dam_ids)}  "
          f"pop_mean={pop_mean:.4f}")
    print(f"  N={N}, kappa_d={kappa} (ENFORCED), theta sweep = {THETA_VALUES}")

    rows = []

    def flush():
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    print("\nbuilding F1 stage 1 capped (QCQP) once")
    t0 = time.time()
    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs_capped.mod"))
    a1.set["SIRES"] = sire_ids
    a1.set["DAMS"] = dam_ids
    a1.param["mu"] = dict(zip(str_ids, mu.tolist()))
    a1.get_parameter("A").set_values(
        pd.DataFrame(G, index=str_ids, columns=str_ids))
    dam_ub = kappa / (2.0 * N)
    a1.param["w_ub"] = {**{s: min(0.5, scap / (2.0 * N)) for s in sire_ids},
                        **{dd: dam_ub for dd in dam_ids}}
    a1.option["solver"] = "gurobi"
    print(f"  setup time: {time.time() - t0:.1f}s  (dam w_ub = {dam_ub:.6f})")

    for theta in THETA_VALUES:
        print(f"\n--- F1-capped theta={theta} ---")
        log = solver_log_path(f"{dataset}_f1_capped_sweep", theta)
        a1.option["gurobi_options"] = (
            f"outlev=0 timelimit={args.time_limit} logfile={log}"
        )
        a1.param["c_bar"] = 2.0 * theta
        t0 = time.time()
        a1.solve()
        et1 = time.time() - t0

        if a1.solve_result != "solved":
            print(f"  stage1 FAILED: {a1.solve_result}")
            rows.append({"formulation": "F1-capped", "theta": theta,
                         "status": f"stage1_{a1.solve_result}",
                         "stage1_time": et1})
            flush()
            continue

        w_df = a1.get_variable("w").get_values().to_pandas()
        w_df.columns = ["c"]
        c = w_df["c"].reindex(str_ids).to_numpy()
        c_post = threshold_and_renormalize(c, sex, RHO)
        if c_post[sex == 1].sum() <= 0 or c_post[sex == 0].sum() <= 0:
            print("  stage1 produced empty selection")
            rows.append({"formulation": "F1-capped", "theta": theta,
                         "status": "stage1_empty", "stage1_time": et1})
            flush()
            continue

        sel_s = np.where((sex == 1) & (c_post > 0))[0]
        sel_d = np.where((sex == 0) & (c_post > 0))[0]
        print(f"  stage1: {et1:.1f}s, sel sires={len(sel_s)} dams={len(sel_d)}")

        # Cap-respecting largest-residual rounding.
        try:
            n_s_int = (round_to_target_capped(c_post[sel_s] * 2.0 * N, N, scap) if args.sire_cap
                       else round_to_target(c_post[sel_s] * 2.0 * N, N))
            n_d_int = round_to_target_capped(c_post[sel_d] * 2.0 * N, N, kappa)
        except ValueError as e:
            print(f"  rounding FAILED: {e}")
            rows.append({"formulation": "F1-capped", "theta": theta,
                         "status": "rounding_infeasible", "stage1_time": et1})
            flush()
            continue

        keep_s = n_s_int > 0
        keep_d = n_d_int > 0
        sire_pos_kept = sel_s[keep_s]
        dam_pos_kept = sel_d[keep_d]
        sel_sires_c = [str_ids[k] for k in sire_pos_kept]
        sel_dams_c = [str_ids[k] for k in dam_pos_kept]
        n_s_dict = dict(zip(sel_sires_c, n_s_int[keep_s].tolist()))
        n_d_dict = dict(zip(sel_dams_c, n_d_int[keep_d].tolist()))

        # Realised parental coancestry of the integer plan (marginals only).
        w_int = np.zeros(n)
        w_int[sire_pos_kept] = n_s_int[keep_s] / (2.0 * N)
        w_int[dam_pos_kept] = n_d_int[keep_d] / (2.0 * N)
        real_parental = 0.5 * float(w_int @ G @ w_int)

        # Stage 2 ILP (unchanged: equality marginals, min offspring a).
        G_sub_sd = G[np.ix_(sire_pos_kept, dam_pos_kept)]
        a2 = AMPL()
        a2.read(str(ROOT / "models" / "f1_ma.mod"))
        a2.set["SIRES_SEL"] = sel_sires_c
        a2.set["DAMS_SEL"] = sel_dams_c
        a2.param["a"] = {(s, dd): float(G_sub_sd[i, j])
                         for i, s in enumerate(sel_sires_c)
                         for j, dd in enumerate(sel_dams_c)}
        a2.param["n_sire"] = n_s_dict
        a2.param["n_dam"] = n_d_dict
        log2 = solver_log_path(f"{dataset}_f1_capped_ma", theta)
        a2.option["solver"] = "highs"
        a2.option["highs_options"] = (
            f"outlev=0 timelimit={args.time_limit} logfile={log2}"
        )
        t0 = time.time()
        a2.solve()
        et2 = time.time() - t0
        if a2.solve_result != "solved":
            print(f"  stage2 FAILED: {a2.solve_result}")
            rows.append({"formulation": "F1-capped", "theta": theta,
                         "status": f"stage2_{a2.solve_result}",
                         "stage1_time": et1, "stage2_time": et2})
            flush()
            continue

        x_df = a2.get_variable("x").get_values().to_pandas()
        x_df.columns = ["x"]
        ss_idx = {s: i for i, s in enumerate(sel_sires_c)}
        dd_idx = {ddx: i for i, ddx in enumerate(sel_dams_c)}
        M = np.zeros((len(sel_dams_c), len(sel_sires_c)), dtype=int)
        for (s, ddx), r in x_df.iterrows():
            v = int(round(r["x"]))
            if v > 0:
                M[dd_idx[ddx], ss_idx[s]] = v

        stats = realized_stats(M, G_sub_sd.T, mu[dam_pos_kept],
                               mu[sire_pos_kept], pop_mean)
        max_dam_use = int(M.sum(axis=1).max())
        rows.append({
            "formulation": "F1-capped", "theta": theta, "status": "solved",
            "stage1_time": et1, "stage2_time": et2,
            "real_parental": real_parental,
            "stage1_obj_muTc": float(a1.get_objective("Genetic_Gain").value()),
            "n_sel_sires": len(sel_sires_c),
            "n_sel_dams": len(sel_dams_c),
            "max_dam_use": max_dam_use,
            "kappa_d": kappa,
            **stats,
        })
        flush()
        assert max_dam_use <= kappa, "cap violated despite capped pipeline"
        print(f"  stage2: {et2:.1f}s")
        print(f"  gain={stats['genetic_gain']:.4f}  "
              f"pair_a={stats['avg_pair_a']:.4f}  "
              f"parental={real_parental:.6f}  "
              f"sires={stats['sires_used']}  max_dam={max_dam_use}")
    a1.close()

    df = pd.DataFrame(rows)
    print(f"\nsaved -> {csv_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
