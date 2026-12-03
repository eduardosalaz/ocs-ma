"""F3-LEX Pareto sweep on a dataset .npz.

Closes the F3 free-axis problem by
running F3-sparse with a deterministic offspring tiebreaker.

Procedure per theta_p cell:
  1. Solve F3-sparse normally -> x_F3*, gain*
  2. Extract per-sire and per-dam mating counts (n_i^s, n_j^d) from x_F3*'s
     row/column sums.
  3. Solve a pure-ILP stage 2:  min sum_ij a_ij x_ij
     subject to sum_j x_ij = n_i^s, sum_i x_ij = n_j^d, x integer >= 0,
     respecting the per-dam cap that's already implicit in n_j^d.

By the F3-factors-through-w proposition, step 3 preserves F3's gain
while pulling pair_a down to its minimum achievable value given the
integer marginals F3 chose. The output is F3-LEX: F3's gain, F3-LEX's
pair_a, ready to compare head-to-head against F1-clean.

Usage:
    python scripts/crosspop/run_f3_lex_sweep_dataset.py data/mobps_field_500.npz \\
        --N 500 --kappa 3

For QTLMAS2010, supply data/qtlmas2010.npz.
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
    load_data, split_by_sex, per_dam_pareto_mask,
    realized_stats, solver_log_path,
)

ROOT = Path(__file__).resolve().parents[2]
THETA_VALUES = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]


def build_data(npz_path):
    data = load_data(npz_path)
    sex, mu, G = data["sex"], data["mu"], data["G"]
    pop_mean = float(mu.mean())
    n = len(sex)
    str_ids = [f"i{int(k)}" for k in data["ids"]]
    sire_pos, dam_pos = split_by_sex(sex)
    sire_ids = [str_ids[k] for k in sire_pos]
    dam_ids = [str_ids[k] for k in dam_pos]
    n_s, n_d = len(sire_ids), len(dam_ids)

    G_cross = G[np.ix_(sire_pos, dam_pos)]
    G_ds = G_cross.T
    mu_s = mu[sire_pos]
    mu_d = mu[dam_pos]

    keep = per_dam_pareto_mask(mu_s, G_cross)
    keep_idx = np.where(keep)
    pair_tuples = [(sire_ids[s], dam_ids[d]) for s, d in zip(*keep_idx)]
    n_kept = int(keep.sum())
    return dict(
        sex=sex, mu=mu, G=G, pop_mean=pop_mean, str_ids=str_ids, n=n,
        sire_pos=sire_pos, dam_pos=dam_pos,
        sire_ids=sire_ids, dam_ids=dam_ids, n_s=n_s, n_d=n_d,
        G_cross=G_cross, G_ds=G_ds, mu_s=mu_s, mu_d=mu_d,
        keep=keep, keep_idx=keep_idx, pair_tuples=pair_tuples, n_kept=n_kept,
    )


def setup_f3_sparse(d, N, kappa_d):
    a = AMPL()
    a.read(str(ROOT / "models" / "f3_joint_sparse.mod"))
    a.set["SIRES"] = d["sire_ids"]
    a.set["DAMS"]  = d["dam_ids"]
    a.set["PAIRS"] = d["pair_tuples"]
    a.param["mu_s"] = dict(zip(d["sire_ids"], d["mu_s"].tolist()))
    a.param["mu_d"] = dict(zip(d["dam_ids"], d["mu_d"].tolist()))
    df_A = pd.DataFrame(d["G"], index=d["str_ids"], columns=d["str_ids"])
    a.get_parameter("A").set_values(df_A)
    a.param["N"]     = N
    a.param["Cap_s"] = {s: N for s in d["sire_ids"]}
    a.param["Cap_d"] = {dd: kappa_d for dd in d["dam_ids"]}
    a.option["solver"] = "gurobi"
    return a


def extract_M(ampl, d):
    nz = ampl.get_data("{(i,j) in PAIRS: x[i,j] > 0.5} x[i,j]").to_pandas()
    nz.columns = ["x"]
    s_idx  = {s: i for i, s in enumerate(d["sire_ids"])}
    dd_idx = {ddx: i for i, ddx in enumerate(d["dam_ids"])}
    M = np.zeros((d["n_d"], d["n_s"]), dtype=int)
    for (s, ddx), r in nz.iterrows():
        M[dd_idx[ddx], s_idx[s]] = int(round(r["x"]))
    return M


def lex_stage2(d, M_f3, log_tag):
    """Given F3's mating matrix M (n_d x n_s), recompute via F1-clean stage 2.

    Marginals: n_i^s = column-sum of M, n_j^d = row-sum of M. Minimises
    sum a_ij x_ij subject to those equality constraints. The per-dam cap
    is implicit in M_f3's row sums (F3 already enforced it), so no
    extra constraint is needed here.
    """
    n_s_arr = M_f3.sum(axis=0)
    n_d_arr = M_f3.sum(axis=1)
    keep_s = n_s_arr > 0
    keep_d = n_d_arr > 0
    sire_idx_kept = np.where(keep_s)[0]
    dam_idx_kept  = np.where(keep_d)[0]
    sel_sires = [d["sire_ids"][k] for k in sire_idx_kept]
    sel_dams  = [d["dam_ids"][k]  for k in dam_idx_kept]
    n_s_dict  = {sel_sires[i]: int(n_s_arr[k])
                 for i, k in enumerate(sire_idx_kept)}
    n_d_dict  = {sel_dams[j]:  int(n_d_arr[k])
                 for j, k in enumerate(dam_idx_kept)}
    G_sub_sd  = d["G_cross"][np.ix_(sire_idx_kept, dam_idx_kept)]
    a_dict    = {(sel_sires[i], sel_dams[j]): float(G_sub_sd[i, j])
                 for i in range(len(sel_sires))
                 for j in range(len(sel_dams))}

    a2 = AMPL()
    a2.read(str(ROOT / "models" / "f1_ma.mod"))
    a2.set["SIRES_SEL"] = sel_sires
    a2.set["DAMS_SEL"]  = sel_dams
    a2.param["a"]      = a_dict
    a2.param["n_sire"] = n_s_dict
    a2.param["n_dam"]  = n_d_dict
    a2.option["solver"] = "highs"
    log = solver_log_path("f3_lex_stage2", log_tag)
    a2.option["highs_options"] = f"outlev=0 logfile={log}"
    t0 = time.time()
    a2.solve()
    elapsed = time.time() - t0
    if a2.solve_result != "solved":
        raise RuntimeError(f"stage 2 ILP failed: {a2.solve_result}")

    x_df = a2.get_variable("x").get_values().to_pandas()
    x_df.columns = ["x"]
    ss_idx = {s: i for i, s in enumerate(sel_sires)}
    dd_idx = {ddx: i for i, ddx in enumerate(sel_dams)}
    M_lex_local = np.zeros((len(sel_dams), len(sel_sires)), dtype=int)
    for (s, ddx), r in x_df.iterrows():
        v = int(round(r["x"]))
        if v > 0:
            M_lex_local[dd_idx[ddx], ss_idx[s]] = v

    # rehydrate to global (n_d x n_s)
    M_lex = np.zeros_like(M_f3)
    for i_local, k in enumerate(sire_idx_kept):
        for j_local, j_full in enumerate(dam_idx_kept):
            M_lex[j_full, k] = M_lex_local[j_local, i_local]
    return M_lex, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="path to dataset .npz")
    ap.add_argument("--N", type=int, default=None,
                    help="total matings (default: n_dams)")
    ap.add_argument("--kappa", type=int, default=3,
                    help="max matings per dam")
    ap.add_argument("--time-limit", type=int, default=1800,
                    help="per-cell Gurobi timelimit on F3-sparse solve")
    ap.add_argument("--thetas", type=float, nargs="+", default=THETA_VALUES,
                    help="theta_p sweep grid (default: full sweep)")
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem
    out_dir = ROOT / "results" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "f3_lex_sweep.csv"

    print(f"loading {npz_path}")
    d = build_data(npz_path)
    N = args.N or d["n_d"]
    print(f"  n={d['n']}  sires={d['n_s']}  dams={d['n_d']}  pairs={d['n_kept']:,}")
    print(f"  using N={N}, kappa_d={args.kappa}, theta sweep = {args.thetas}")

    rows = []

    def flush():
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    # build F3-sparse once
    print("\nbuilding F3-sparse model (one-time setup)")
    t0 = time.time()
    a3 = setup_f3_sparse(d, N, args.kappa)
    print(f"  setup: {time.time() - t0:.1f}s")

    for theta_p in args.thetas:
        print(f"\n--- F3 theta_p={theta_p} ---")
        log = solver_log_path(f"{dataset}_f3_lex", theta_p)
        a3.option["gurobi_options"] = (
            f"outlev=0 timelimit={args.time_limit} logfile={log}"
        )
        a3.param["theta"] = theta_p
        t0 = time.time()
        a3.solve()
        et_f3 = time.time() - t0
        if a3.solve_result not in ("solved", "limit"):
            print(f"  F3 FAILED: {a3.solve_result}")
            rows.append({"formulation": "F3-LEX", "theta_p": theta_p,
                         "status": a3.solve_result, "f3_time": et_f3})
            flush()
            continue

        M_f3 = extract_M(a3, d)
        stats_f3 = realized_stats(M_f3, d["G_ds"], d["mu_d"], d["mu_s"],
                                   d["pop_mean"])

        # realized parental from induced w
        w = np.zeros(d["n"])
        for k_local, pos in enumerate(d["sire_pos"]):
            w[pos] = M_f3[:, k_local].sum() / (2.0 * N)
        for k_local, pos in enumerate(d["dam_pos"]):
            w[pos] = M_f3[k_local, :].sum() / (2.0 * N)
        real_parental = 0.5 * float(w @ d["G"] @ w)

        print(f"  F3:    gain={stats_f3['genetic_gain']:.4f}  "
              f"pair_a={stats_f3['avg_pair_a']:.4f}  "
              f"sires={stats_f3['sires_used']}  ({et_f3:.1f}s)")

        # stage-2 lex
        try:
            M_lex, et_lex = lex_stage2(d, M_f3, f"{dataset}_{theta_p}")
        except RuntimeError as e:
            print(f"  stage 2 FAILED: {e}")
            rows.append({"formulation": "F3-LEX", "theta_p": theta_p,
                         "status": "stage2_failed", "f3_time": et_f3})
            flush()
            continue
        stats_lex = realized_stats(M_lex, d["G_ds"], d["mu_d"], d["mu_s"],
                                    d["pop_mean"])
        print(f"  LEX:   gain={stats_lex['genetic_gain']:.4f}  "
              f"pair_a={stats_lex['avg_pair_a']:.4f}  "
              f"sires={stats_lex['sires_used']}  ({et_lex:.2f}s)")

        # sanity: gains should match (factor-through-w prop)
        gain_diff = stats_lex["genetic_gain"] - stats_f3["genetic_gain"]
        if abs(gain_diff) > 1e-6:
            print(f"  WARNING: gain shifted by {gain_diff:+.6f} -- "
                  "row/col sums should preserve gain exactly.")

        rows.append({
            "formulation": "F3-LEX", "theta_p": theta_p,
            "status": a3.solve_result,
            "f3_time": et_f3, "lex_time": et_lex,
            "real_parental": real_parental,
            "F3_gain":   stats_f3["genetic_gain"],
            "F3_pair_a": stats_f3["avg_pair_a"],
            "F3_sires":  stats_f3["sires_used"],
            "LEX_gain":   stats_lex["genetic_gain"],
            "LEX_pair_a": stats_lex["avg_pair_a"],
            "LEX_sires":  stats_lex["sires_used"],
            "pair_a_drop": stats_lex["avg_pair_a"] - stats_f3["avg_pair_a"],
        })
        flush()

    df = pd.DataFrame(rows)
    print(f"\nsaved -> {csv_path}")
    if len(df):
        with pd.option_context("display.float_format", "{:.4f}".format,
                               "display.width", 200):
            print(df.to_string(index=False))


if __name__ == "__main__":
    main()
