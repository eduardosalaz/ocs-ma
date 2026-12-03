"""F4-sparse on QTLMAS2010: F4 (both constraints) with Pareto pair preprocessing.

Same MIQCQP as F4 but x is restricted to ~14K pairs from preprocessing
instead of the full 2.6M Cartesian. Both the linear offspring and quadratic
parental constraints stay active. Defaults: theta_p = 0.01, c_bar_o = -0.05.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from amplpy import AMPL

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import load_data, split_by_sex, solver_log_path

ROOT = Path(__file__).resolve().parents[2]
NPZ_DATA = ROOT / "data" / "qtlmas2010.npz"
NPZ_PAIRS = ROOT / "results" / "preprocessing_pairs.npz"
RESULTS = ROOT / "results"

N_MATINGS = 150
KAPPA_D = 3
THETA_P = 0.01
C_BAR_O = -0.05


def main():
    print(f"loading {NPZ_DATA.name}")
    data = load_data(NPZ_DATA)
    sex, mu, G = data["sex"], data["mu"], data["G"]
    pop_mean = float(mu.mean())
    str_ids = [str(int(i)) for i in data["ids"]]
    n = len(str_ids)

    sire_pos, dam_pos = split_by_sex(sex)
    sire_ids = [str_ids[k] for k in sire_pos]
    dam_ids = [str_ids[k] for k in dam_pos]
    n_s, n_d = len(sire_ids), len(dam_ids)

    G_cross = G[np.ix_(sire_pos, dam_pos)]
    G_ds = G_cross.T
    mu_s = mu[sire_pos]
    mu_d = mu[dam_pos]

    print(f"loading {NPZ_PAIRS.name}")
    pp = np.load(NPZ_PAIRS)
    keep = pp["keep"]
    n_kept = int(keep.sum())
    keep_idx = np.where(keep)
    print(f"  pairs: {n_kept:,} of {n_s*n_d:,} ({100*n_kept/(n_s*n_d):.2f}%)")
    pair_tuples = [(sire_ids[s], dam_ids[d]) for s, d in zip(*keep_idx)]

    print("building AMPL F4-sparse model")
    t0 = time.time()
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f4_joint_sparse.mod"))
    ampl.set["SIRES"] = sire_ids
    ampl.set["DAMS"] = dam_ids
    ampl.set["PAIRS"] = pair_tuples
    ampl.param["mu_s"] = dict(zip(sire_ids, mu_s.tolist()))
    ampl.param["mu_d"] = dict(zip(dam_ids, mu_d.tolist()))

    print(f"  loading full G ({n} x {n}) into param A")
    t1 = time.time()
    df_A = pd.DataFrame(G, index=str_ids, columns=str_ids)
    ampl.get_parameter("A").set_values(df_A)
    print(f"  A loaded in {time.time()-t1:.1f}s")

    ampl.param["N"] = N_MATINGS
    ampl.param["theta_p"] = THETA_P
    ampl.param["c_bar_o"] = C_BAR_O
    ampl.param["Cap_s"] = {s: N_MATINGS for s in sire_ids}
    ampl.param["Cap_d"] = {d: KAPPA_D for d in dam_ids}
    setup_time = time.time() - t0
    print(f"  setup time: {setup_time:.1f}s")

    print(f"solving F4-sparse MIQCQP "
          f"(N={N_MATINGS}, theta_p={THETA_P}, c_bar_o={C_BAR_O}, kappa_d={KAPPA_D})")
    log = solver_log_path("f4_sparse", THETA_P, C_BAR_O)
    ampl.option["solver"] = "gurobi"
    ampl.option["gurobi_options"] = f"outlev=1 timelimit=3600 logfile={log}"
    print(f"  log -> {log}")

    t0 = time.time()
    ampl.solve()
    elapsed = time.time() - t0
    print(f"solve_time={elapsed:.1f}s  result={ampl.solve_result}")
    if ampl.solve_result not in ("solved", "limit"):
        raise SystemExit(f"unexpected result {ampl.solve_result}")

    obj = ampl.get_objective("Genetic_Gain").value()
    nz_df = ampl.get_data("{(i,j) in PAIRS: x[i,j] > 0.5} x[i,j]").to_pandas()
    nz_df.columns = ["x"]
    s_idx = {s: i for i, s in enumerate(sire_ids)}
    d_idx = {d: i for i, d in enumerate(dam_ids)}
    M = np.zeros((n_d, n_s), dtype=int)
    for (s, d), r in nz_df.iterrows():
        M[d_idx[d], s_idx[s]] = int(round(r["x"]))

    w = np.zeros(n)
    for k, pos in enumerate(sire_pos):
        w[pos] = M[:, k].sum() / (2.0 * N_MATINGS)
    for k, pos in enumerate(dam_pos):
        w[pos] = M[k, :].sum() / (2.0 * N_MATINGS)

    real_parental = 0.5 * float(w @ G @ w)
    total_mat = int(M.sum())
    sum_a = float(np.sum(G_ds * M))
    avg_pair_a = sum_a / total_mat
    bv_sum = float(np.sum((mu_d[:, None] + mu_s[None, :]) / 2.0 * M))
    avg_bv = bv_sum / total_mat
    genetic_gain = avg_bv - pop_mean
    sire_use = M.sum(axis=0)
    dam_use = M.sum(axis=1)
    sires_used = int((sire_use > 0).sum())
    dams_used = int((dam_use > 0).sum())
    max_sire_use = int(sire_use.max())

    parent_binding = abs(real_parental - THETA_P) < 1e-5
    offspring_binding = abs(avg_pair_a - C_BAR_O) < 1e-4

    print()
    print(f"objective                     = {obj:.4f}")
    print(f"realized 0.5 w'Gw (parental)  = {real_parental:.6f}   "
          f"(bound <= {THETA_P}, {'BINDING' if parent_binding else 'slack'})")
    print(f"avg pair a (offspring)        = {avg_pair_a:.6f}   "
          f"(bound <= {C_BAR_O}, {'BINDING' if offspring_binding else 'slack'})")
    print(f"avg offspring BV              = {avg_bv:.4f}")
    print(f"genetic gain                  = {genetic_gain:.4f}")
    print(f"total matings                 = {total_mat}")
    print(f"sires used                    = {sires_used} / {n_s}  (max use = {max_sire_use})")
    print(f"dams used                     = {dams_used} / {n_d}")
    print(f"setup_time={setup_time:.1f}s  solve_time={elapsed:.1f}s")

    out = RESULTS / "f4_sparse_qtlmas2010.npz"
    np.savez(out, M=M, w=w, obj=obj, real_parental=real_parental,
             avg_pair_a=avg_pair_a, avg_bv=avg_bv, genetic_gain=genetic_gain,
             total_matings=total_mat, sires_used=sires_used, dams_used=dams_used,
             max_sire_use=max_sire_use, setup_time=setup_time, solve_time=elapsed,
             theta_p=THETA_P, c_bar_o=C_BAR_O, N=N_MATINGS, kappa_d=KAPPA_D,
             n_kept=n_kept,
             parent_binding=parent_binding, offspring_binding=offspring_binding)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
