"""F3-SOCP on QTLMAS2010: F3 with Cholesky-based SOC reformulation.

Replaces F3's dense bilinear constraint 0.5 w' G w <= theta with the
sum-of-squares form sum_k u_k^2 <= 2 theta, where u = L^T w from the
Cholesky factor G = L L^T. Diagonal Q in u; Gurobi handles via cone path.

Same problem as F3 mathematically, but typically 2-10x faster on dense G
(Yamashita, Mullin & Safarina 2018).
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
from ocs_utils import solver_log_path

ROOT = Path(__file__).resolve().parents[2]
NPZ_DATA = ROOT / "data" / "qtlmas2010.npz"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

N_MATINGS = 150
KAPPA_D = 3
THETA = 0.01
EPS = 1e-6      # ridge for Cholesky in case G is numerically rank-deficient


def main():
    print(f"loading {NPZ_DATA.name}")
    data = np.load(NPZ_DATA)
    ids, sex, mu, G = data["ids"], data["sex"], data["mu"], data["G"]
    pop_mean = float(mu.mean())
    str_ids = [str(int(i)) for i in ids]
    n = len(ids)

    sire_pos = np.where(sex == 1)[0]
    dam_pos = np.where(sex == 0)[0]
    sire_ids = [str_ids[k] for k in sire_pos]
    dam_ids = [str_ids[k] for k in dam_pos]
    n_s, n_d = len(sire_ids), len(dam_ids)
    print(f"  n={n}  sires={n_s}  dams={n_d}  pairs={n_s*n_d:,}")

    G_cross = G[np.ix_(sire_pos, dam_pos)]
    G_ds = G_cross.T
    mu_s = mu[sire_pos]
    mu_d = mu[dam_pos]

    print(f"  Cholesky of G + {EPS} I -> Lt (upper triangular)")
    t0 = time.time()
    G_reg = G + EPS * np.eye(n)
    L = np.linalg.cholesky(G_reg)        # G_reg = L @ L.T
    Lt = L.T                              # upper triangular
    chol_time = time.time() - t0
    err = float(np.max(np.abs(G_reg - Lt.T @ Lt)))
    print(f"  Cholesky in {chol_time:.1f}s; max|G_reg - Lt'Lt| = {err:.2e}")

    print("building AMPL F3-SOCP model")
    t0 = time.time()
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f3_socp.mod"))
    ampl.set["SIRES"] = sire_ids
    ampl.set["DAMS"] = dam_ids
    ampl.param["mu_s"] = dict(zip(sire_ids, mu_s.tolist()))
    ampl.param["mu_d"] = dict(zip(dam_ids, mu_d.tolist()))

    print(f"  loading Lt ({n} x {n}) into param Lt")
    t1 = time.time()
    df_Lt = pd.DataFrame(Lt, index=str_ids, columns=str_ids)
    ampl.get_parameter("Lt").set_values(df_Lt)
    print(f"  Lt loaded in {time.time()-t1:.1f}s")

    ampl.param["N"] = N_MATINGS
    ampl.param["theta"] = THETA
    ampl.param["Cap_s"] = {s: N_MATINGS for s in sire_ids}
    ampl.param["Cap_d"] = {d: KAPPA_D for d in dam_ids}

    setup_time = time.time() - t0
    print(f"setup time: {setup_time:.1f}s")
    print(f"solving F3-SOCP (N={N_MATINGS}, theta={THETA}, kappa_d={KAPPA_D})")

    log = solver_log_path("f3_socp", THETA)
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

    nz_df = ampl.get_data("{(i,j) in {SIRES,DAMS}: x[i,j] > 0.5} x[i,j]").to_pandas()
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

    print()
    print(f"objective                     = {obj:.4f}")
    print(f"realized 0.5 w'Gw (parental)  = {real_parental:.6f}   (bound <= {THETA})")
    print(f"avg pair a (offspring)        = {avg_pair_a:.6f}")
    print(f"avg offspring BV              = {avg_bv:.4f}")
    print(f"genetic gain                  = {genetic_gain:.4f}")
    print(f"total matings                 = {total_mat}")
    print(f"sires used                    = {sires_used} / {n_s}  (max use = {max_sire_use})")
    print(f"dams used                     = {dams_used} / {n_d}")
    print(f"chol_time={chol_time:.1f}s  setup_time={setup_time:.1f}s  solve_time={elapsed:.1f}s")

    out = RESULTS / "f3_socp_qtlmas2010.npz"
    np.savez(out, M=M, w=w, obj=obj, real_parental=real_parental,
             avg_pair_a=avg_pair_a, avg_bv=avg_bv, genetic_gain=genetic_gain,
             total_matings=total_mat, sires_used=sires_used, dams_used=dams_used,
             max_sire_use=max_sire_use, solve_time=elapsed,
             chol_time=chol_time, setup_time=setup_time,
             theta=THETA, N=N_MATINGS, kappa_d=KAPPA_D)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
