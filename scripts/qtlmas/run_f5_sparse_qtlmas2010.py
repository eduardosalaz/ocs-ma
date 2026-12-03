"""F5-sparse on QTLMAS2010: F4 + operational constraints.

Operational defaults match a realistic mid-size breeding program:
  min_use_s = 3   (semen collection batches make small numbers uneconomic)
  min_use_d = 1   (no real lower bound for dams)
  max_sires = 30  (force diversity floor)
  max_dams  = 100 (loose upper bound)

Reports which operational constraints bind and quantifies the
"operational gap" -- how much genetic gain F5 sacrifices vs F4
to satisfy the operational requirements.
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
NPZ_F4 = ROOT / "results" / "f4_sparse_qtlmas2010.npz"
RESULTS = ROOT / "results"

N_MATINGS = 150
KAPPA_D = 3
THETA_P = 0.01
C_BAR_O = -0.05

MIN_USE_S = 3
MIN_USE_D = 1
MAX_SIRES = 30
MAX_DAMS = 100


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
    pair_tuples = [(sire_ids[s], dam_ids[d]) for s, d in zip(*keep_idx)]
    print(f"  pairs: {n_kept:,}")

    print("building AMPL F5-sparse model")
    t0 = time.time()
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f5_joint_sparse.mod"))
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
    ampl.param["min_use_s"] = MIN_USE_S
    ampl.param["min_use_d"] = MIN_USE_D
    ampl.param["max_sires"] = MAX_SIRES
    ampl.param["max_dams"] = MAX_DAMS
    setup_time = time.time() - t0
    print(f"  setup time: {setup_time:.1f}s")

    print(f"solving F5-sparse "
          f"(theta_p={THETA_P}, c_bar_o={C_BAR_O}, "
          f"min_use_s={MIN_USE_S}, max_sires={MAX_SIRES}, max_dams={MAX_DAMS})")
    log = solver_log_path("f5_sparse", THETA_P, C_BAR_O, MAX_SIRES)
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
    min_used_sire_use = int(sire_use[sire_use > 0].min()) if sires_used > 0 else 0
    min_used_dam_use = int(dam_use[dam_use > 0].min()) if dams_used > 0 else 0

    parent_binding = abs(real_parental - THETA_P) < 1e-5
    offspring_binding = abs(avg_pair_a - C_BAR_O) < 1e-4
    sires_cap_binding = sires_used == MAX_SIRES
    dams_cap_binding = dams_used == MAX_DAMS
    min_use_s_binding = min_used_sire_use == MIN_USE_S

    print()
    print(f"objective                     = {obj:.4f}")
    print(f"realized 0.5 w'Gw (parental)  = {real_parental:.6f}   "
          f"(bound <= {THETA_P}, {'BINDING' if parent_binding else 'slack'})")
    print(f"avg pair a (offspring)        = {avg_pair_a:.6f}   "
          f"(bound <= {C_BAR_O}, {'BINDING' if offspring_binding else 'slack'})")
    print(f"genetic gain                  = {genetic_gain:.4f}")
    print(f"total matings                 = {total_mat}")
    print(f"sires used                    = {sires_used} / max {MAX_SIRES}  "
          f"({'BINDING' if sires_cap_binding else 'slack'})")
    print(f"dams used                     = {dams_used} / max {MAX_DAMS}   "
          f"({'BINDING' if dams_cap_binding else 'slack'})")
    print(f"min sire usage among used     = {min_used_sire_use}  "
          f"(min_use_s = {MIN_USE_S}, {'BINDING' if min_use_s_binding else 'slack'})")
    print(f"min dam usage among used      = {min_used_dam_use}  (min_use_d = {MIN_USE_D})")
    print(f"max sire use                  = {max_sire_use}")

    if NPZ_F4.exists():
        f4 = np.load(NPZ_F4)
        f4_gain = float(f4["genetic_gain"])
        op_gap_pct = 100 * (f4_gain - genetic_gain) / f4_gain if f4_gain != 0 else 0
        print()
        print(f"operational gap vs F4-sparse: F4={f4_gain:.4f} -> F5={genetic_gain:.4f} "
              f"(loss = {f4_gain - genetic_gain:+.4f}, {op_gap_pct:+.2f}%)")
    else:
        print("\n(no F4-sparse result yet; operational gap not computed)")

    out = RESULTS / "f5_sparse_qtlmas2010.npz"
    np.savez(out, M=M, w=w, obj=obj, real_parental=real_parental,
             avg_pair_a=avg_pair_a, avg_bv=avg_bv, genetic_gain=genetic_gain,
             total_matings=total_mat, sires_used=sires_used, dams_used=dams_used,
             max_sire_use=max_sire_use, min_used_sire_use=min_used_sire_use,
             setup_time=setup_time, solve_time=elapsed,
             theta_p=THETA_P, c_bar_o=C_BAR_O, N=N_MATINGS, kappa_d=KAPPA_D,
             min_use_s=MIN_USE_S, min_use_d=MIN_USE_D,
             max_sires=MAX_SIRES, max_dams=MAX_DAMS)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
