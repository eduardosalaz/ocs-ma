"""F2-sparse on QTLMAS2010 + validation against full F2.

Uses the per-dam Pareto preprocessing to feed F2 only the kept (sire, dam)
pairs (~14K instead of 2.6M). Validates by comparing the resulting genetic
gain and avg pair_a against the saved full-F2 result at the same setting.

Same parameters as run_f2_qtlmas2010.py (N=150, kappa_d=3, c_bar=-0.10,
Cap_s = N i.e. effectively no per-sire cap).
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
from ocs_utils import load_data, split_by_sex, realized_stats, solver_log_path

ROOT = Path(__file__).resolve().parents[2]
NPZ_DATA = ROOT / "data" / "qtlmas2010.npz"
NPZ_PAIRS = ROOT / "results" / "preprocessing_pairs.npz"
NPZ_F2_FULL = ROOT / "results" / "f2_qtlmas2010.npz"
RESULTS = ROOT / "results"

N_MATINGS = 150
KAPPA_D = 3
C_BAR = -0.10


def main():
    print(f"loading {NPZ_DATA.name}")
    data = load_data(NPZ_DATA)
    sex, mu, G = data["sex"], data["mu"], data["G"]
    pop_mean = float(mu.mean())
    str_ids = [str(int(i)) for i in data["ids"]]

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
    keep = pp["keep"]   # (n_s, n_d) bool
    n_kept = int(keep.sum())
    print(f"  kept pairs: {n_kept:,} of {n_s*n_d:,} "
          f"({100*n_kept/(n_s*n_d):.2f}%)")

    # Build PAIRS list and a-dict from kept mask
    keep_idx = np.where(keep)
    sire_idx_arr, dam_idx_arr = keep_idx[0], keep_idx[1]
    pair_tuples = [(sire_ids[s], dam_ids[d])
                   for s, d in zip(sire_idx_arr, dam_idx_arr)]
    a_dict = {(sire_ids[s], dam_ids[d]): float(G_cross[s, d])
              for s, d in zip(sire_idx_arr, dam_idx_arr)}

    print("building AMPL F2-sparse model")
    t0 = time.time()
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f2_joint_sparse.mod"))
    ampl.set["SIRES"] = sire_ids
    ampl.set["DAMS"] = dam_ids
    ampl.set["PAIRS"] = pair_tuples
    ampl.param["mu_s"] = dict(zip(sire_ids, mu_s.tolist()))
    ampl.param["mu_d"] = dict(zip(dam_ids, mu_d.tolist()))
    ampl.param["a"] = a_dict
    ampl.param["N"] = N_MATINGS
    ampl.param["c_bar"] = C_BAR
    ampl.param["Cap_s"] = {s: N_MATINGS for s in sire_ids}
    ampl.param["Cap_d"] = {d: KAPPA_D for d in dam_ids}
    setup_time = time.time() - t0
    print(f"  setup time: {setup_time:.1f}s")

    print(f"solving F2-sparse "
          f"(N={N_MATINGS}, c_bar={C_BAR}, kappa_d={KAPPA_D})")
    log = solver_log_path("f2_sparse", C_BAR)
    ampl.option["solver"] = "gurobi"
    ampl.option["gurobi_options"] = f"outlev=1 timelimit=600 logfile={log}"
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

    stats = realized_stats(M, G_ds, mu_d, mu_s, pop_mean)
    print()
    print(f"objective                = {obj:.4f}")
    print(f"avg pair a               = {stats['avg_pair_a']:.6f}  (bound <= {C_BAR})")
    print(f"genetic gain             = {stats['genetic_gain']:.4f}")
    print(f"sires_used               = {stats['sires_used']} / {n_s}")
    print(f"max_sire_use             = {stats['max_sire_use']}")
    print(f"dams_used                = {stats['dams_used']} / {n_d}")
    print(f"setup_time={setup_time:.1f}s  solve_time={elapsed:.1f}s")

    # ---------- Validation against full F2 ----------
    if NPZ_F2_FULL.exists():
        full = np.load(NPZ_F2_FULL)
        full_gain = float(full["genetic_gain"])
        full_pair_a = float(full["avg_pair_a"])
        full_solve = float(full["solve_time"])
        print()
        print("=" * 70)
        print("Validation: F2-sparse vs F2-full at c_bar=-0.10")
        print("=" * 70)
        print(f"{'metric':<22} {'F2-full':>14} {'F2-sparse':>14} {'delta':>14}")
        print("-" * 70)
        print(f"{'genetic_gain':<22} {full_gain:>14.6f} {stats['genetic_gain']:>14.6f} "
              f"{stats['genetic_gain']-full_gain:>+14.6f}")
        print(f"{'avg_pair_a':<22} {full_pair_a:>14.6f} {stats['avg_pair_a']:>14.6f} "
              f"{stats['avg_pair_a']-full_pair_a:>+14.6f}")
        print(f"{'solve_time (s)':<22} {full_solve:>14.2f} {elapsed:>14.2f} "
              f"{elapsed/full_solve:>13.3f}x")
        if abs(stats['genetic_gain'] - full_gain) < 1e-3:
            print("\n  PASS: preprocessing preserved the optimum (within tol).")
        else:
            print(f"\n  WARN: gain differs by {stats['genetic_gain']-full_gain:+.6f}")

    out = RESULTS / "f2_sparse_qtlmas2010.npz"
    np.savez(out, M=M, obj=obj, **{k: v for k, v in stats.items() if k != "total_matings"},
             total_matings=stats["total_matings"],
             setup_time=setup_time, solve_time=elapsed,
             c_bar=C_BAR, N=N_MATINGS, kappa_d=KAPPA_D, n_kept=n_kept)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
