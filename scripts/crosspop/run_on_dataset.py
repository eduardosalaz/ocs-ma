"""Dataset-agnostic runner.

Given a `.npz` file in our standard schema (ids, sex, mu, G), runs:
  1. per-dam Pareto pair preprocessing
  2. F2-sparse single-point at c_bar_o = -0.05
  3. F3-sparse single-point at theta_p = 0.01
  4. F4-sparse single-point at (theta_p, c_bar_o) = (0.01, -0.05)

All artifacts go to results/<dataset_name>/ to avoid clobbering QTLMAS2010
outputs. Uses the same .mod files as the QTLMAS2010 drivers.

Usage:
    python scripts/crosspop/run_on_dataset.py data/mobps_small.npz
    python scripts/crosspop/run_on_dataset.py data/mobps_small.npz --N 200 --kappa 3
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
    load_data, split_by_sex, per_dam_pareto_mask, solver_log_path,
)

ROOT = Path(__file__).resolve().parents[2]


def build_sparse_data(npz_path):
    print(f"loading {npz_path}")
    data = load_data(npz_path)
    sex, mu, G = data["sex"], data["mu"], data["G"]
    pop_mean = float(mu.mean())
    n = len(sex)
    str_ids = [f"i{int(k)}" for k in data["ids"]]

    sire_pos, dam_pos = split_by_sex(sex)
    sire_ids = [str_ids[k] for k in sire_pos]
    dam_ids = [str_ids[k] for k in dam_pos]
    n_s, n_d = len(sire_ids), len(dam_ids)
    print(f"  n={n}  sires={n_s}  dams={n_d}  pairs={n_s*n_d:,}")

    G_cross = G[np.ix_(sire_pos, dam_pos)]
    G_ds = G_cross.T
    mu_s = mu[sire_pos]
    mu_d = mu[dam_pos]

    print("  per-dam Pareto preprocessing")
    t0 = time.time()
    keep = per_dam_pareto_mask(mu_s, G_cross)
    n_kept = int(keep.sum())
    print(f"    kept {n_kept:,} of {n_s*n_d:,} pairs "
          f"({100*n_kept/(n_s*n_d):.2f}%) in {time.time()-t0:.2f}s")
    keep_idx = np.where(keep)
    pair_tuples = [(sire_ids[s], dam_ids[d]) for s, d in zip(*keep_idx)]

    return dict(
        sex=sex, mu=mu, G=G, pop_mean=pop_mean, str_ids=str_ids, n=n,
        sire_pos=sire_pos, dam_pos=dam_pos,
        sire_ids=sire_ids, dam_ids=dam_ids,
        n_s=n_s, n_d=n_d,
        G_cross=G_cross, G_ds=G_ds, mu_s=mu_s, mu_d=mu_d,
        keep=keep, n_kept=n_kept, pair_tuples=pair_tuples,
    )


def realized(M, G_ds, mu_d, mu_s, pop_mean):
    total = int(M.sum())
    if total == 0:
        return {"total_matings": 0}
    avg_a = float(np.sum(G_ds * M)) / total
    bv_sum = float(np.sum((mu_d[:, None] + mu_s[None, :]) / 2.0 * M))
    avg_bv = bv_sum / total
    sire_use = M.sum(axis=0)
    dam_use = M.sum(axis=1)
    return {
        "total_matings": total,
        "avg_pair_a": avg_a,
        "avg_offspring_F": avg_a / 2.0,
        "avg_offspring_bv": avg_bv,
        "genetic_gain": avg_bv - pop_mean,
        "sires_used": int((sire_use > 0).sum()),
        "max_sire_use": int(sire_use.max()),
        "dams_used": int((dam_use > 0).sum()),
    }


def setup_ampl(d, mod, N, kappa_d):
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / mod))
    ampl.set["SIRES"] = d["sire_ids"]
    ampl.set["DAMS"] = d["dam_ids"]
    ampl.set["PAIRS"] = d["pair_tuples"]
    ampl.param["mu_s"] = dict(zip(d["sire_ids"], d["mu_s"].tolist()))
    ampl.param["mu_d"] = dict(zip(d["dam_ids"], d["mu_d"].tolist()))
    # F2 uses sparse param a indexed on PAIRS; F3/F4 use full A indexed on CANDIDATES.
    if "f2" in mod:
        a_dict = {(d["sire_ids"][s], d["dam_ids"][dd]): float(d["G_cross"][s, dd])
                  for s, dd in zip(*np.where(d["keep"]))}
        ampl.param["a"] = a_dict
    else:
        df_A = pd.DataFrame(d["G"], index=d["str_ids"], columns=d["str_ids"])
        ampl.get_parameter("A").set_values(df_A)
    ampl.param["N"] = N
    ampl.param["Cap_s"] = {s: N for s in d["sire_ids"]}
    ampl.param["Cap_d"] = {dd: kappa_d for dd in d["dam_ids"]}
    return ampl


def extract_x(ampl, d):
    nz = ampl.get_data("{(i,j) in PAIRS: x[i,j] > 0.5} x[i,j]").to_pandas()
    nz.columns = ["x"]
    s_idx = {s: i for i, s in enumerate(d["sire_ids"])}
    dd_idx = {dd: i for i, dd in enumerate(d["dam_ids"])}
    M = np.zeros((d["n_d"], d["n_s"]), dtype=int)
    for (s, dd), r in nz.iterrows():
        M[dd_idx[dd], s_idx[s]] = int(round(r["x"]))
    return M


def run_one(d, mod, label, params, results_dir, time_limit=1800):
    print(f"\n--- {label} ---")
    ampl = setup_ampl(d, mod, N=params["N"], kappa_d=params["kappa_d"])
    for k, v in params.items():
        if k in ("N", "kappa_d"):
            continue
        ampl.param[k] = v
    log = solver_log_path(label, *params.values())
    ampl.option["solver"] = "gurobi"
    ampl.option["gurobi_options"] = f"outlev=0 timelimit={time_limit} logfile={log}"
    t0 = time.time()
    ampl.solve()
    elapsed = time.time() - t0
    print(f"  solve_time={elapsed:.1f}s  result={ampl.solve_result}")
    if ampl.solve_result not in ("solved", "limit"):
        return None
    obj = ampl.get_objective("Genetic_Gain").value()
    M = extract_x(ampl, d)
    stats = realized(M, d["G_ds"], d["mu_d"], d["mu_s"], d["pop_mean"])
    print(f"  gain={stats['genetic_gain']:.4f}  pair_a={stats.get('avg_pair_a', float('nan')):.4f}  "
          f"sires={stats['sires_used']}")
    out = results_dir / f"{label}.npz"
    np.savez(out, M=M, obj=obj, solve_time=elapsed, **stats)
    print(f"  saved -> {out}")
    return {"label": label, **stats, "obj": obj, "solve_time": elapsed,
            "status": ampl.solve_result}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="path to dataset .npz")
    ap.add_argument("--N", type=int, default=None,
                    help="total matings (default: n_dams)")
    ap.add_argument("--kappa", type=int, default=3, help="max matings per dam")
    ap.add_argument("--theta-p", type=float, default=0.01,
                    help="parental half-coancestry bound")
    ap.add_argument("--c-bar-o", type=float, default=-0.05,
                    help="offspring relationship bound")
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem
    results_dir = ROOT / "results" / dataset
    results_dir.mkdir(parents=True, exist_ok=True)

    d = build_sparse_data(npz_path)
    N = args.N or d["n_d"]
    print(f"  using N={N}, kappa_d={args.kappa}, "
          f"theta_p={args.theta_p}, c_bar_o={args.c_bar_o}")

    summary = []

    # F2-sparse
    summary.append(run_one(d, "f2_joint_sparse.mod", f"{dataset}_f2",
        {"N": N, "kappa_d": args.kappa, "c_bar": args.c_bar_o},
        results_dir))

    # F3-sparse
    summary.append(run_one(d, "f3_joint_sparse.mod", f"{dataset}_f3",
        {"N": N, "kappa_d": args.kappa, "theta": args.theta_p},
        results_dir))

    # F4-sparse
    summary.append(run_one(d, "f4_joint_sparse.mod", f"{dataset}_f4",
        {"N": N, "kappa_d": args.kappa,
         "theta_p": args.theta_p, "c_bar_o": args.c_bar_o},
        results_dir))

    df = pd.DataFrame([s for s in summary if s])
    csv_path = results_dir / "summary.csv"
    df.to_csv(csv_path, index=False)
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(df.to_string(index=False))
    print(f"\nsaved -> {csv_path}")


if __name__ == "__main__":
    main()
