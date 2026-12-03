"""Pareto-frontier sweep on a generic dataset .npz.

Runs F2-sparse over a c_bar_o grid and F3-sparse over a theta_p grid,
producing the same gain-vs-realized-offspring-pair_a plot we have for
QTLMAS2010, but for any dataset.

F4 single points are handled by run_on_dataset.py; this script focuses
on the two single-formulation Pareto curves that make up the headline
plot.

Usage:
    python scripts/crosspop/run_pareto_sweep_dataset.py data/mobps_field_500.npz \\
        --N 500 --kappa 3

Saves:
    results/<dataset>/pareto_sweep.csv
    results/<dataset>/pareto_sweep.png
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

THETA_VALUES = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
CBAR_O_VALUES = [-0.15, -0.12, -0.10, -0.07, -0.04, 0.0]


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


def setup_f2(d, N, kappa_d):
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f2_joint_sparse.mod"))
    ampl.set["SIRES"] = d["sire_ids"]
    ampl.set["DAMS"] = d["dam_ids"]
    ampl.set["PAIRS"] = d["pair_tuples"]
    ampl.param["mu_s"] = dict(zip(d["sire_ids"], d["mu_s"].tolist()))
    ampl.param["mu_d"] = dict(zip(d["dam_ids"], d["mu_d"].tolist()))
    a_dict = {(d["sire_ids"][s], d["dam_ids"][dd]): float(d["G_cross"][s, dd])
              for s, dd in zip(*d["keep_idx"])}
    ampl.param["a"] = a_dict
    ampl.param["N"] = N
    ampl.param["Cap_s"] = {s: N for s in d["sire_ids"]}
    ampl.param["Cap_d"] = {dd: kappa_d for dd in d["dam_ids"]}
    return ampl


def setup_f3(d, N, kappa_d):
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f3_joint_sparse.mod"))
    ampl.set["SIRES"] = d["sire_ids"]
    ampl.set["DAMS"] = d["dam_ids"]
    ampl.set["PAIRS"] = d["pair_tuples"]
    ampl.param["mu_s"] = dict(zip(d["sire_ids"], d["mu_s"].tolist()))
    ampl.param["mu_d"] = dict(zip(d["dam_ids"], d["mu_d"].tolist()))
    df_A = pd.DataFrame(d["G"], index=d["str_ids"], columns=d["str_ids"])
    ampl.get_parameter("A").set_values(df_A)
    ampl.param["N"] = N
    ampl.param["Cap_s"] = {s: N for s in d["sire_ids"]}
    ampl.param["Cap_d"] = {dd: kappa_d for dd in d["dam_ids"]}
    return ampl


def extract_M(ampl, d):
    nz = ampl.get_data("{(i,j) in PAIRS: x[i,j] > 0.5} x[i,j]").to_pandas()
    nz.columns = ["x"]
    s_idx = {s: i for i, s in enumerate(d["sire_ids"])}
    dd_idx = {dd: i for i, dd in enumerate(d["dam_ids"])}
    M = np.zeros((d["n_d"], d["n_s"]), dtype=int)
    for (s, dd), r in nz.iterrows():
        M[dd_idx[dd], s_idx[s]] = int(round(r["x"]))
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="path to dataset .npz")
    ap.add_argument("--N", type=int, default=None,
                    help="total matings (default: n_dams)")
    ap.add_argument("--kappa", type=int, default=3, help="max matings per dam")
    ap.add_argument("--time-limit", type=int, default=1800,
                    help="per-solve Gurobi timelimit (seconds)")
    ap.add_argument("--skip-f3", action="store_true", help="run the F2 sweep only")
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem
    out_dir = ROOT / "results" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "pareto_sweep.csv"
    png_path = out_dir / "pareto_sweep.png"

    print(f"loading {npz_path}")
    d = build_data(npz_path)
    N = args.N or d["n_d"]
    print(f"  n={d['n']}  sires={d['n_s']}  dams={d['n_d']}  "
          f"pairs={d['n_s']*d['n_d']:,}")
    print(f"  pareto-preprocessed pairs: {d['n_kept']:,} "
          f"({100*d['n_kept']/(d['n_s']*d['n_d']):.2f}%)")
    print(f"  using N={N}, kappa_d={args.kappa}")

    rows = []

    def flush():
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    # ----- F2 sweep over c_bar_o -----
    print("\n" + "=" * 70)
    print(f"F2-sparse sweep over c_bar_o")
    print("=" * 70)
    print("building F2-sparse model (one-time setup)")
    t0 = time.time()
    ampl_f2 = setup_f2(d, N, args.kappa)
    ampl_f2.option["solver"] = "gurobi"
    print(f"  setup: {time.time() - t0:.1f}s")

    for cbo in CBAR_O_VALUES:
        print(f"\n--- F2-sparse c_bar_o={cbo} ---")
        log = solver_log_path(f"{dataset}_f2_sweep", cbo)
        ampl_f2.option["gurobi_options"] = (
            f"outlev=0 timelimit={args.time_limit} logfile={log}"
        )
        ampl_f2.param["c_bar"] = cbo
        t0 = time.time()
        ampl_f2.solve()
        elapsed = time.time() - t0
        if ampl_f2.solve_result not in ("solved", "limit"):
            print(f"  FAILED: {ampl_f2.solve_result}")
            rows.append({"formulation": "F2-sparse", "param": cbo,
                         "status": ampl_f2.solve_result, "solve_time": elapsed})
            flush()
            continue
        M = extract_M(ampl_f2, d)
        stats = realized(M, d["G_ds"], d["mu_d"], d["mu_s"], d["pop_mean"])
        rows.append({
            "formulation": "F2-sparse", "param": cbo,
            "status": ampl_f2.solve_result, "solve_time": elapsed, **stats,
        })
        flush()
        print(f"  gain={stats['genetic_gain']:.4f}  "
              f"pair_a={stats['avg_pair_a']:.4f}  "
              f"sires={stats['sires_used']}  ({elapsed:.1f}s)")

    # ----- F3 sweep over theta_p -----
    print("\n" + "=" * 70)
    print(f"F3-sparse sweep over theta_p")
    print("=" * 70)
    print("building F3-sparse model (one-time setup)")
    t0 = time.time()
    ampl_f3 = setup_f3(d, N, args.kappa)
    ampl_f3.option["solver"] = "gurobi"
    print(f"  setup: {time.time() - t0:.1f}s")

    for theta_p in ([] if args.skip_f3 else THETA_VALUES):
        print(f"\n--- F3-sparse theta_p={theta_p} ---")
        log = solver_log_path(f"{dataset}_f3_sweep", theta_p)
        ampl_f3.option["gurobi_options"] = (
            f"outlev=0 timelimit={args.time_limit} logfile={log}"
        )
        ampl_f3.param["theta"] = theta_p
        t0 = time.time()
        ampl_f3.solve()
        elapsed = time.time() - t0
        if ampl_f3.solve_result not in ("solved", "limit"):
            print(f"  FAILED: {ampl_f3.solve_result}")
            rows.append({"formulation": "F3-sparse", "param": theta_p,
                         "status": ampl_f3.solve_result, "solve_time": elapsed})
            flush()
            continue
        M = extract_M(ampl_f3, d)
        # also compute realized parental
        w = np.zeros(d["n"])
        for k, pos in enumerate(d["sire_pos"]):
            w[pos] = M[:, k].sum() / (2.0 * N)
        for k, pos in enumerate(d["dam_pos"]):
            w[pos] = M[k, :].sum() / (2.0 * N)
        real_parental = 0.5 * float(w @ d["G"] @ w)
        stats = realized(M, d["G_ds"], d["mu_d"], d["mu_s"], d["pop_mean"])
        rows.append({
            "formulation": "F3-sparse", "param": theta_p,
            "status": ampl_f3.solve_result, "solve_time": elapsed,
            "real_parental": real_parental, **stats,
        })
        flush()
        print(f"  gain={stats['genetic_gain']:.4f}  "
              f"pair_a={stats['avg_pair_a']:.4f}  "
              f"parental={real_parental:.6f}  "
              f"sires={stats['sires_used']}  ({elapsed:.1f}s)")

    df = pd.DataFrame(rows)
    print(f"\nsaved -> {csv_path}")
    print(df.to_string(index=False))

    # Plot
    print("\nbuilding Pareto plot")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ok = df[df["status"].isin(("solved", "limit"))]
        f2 = ok[ok.formulation == "F2-sparse"].sort_values("avg_pair_a")
        f3 = ok[ok.formulation == "F3-sparse"].sort_values("avg_pair_a")

        fig, ax = plt.subplots(figsize=(9, 6))
        if len(f2):
            ax.plot(f2["avg_pair_a"], f2["genetic_gain"],
                    marker="d", linestyle="-", color="#d62728", label="F2-sparse")
        if len(f3):
            ax.plot(f3["avg_pair_a"], f3["genetic_gain"],
                    marker="P", linestyle="-", color="#9467bd", label="F3-sparse")
        ax.set_xlabel("realized avg pair relationship a")
        ax.set_ylabel("genetic gain (avg offspring TBV - pop mean)")
        ax.set_title(f"Pareto frontier on {dataset} (N={N}, kappa_d={args.kappa})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        print(f"saved plot -> {png_path}")
    except ImportError:
        print("matplotlib unavailable; skipped plot")


if __name__ == "__main__":
    main()
