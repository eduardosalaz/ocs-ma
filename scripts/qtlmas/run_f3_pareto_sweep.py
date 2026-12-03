"""F3 Pareto sweep on QTLMAS2010 across theta_p values, sparse model.

Sweeps theta_p in {0.005, 0.0075, 0.01, 0.015, 0.02, 0.03} (matches the
F1 sweep). Saves results/f3_pareto_sweep.csv and an updated combined
Pareto plot at results/pareto_sweep_with_f3.png that overlays F3's curve
on the existing F1 + F2 frontier.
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
THETA_VALUES = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]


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

    print("building F3-sparse model (one-time setup)")
    t0 = time.time()
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f3_joint_sparse.mod"))
    ampl.set["SIRES"] = sire_ids
    ampl.set["DAMS"] = dam_ids
    ampl.set["PAIRS"] = pair_tuples
    ampl.param["mu_s"] = dict(zip(sire_ids, mu_s.tolist()))
    ampl.param["mu_d"] = dict(zip(dam_ids, mu_d.tolist()))
    df_A = pd.DataFrame(G, index=str_ids, columns=str_ids)
    ampl.get_parameter("A").set_values(df_A)
    ampl.param["N"] = N_MATINGS
    ampl.param["Cap_s"] = {s: N_MATINGS for s in sire_ids}
    ampl.param["Cap_d"] = {d: KAPPA_D for d in dam_ids}
    ampl.option["solver"] = "gurobi"
    print(f"  setup: {time.time()-t0:.1f}s")

    s_idx = {s: i for i, s in enumerate(sire_ids)}
    d_idx = {d: i for i, d in enumerate(dam_ids)}

    out_csv = RESULTS / "f3_pareto_sweep.csv"

    # Resume support: pick up any rows already on disk with terminal status.
    rows = []
    done_keys = set()
    if out_csv.exists():
        existing = pd.read_csv(out_csv)
        rows = existing.to_dict(orient="records")
        for r in rows:
            if r.get("status") in ("solved", "limit"):
                done_keys.add(float(r["theta_p"]))
        print(f"resume: {len(done_keys)} of {len(THETA_VALUES)} theta values "
              f"already complete, will skip.")

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    for theta_p in THETA_VALUES:
        if theta_p in done_keys:
            print(f"--- skip (resumed) theta_p={theta_p}")
            continue
        print(f"\n--- F3-sparse theta_p={theta_p} ---")
        log = solver_log_path("f3_sweep", theta_p)
        ampl.option["gurobi_options"] = f"outlev=0 timelimit=1800 logfile={log}"
        ampl.param["theta"] = theta_p
        t0 = time.time()
        ampl.solve()
        elapsed = time.time() - t0
        if ampl.solve_result not in ("solved", "limit"):
            print(f"  FAILED: {ampl.solve_result}")
            rows.append({"formulation": "F3-sparse", "theta_p": theta_p,
                         "status": ampl.solve_result, "solve_time": elapsed})
            flush()
            continue
        nz_df = ampl.get_data("{(i,j) in PAIRS: x[i,j] > 0.5} x[i,j]").to_pandas()
        nz_df.columns = ["x"]
        M = np.zeros((n_d, n_s), dtype=int)
        for (s, d), r in nz_df.iterrows():
            M[d_idx[d], s_idx[s]] = int(round(r["x"]))
        w = np.zeros(n)
        for k, pos in enumerate(sire_pos):
            w[pos] = M[:, k].sum() / (2.0 * N_MATINGS)
        for k, pos in enumerate(dam_pos):
            w[pos] = M[k, :].sum() / (2.0 * N_MATINGS)
        real_parental = 0.5 * float(w @ G @ w)
        total = int(M.sum())
        sum_a = float(np.sum(G_ds * M))
        avg_pair_a = sum_a / total
        bv_sum = float(np.sum((mu_d[:, None] + mu_s[None, :]) / 2.0 * M))
        avg_bv = bv_sum / total
        gain = avg_bv - pop_mean
        sires_used = int((M.sum(axis=0) > 0).sum())
        dams_used = int((M.sum(axis=1) > 0).sum())
        max_sire_use = int(M.sum(axis=0).max())
        rows.append({
            "formulation": "F3-sparse",
            "theta_p": theta_p,
            "status": ampl.solve_result,
            "solve_time": elapsed,
            "total_matings": total,
            "real_parental": real_parental,
            "avg_pair_a": avg_pair_a,
            "avg_offspring_F": avg_pair_a / 2.0,
            "avg_offspring_bv": avg_bv,
            "genetic_gain": gain,
            "sires_used": sires_used,
            "max_sire_use": max_sire_use,
            "dams_used": dams_used,
        })
        flush()
        print(f"  gain={gain:.4f}  pair_a={avg_pair_a:.4f}  "
              f"parental={real_parental:.6f}  sires={sires_used}  ({elapsed:.1f}s)")

    print(f"\nsaved -> {out_csv}")
    print(pd.DataFrame(rows).to_string(index=False))

    # Combined plot: F1 + F2 (existing) + F3
    pareto_csv = RESULTS / "pareto_sweep.csv"
    if pareto_csv.exists():
        print("\nbuilding combined Pareto plot")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            df_old = pd.read_csv(pareto_csv)
            df_old = df_old[df_old["status"].isin(("solved", "limit"))]
            df_f3 = pd.DataFrame(rows)
            df_f3 = df_f3[df_f3["status"].isin(("solved", "limit"))]

            fig, ax = plt.subplots(figsize=(9, 6))
            styles = {
                "F1-clean":      dict(marker="o", linestyle="-",  color="#1f77b4"),
                "F1-GOCSMA-int": dict(marker="s", linestyle="--", color="#ff7f0e"),
                "F2-Cap5":       dict(marker="^", linestyle="-",  color="#2ca02c"),
                "F2-Capinf":     dict(marker="d", linestyle="-",  color="#d62728"),
                "F3-sparse":     dict(marker="P", linestyle="-",  color="#9467bd"),
            }
            for form in ("F1-clean", "F1-GOCSMA-int", "F2-Cap5", "F2-Capinf"):
                g = df_old[df_old.formulation == form].sort_values("avg_pair_a")
                if len(g):
                    ax.plot(g["avg_pair_a"], g["genetic_gain"], label=form, **styles[form])
            g3 = df_f3.sort_values("avg_pair_a")
            ax.plot(g3["avg_pair_a"], g3["genetic_gain"],
                    label="F3-sparse", **styles["F3-sparse"])

            ax.set_xlabel("realized avg pair relationship a (lower = less inbred offspring)")
            ax.set_ylabel("genetic gain (avg offspring TBV - pop mean)")
            ax.set_title(f"Pareto frontier on QTLMAS2010 (N={N_MATINGS}, kappa_d={KAPPA_D})")
            ax.grid(True, alpha=0.3)
            ax.legend()
            out_png = RESULTS / "pareto_sweep_with_f3.png"
            fig.savefig(out_png, dpi=150, bbox_inches="tight")
            print(f"saved plot -> {out_png}")
        except ImportError:
            print("matplotlib unavailable; skipped plot")


if __name__ == "__main__":
    main()
