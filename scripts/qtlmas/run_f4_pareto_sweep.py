"""F4 2D Pareto sweep on QTLMAS2010 across (theta_p, c_bar_o), sparse model.

5 x 5 grid -- 25 solves total. Generates a heatmap of genetic gain over
the (theta_p, c_bar_o) plane plus per-cell binding indicators (which
constraints bind at each point).

Tests whether both coancestry constraints meaningfully bind at any
operating point, or whether one always dominates.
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
THETA_VALUES = [0.0075, 0.01, 0.015, 0.02, 0.03]
CBAR_O_VALUES = [-0.12, -0.08, -0.04, 0.0, 0.05]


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

    print("building F4-sparse model (one-time setup)")
    t0 = time.time()
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f4_joint_sparse.mod"))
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

    out_csv = RESULTS / "f4_pareto_sweep.csv"

    # Resume support: pick up any rows already on disk with terminal status.
    rows = []
    done_keys = set()
    if out_csv.exists():
        existing = pd.read_csv(out_csv)
        rows = existing.to_dict(orient="records")
        for r in rows:
            if r.get("status") in ("solved", "limit"):
                done_keys.add((float(r["theta_p"]), float(r["c_bar_o"])))
        total = len(THETA_VALUES) * len(CBAR_O_VALUES)
        print(f"resume: {len(done_keys)} of {total} cells already complete, will skip.")

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    for theta_p in THETA_VALUES:
        for cbo in CBAR_O_VALUES:
            if (theta_p, cbo) in done_keys:
                print(f"--- skip (resumed) theta_p={theta_p}, c_bar_o={cbo}")
                continue
            print(f"\n--- F4-sparse theta_p={theta_p}, c_bar_o={cbo} ---")
            log = solver_log_path("f4_sweep", theta_p, cbo)
            ampl.option["gurobi_options"] = f"outlev=0 timelimit=1800 logfile={log}"
            ampl.param["theta_p"] = theta_p
            ampl.param["c_bar_o"] = cbo
            t0 = time.time()
            ampl.solve()
            elapsed = time.time() - t0
            if ampl.solve_result not in ("solved", "limit"):
                print(f"  FAILED: {ampl.solve_result}")
                rows.append({"formulation": "F4-sparse",
                             "theta_p": theta_p, "c_bar_o": cbo,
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

            parent_binding = abs(real_parental - theta_p) < 1e-5
            offspring_binding = abs(avg_pair_a - cbo) < 1e-4

            rows.append({
                "formulation": "F4-sparse",
                "theta_p": theta_p,
                "c_bar_o": cbo,
                "status": ampl.solve_result,
                "solve_time": elapsed,
                "total_matings": total,
                "real_parental": real_parental,
                "avg_pair_a": avg_pair_a,
                "genetic_gain": gain,
                "sires_used": sires_used,
                "max_sire_use": max_sire_use,
                "dams_used": dams_used,
                "parent_binding": parent_binding,
                "offspring_binding": offspring_binding,
            })
            flush()
            tags = ("p" if parent_binding else "-") + ("o" if offspring_binding else "-")
            print(f"  gain={gain:.4f}  parental={real_parental:.6f}  "
                  f"pair_a={avg_pair_a:.4f}  binds=[{tags}]  "
                  f"sires={sires_used}  ({elapsed:.1f}s)")

    df = pd.DataFrame(rows)
    print(f"\nsaved -> {out_csv}")

    # Heatmap of genetic gain over (theta_p, c_bar_o)
    print("\nbuilding heatmap")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        df_ok = df[df["status"].isin(("solved", "limit"))].copy()
        if len(df_ok):
            pivot = df_ok.pivot(index="theta_p", columns="c_bar_o", values="genetic_gain")
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(pivot.values, aspect="auto", origin="lower", cmap="viridis")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels([f"{c}" for c in pivot.columns])
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels([f"{t}" for t in pivot.index])
            ax.set_xlabel("c_bar_o (offspring relationship bound)")
            ax.set_ylabel("theta_p (parental half-coancestry bound)")
            ax.set_title("F4-sparse genetic gain on QTLMAS2010")
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    v = pivot.values[i, j]
                    if not np.isnan(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                                color="white", fontsize=9)
            plt.colorbar(im, ax=ax, label="genetic gain")
            out_png = RESULTS / "f4_pareto_heatmap.png"
            fig.savefig(out_png, dpi=150, bbox_inches="tight")
            print(f"saved plot -> {out_png}")
    except ImportError:
        print("matplotlib unavailable; skipped plot")


if __name__ == "__main__":
    main()
