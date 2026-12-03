"""F3 free-axis isolation experiment (direct proof of Proposition 1).

Take F3-sparse's optimal mating matrix M_F3 at theta_p=0.01 on QTLMAS2010,
extract its row/column sums (the marginals 2N w*), and solve three
integer transportation problems sharing those marginals:

  (A) min sum a_ij x_ij  -- most negative realised pair_a
  (B) max sum a_ij x_ij  -- most positive realised pair_a
  (C) feasibility (constant 0 objective)

All three must produce identical genetic gain (= N mu' w*) by
Proposition 1, since gain depends on x only through w. The three
realised pair_a values bracket the *operationally-relevant* width of
F3's free axis at this fixed w*, with the per-dam cap of 3 implicit
in n_dam[j] <= 3.

Reads:  results/f3_sparse_qtlmas2010.npz, data/qtlmas2010.npz
Writes: results/f3_free_axis_isolation.csv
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
RESULTS = ROOT / "results"


def main():
    # --- F3-sparse incumbent ---
    f3 = np.load(RESULTS / "f3_sparse_qtlmas2010.npz", allow_pickle=True)
    M_f3 = f3["M"]                 # (n_d, n_s)
    N = int(f3["N"])
    theta_p = float(f3["theta"])
    print(f"loaded F3-sparse: N={N}, theta_p={theta_p}")
    print(f"  M shape: {M_f3.shape}, total matings: {int(M_f3.sum())}")

    # --- ground-truth dataset (for mu, sex, ids) ---
    d = load_data(ROOT / "data" / "qtlmas2010.npz")
    sex, mu, G = d["sex"], d["mu"], d["G"]
    pop_mean = float(mu.mean())
    str_ids = [str(int(k)) for k in d["ids"]]
    sire_pos, dam_pos = split_by_sex(sex)
    sire_ids = [str_ids[k] for k in sire_pos]
    dam_ids  = [str_ids[k] for k in dam_pos]
    mu_s = mu[sire_pos]
    mu_d = mu[dam_pos]

    # --- extract marginals from M_f3 ---
    n_s_arr = M_f3.sum(axis=0)                      # per-sire totals
    n_d_arr = M_f3.sum(axis=1)                      # per-dam totals
    keep_s = n_s_arr > 0
    keep_d = n_d_arr > 0
    sire_idx_kept = np.where(keep_s)[0]
    dam_idx_kept  = np.where(keep_d)[0]
    sel_sires = [sire_ids[k] for k in sire_idx_kept]
    sel_dams  = [dam_ids[k]  for k in dam_idx_kept]
    n_s_dict  = {sel_sires[i]: int(n_s_arr[k])
                 for i, k in enumerate(sire_idx_kept)}
    n_d_dict  = {sel_dams[j]:  int(n_d_arr[k])
                 for j, k in enumerate(dam_idx_kept)}
    print(f"  selected: {len(sel_sires)} sires, {len(sel_dams)} dams")
    print(f"  n_dam range: {n_d_arr[keep_d].min()}-{n_d_arr[keep_d].max()}")

    G_cross = G[np.ix_(sire_pos, dam_pos)]          # (n_s_full, n_d_full)
    G_sub_sd = G_cross[np.ix_(sire_idx_kept, dam_idx_kept)]  # (kept_s, kept_d)
    a_dict = {(sel_sires[i], sel_dams[j]): float(G_sub_sd[i, j])
              for i in range(len(sel_sires))
              for j in range(len(sel_dams))}

    mu_s_kept = mu_s[sire_idx_kept]
    mu_d_kept = mu_d[dam_idx_kept]

    # --- the three transportation problems ---
    variants = [
        ("A_min",   -1.0, "min sum G_ij x_ij  (most negative pair_a)"),
        ("B_max",   +1.0, "max sum G_ij x_ij  (most positive pair_a)"),
        ("C_feas",   0.0, "feasibility / trivial objective"),
    ]

    # build AMPL once and re-set obj_sign per variant
    a2 = AMPL()
    a2.read(str(ROOT / "models" / "f3_isolation.mod"))
    a2.set["SIRES_SEL"] = sel_sires
    a2.set["DAMS_SEL"]  = sel_dams
    a2.param["a"]      = a_dict
    a2.param["n_sire"] = n_s_dict
    a2.param["n_dam"]  = n_d_dict
    a2.option["solver"] = "highs"

    rows = []
    for tag, sign, descr in variants:
        print(f"\n--- {tag}: {descr}  (obj_sign={sign:+.0f}) ---")
        log = solver_log_path("f3_isolation", tag)
        a2.option["highs_options"] = f"outlev=0 logfile={log}"
        a2.param["obj_sign"] = sign
        t0 = time.time()
        a2.solve()
        elapsed = time.time() - t0
        if a2.solve_result != "solved":
            print(f"  FAILED: {a2.solve_result}")
            rows.append({"variant": tag, "obj_sign": sign,
                         "status": a2.solve_result, "solve_time": elapsed})
            continue

        x_df = a2.get_variable("x").get_values().to_pandas()
        x_df.columns = ["x"]
        ss_idx = {s: i for i, s in enumerate(sel_sires)}
        dd_idx = {dx: i for i, dx in enumerate(sel_dams)}
        M = np.zeros((len(sel_dams), len(sel_sires)), dtype=int)
        for (s, dx), r in x_df.iterrows():
            v = int(round(r["x"]))
            if v > 0:
                M[dd_idx[dx], ss_idx[s]] = v

        G_sub_ds = G_sub_sd.T
        stats = realized_stats(M, G_sub_ds, mu_d_kept, mu_s_kept, pop_mean)

        # induced w (unchanged, by construction) for sanity
        w_real = np.zeros(len(sex))
        for k_local, pos in enumerate(sire_idx_kept):
            w_real[sire_pos[pos]] = M[:, k_local].sum() / (2.0 * N)
        for k_local, pos in enumerate(dam_idx_kept):
            w_real[dam_pos[pos]] = M[k_local, :].sum() / (2.0 * N)
        real_parental = 0.5 * float(w_real @ G @ w_real)

        rows.append({
            "variant": tag, "obj_sign": sign, "description": descr,
            "status": a2.solve_result, "solve_time": elapsed,
            "real_parental": real_parental,
            **stats,
        })
        print(f"  gain={stats['genetic_gain']:.10f}  "
              f"pair_a={stats['avg_pair_a']:.6f}  "
              f"sires={stats['sires_used']}  ({elapsed:.2f}s)")

    df = pd.DataFrame(rows)
    out = RESULTS / "f3_free_axis_isolation.csv"
    df.to_csv(out, index=False)
    print(f"\nsaved -> {out}")
    print()
    cols = ["variant", "description", "solve_time", "real_parental",
            "genetic_gain", "avg_pair_a", "sires_used", "max_sire_use",
            "dams_used"]
    cols = [c for c in cols if c in df.columns]
    with pd.option_context("display.float_format", "{:.6f}".format,
                           "display.width", 200):
        print(df[cols].to_string(index=False))

    # --- proposition check ---
    if "genetic_gain" in df.columns and df["genetic_gain"].notna().sum() >= 2:
        gains = df["genetic_gain"].dropna().values
        max_diff = float(np.max(gains) - np.min(gains))
        print(f"\nGain spread across A/B/C: {max_diff:.2e} TBV "
              f"(by Proposition 1 should be ~0 to all decimals)")


if __name__ == "__main__":
    main()
