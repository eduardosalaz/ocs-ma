"""Pareto sweep on QTLMAS2010: F1-clean, F1-GOCSMA-int, F2-Cap5, F2-uncapped.

Sweeps:
  F1: theta in {0.005, 0.0075, 0.01, 0.015, 0.02, 0.03} on 0.5 c' G c.
  F2: c_bar_offs in {-0.15, -0.12, -0.10, -0.07, -0.04, 0.0} on (1/N) Σ a_ij x_ij,
      run twice, once with Cap_s=5 (matches F1-clean's effective sire count) and
      once uncapped (Cap_s=N=150).

Plot/table x-axis is realized avg pair relationship a (offspring level), so all
formulations share a common metric for comparison.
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
RHO = 1e-4

THETA_VALUES = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
CBAR_OFFS_VALUES = [-0.15, -0.12, -0.10, -0.07, -0.04, 0.0]
F2_CAPS = [5, N_MATINGS]   # 5 = constrained, N_MATINGS = effectively no cap


def threshold_and_renormalize(c, sex, rho):
    c2 = c.copy()
    c2[c2 <= rho] = 0.0
    sm = c2[sex == 1].sum()
    dm = c2[sex == 0].sum()
    c2[sex == 1] *= 0.5 / sm
    c2[sex == 0] *= 0.5 / dm
    return c2


def round_to_target(values, total):
    floored = np.floor(values).astype(int)
    deficit = int(total - floored.sum())
    if deficit > 0:
        residuals = values - floored
        order = np.argsort(-residuals, kind="stable")
        floored[order[:deficit]] += 1
    return floored


def realized_stats(M, G_ds, mu_d_arr, mu_s_arr, pop_mean):
    total = int(M.sum())
    if total == 0:
        return {"total_matings": 0}
    sum_a = float(np.sum(G_ds * M))
    avg_pair_a = sum_a / total
    bv_sum = float(np.sum((mu_d_arr[:, None] + mu_s_arr[None, :]) / 2.0 * M))
    avg_bv = bv_sum / total
    sire_use = M.sum(axis=0)
    dam_use = M.sum(axis=1)
    return {
        "total_matings": total,
        "avg_pair_a": avg_pair_a,
        "avg_offspring_F": avg_pair_a / 2.0,
        "avg_offspring_bv": avg_bv,
        "genetic_gain": avg_bv - pop_mean,
        "sires_used": int((sire_use > 0).sum()),
        "max_sire_use": int(sire_use.max()),
        "dams_used": int((dam_use > 0).sum()),
    }


def main():
    print(f"loading {NPZ_DATA.name}")
    data = np.load(NPZ_DATA)
    ids, sex, mu, G = data["ids"], data["sex"], data["mu"], data["G"]
    pop_mean = float(mu.mean())
    str_ids = [str(int(i)) for i in ids]

    sire_pos = np.where(sex == 1)[0]
    dam_pos = np.where(sex == 0)[0]
    sire_ids_full = [str_ids[k] for k in sire_pos]
    dam_ids_full = [str_ids[k] for k in dam_pos]
    n_s_full, n_d_full = len(sire_ids_full), len(dam_ids_full)

    G_cross = G[np.ix_(sire_pos, dam_pos)]
    G_ds_full = G_cross.T
    mu_s_full = mu[sire_pos]
    mu_d_full = mu[dam_pos]

    s_idx_full = {s: i for i, s in enumerate(sire_ids_full)}
    d_idx_full = {d: i for i, d in enumerate(dam_ids_full)}

    rows = []
    out_csv = RESULTS / "pareto_sweep.csv"

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    # ---------------------- F1 sweep ----------------------
    print("\n" + "=" * 70)
    print("F1 sweep: theta on 0.5 c' G c, post-MA realized stats")
    print("=" * 70)

    print("building F1 stage 1 (QCQP, 3226 vars) once")
    t0 = time.time()
    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs.mod"))
    a1.set["SIRES"] = sire_ids_full
    a1.set["DAMS"] = dam_ids_full
    a1.param["mu"] = dict(zip(str_ids, mu.tolist()))
    df_G_full = pd.DataFrame(G, index=str_ids, columns=str_ids)
    a1.get_parameter("A").set_values(df_G_full)
    a1.option["solver"] = "gurobi"
    print(f"  setup time: {time.time() - t0:.1f}s")

    for theta in THETA_VALUES:
        print(f"\nF1 theta={theta}")
        log = solver_log_path("pareto_f1_ocs", theta)
        a1.option["gurobi_options"] = f"outlev=0 timelimit=600 logfile={log}"
        a1.param["c_bar"] = 2.0 * theta
        t0 = time.time()
        a1.solve()
        et1 = time.time() - t0
        if a1.solve_result != "solved":
            print(f"  stage1 FAILED: {a1.solve_result}")
            rows.append({"formulation": "F1-stage1-fail",
                         "theta": theta, "c_bar": 2 * theta,
                         "status": a1.solve_result, "solve_time": et1})
            flush()
            continue
        w_df = a1.get_variable("w").get_values().to_pandas()
        w_df.columns = ["c"]
        c = w_df["c"].reindex(str_ids).to_numpy()
        c_post = threshold_and_renormalize(c, sex, RHO)

        sel_mask_s = (sex == 1) & (c_post > 0)
        sel_mask_d = (sex == 0) & (c_post > 0)
        sire_pos_sel = np.where(sel_mask_s)[0]
        dam_pos_sel = np.where(sel_mask_d)[0]
        sel_sires = [str_ids[k] for k in sire_pos_sel]
        sel_dams = [str_ids[k] for k in dam_pos_sel]
        c_s_dict = {str_ids[k]: float(c_post[k]) for k in sire_pos_sel}
        c_d_dict = {str_ids[k]: float(c_post[k]) for k in dam_pos_sel}
        mu_s_sel = mu[sire_pos_sel]
        mu_d_sel = mu[dam_pos_sel]
        G_sub_sd = G[np.ix_(sire_pos_sel, dam_pos_sel)]
        G_sub_ds = G_sub_sd.T
        print(f"  stage1: {et1:.1f}s, sel sires={len(sel_sires)} dams={len(sel_dams)}")

        # F1-clean
        raw_s = c_post[sire_pos_sel] * 2.0 * N_MATINGS
        raw_d = c_post[dam_pos_sel] * 2.0 * N_MATINGS
        n_s_int = round_to_target(raw_s, N_MATINGS)
        n_d_int = round_to_target(raw_d, N_MATINGS)
        keep_s = n_s_int > 0
        keep_d = n_d_int > 0
        sel_sires_c = [sel_sires[i] for i in np.where(keep_s)[0]]
        sel_dams_c = [sel_dams[i] for i in np.where(keep_d)[0]]
        n_s_dict = {sel_sires_c[k]: int(n_s_int[keep_s][k]) for k in range(len(sel_sires_c))}
        n_d_dict = {sel_dams_c[k]: int(n_d_int[keep_d][k]) for k in range(len(sel_dams_c))}
        G_sub_sd_c = G_sub_sd[np.ix_(np.where(keep_s)[0], np.where(keep_d)[0])]
        a_dict = {(s, d): float(G_sub_sd_c[i, j])
                  for i, s in enumerate(sel_sires_c)
                  for j, d in enumerate(sel_dams_c)}
        a2c = AMPL()
        a2c.read(str(ROOT / "models" / "f1_ma.mod"))
        a2c.set["SIRES_SEL"] = sel_sires_c
        a2c.set["DAMS_SEL"] = sel_dams_c
        a2c.param["a"] = a_dict
        a2c.param["n_sire"] = n_s_dict
        a2c.param["n_dam"] = n_d_dict
        log = solver_log_path("pareto_f1_clean", theta)
        a2c.option["solver"] = "highs"
        a2c.option["highs_options"] = f"outlev=0 logfile={log}"
        t0 = time.time()
        a2c.solve()
        et2 = time.time() - t0
        if a2c.solve_result == "solved":
            x_df = a2c.get_variable("x").get_values().to_pandas()
            x_df.columns = ["x"]
            ss_idx = {s: i for i, s in enumerate(sel_sires_c)}
            dd_idx = {d: i for i, d in enumerate(sel_dams_c)}
            M = np.zeros((len(sel_dams_c), len(sel_sires_c)), dtype=int)
            for (s, d), r in x_df.iterrows():
                v = int(round(r["x"]))
                if v > 0:
                    M[dd_idx[d], ss_idx[s]] = v
            mu_s_sel_c = mu_s_sel[keep_s]
            mu_d_sel_c = mu_d_sel[keep_d]
            G_sub_ds_c = G_sub_sd_c.T
            stats = realized_stats(M, G_sub_ds_c, mu_d_sel_c, mu_s_sel_c, pop_mean)
            row = {"formulation": "F1-clean", "theta": theta, "c_bar": 2 * theta,
                   "Cap_s": None, "status": "solved", "solve_time": et1 + et2}
            row.update(stats)
            rows.append(row)
            flush()
            print(f"  F1-clean   gain={stats['genetic_gain']:.4f} "
                  f"pair_a={stats['avg_pair_a']:.4f} sires={stats['sires_used']}")
        else:
            print(f"  F1-clean FAILED: {a2c.solve_result}")

        # F1-GOCSMA-int
        H_dict = {(d, s): float(G_sub_ds[i, j])
                  for i, d in enumerate(sel_dams)
                  for j, s in enumerate(sel_sires)}
        a2g = AMPL()
        a2g.read(str(ROOT / "models" / "f1_ma_gocsma.mod"))
        a2g.set["DAMS_SEL"] = sel_dams
        a2g.set["SIRES_SEL"] = sel_sires
        a2g.param["H"] = H_dict
        a2g.param["c_d"] = c_d_dict
        a2g.param["c_s"] = c_s_dict
        a2g.param["kappa_d"] = KAPPA_D
        a2g.param["M_cap"] = 3
        log = solver_log_path("pareto_f1_gocsma", theta)
        a2g.option["solver"] = "highs"
        a2g.option["highs_options"] = f"outlev=0 logfile={log}"
        t0 = time.time()
        a2g.solve()
        et2 = time.time() - t0
        if a2g.solve_result == "solved":
            M_df = a2g.get_variable("M").get_values().to_pandas()
            M_df.columns = ["M"]
            ss_idx = {s: i for i, s in enumerate(sel_sires)}
            dd_idx = {d: i for i, d in enumerate(sel_dams)}
            M = np.zeros((len(sel_dams), len(sel_sires)), dtype=int)
            for (d, s), r in M_df.iterrows():
                v = int(round(r["M"]))
                if v > 0:
                    M[dd_idx[d], ss_idx[s]] = v
            stats = realized_stats(M, G_sub_ds, mu_d_sel, mu_s_sel, pop_mean)
            row = {"formulation": "F1-GOCSMA-int", "theta": theta, "c_bar": 2 * theta,
                   "Cap_s": None, "status": "solved", "solve_time": et1 + et2}
            row.update(stats)
            rows.append(row)
            flush()
            print(f"  F1-GOCSMA  gain={stats['genetic_gain']:.4f} "
                  f"pair_a={stats['avg_pair_a']:.4f} sires={stats['sires_used']}")
        else:
            print(f"  F1-GOCSMA FAILED: {a2g.solve_result}")

    # ---------------------- F2 sweep ----------------------
    print("\n" + "=" * 70)
    print(f"F2 sweep: c_bar on offspring pair-a, Cap_s in {{5, inf}}")
    print("=" * 70)

    print("building F2 (2.6M-var MIP) once")
    t0 = time.time()
    a2 = AMPL()
    a2.read(str(ROOT / "models" / "f2_joint.mod"))
    a2.set["SIRES"] = sire_ids_full
    a2.set["DAMS"] = dam_ids_full
    a2.param["mu_s"] = dict(zip(sire_ids_full, mu_s_full.tolist()))
    a2.param["mu_d"] = dict(zip(dam_ids_full, mu_d_full.tolist()))
    df_a = pd.DataFrame(G_cross, index=sire_ids_full, columns=dam_ids_full)
    a2.get_parameter("a").set_values(df_a)
    a2.param["N"] = N_MATINGS
    a2.param["Cap_d"] = {d: KAPPA_D for d in dam_ids_full}
    a2.option["solver"] = "gurobi"
    print(f"  setup time: {time.time() - t0:.1f}s")

    for cap_s in F2_CAPS:
        a2.param["Cap_s"] = {s: cap_s for s in sire_ids_full}
        cap_label = "inf" if cap_s == N_MATINGS else str(cap_s)
        for cb in CBAR_OFFS_VALUES:
            print(f"\nF2 Cap_s={cap_label}, c_bar={cb}")
            log = solver_log_path("pareto_f2", cap_label, cb)
            a2.option["gurobi_options"] = f"outlev=0 timelimit=900 logfile={log}"
            a2.param["c_bar"] = cb
            t0 = time.time()
            a2.solve()
            et = time.time() - t0
            if a2.solve_result not in ("solved", "limit"):
                print(f"  FAILED: {a2.solve_result}")
                rows.append({"formulation": f"F2-Cap{cap_label}",
                             "theta": None, "c_bar": cb,
                             "Cap_s": cap_s, "status": a2.solve_result,
                             "solve_time": et})
                flush()
                continue
            nz_df = a2.get_data("{(i,j) in {SIRES,DAMS}: x[i,j] > 0.5} x[i,j]").to_pandas()
            nz_df.columns = ["x"]
            M = np.zeros((n_d_full, n_s_full), dtype=int)
            for (s, d), r in nz_df.iterrows():
                M[d_idx_full[d], s_idx_full[s]] = int(round(r["x"]))
            stats = realized_stats(M, G_ds_full, mu_d_full, mu_s_full, pop_mean)
            row = {"formulation": f"F2-Cap{cap_label}",
                   "theta": None, "c_bar": cb,
                   "Cap_s": cap_s, "status": ampl_status(a2),
                   "solve_time": et}
            row.update(stats)
            rows.append(row)
            flush()
            print(f"  gain={stats['genetic_gain']:.4f} "
                  f"pair_a={stats['avg_pair_a']:.4f} sires={stats['sires_used']} ({et:.1f}s)")

    # ---------------------- Plot ----------------------
    print("\nbuilding plot")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        df = pd.DataFrame(rows)
        df_ok = df[df["status"].isin(("solved", "limit"))]
        fig, ax = plt.subplots(figsize=(9, 6))
        styles = {
            "F1-clean":      dict(marker="o", linestyle="-",  color="#1f77b4"),
            "F1-GOCSMA-int": dict(marker="s", linestyle="--", color="#ff7f0e"),
            "F2-Cap5":       dict(marker="^", linestyle="-",  color="#2ca02c"),
            "F2-Capinf":     dict(marker="d", linestyle="-",  color="#d62728"),
        }
        for form in styles:
            g = df_ok[df_ok.formulation == form].sort_values("avg_pair_a")
            if len(g):
                ax.plot(g["avg_pair_a"], g["genetic_gain"], label=form, **styles[form])
        ax.set_xlabel("realized avg pair relationship a (lower = less inbred offspring)")
        ax.set_ylabel("genetic gain (avg offspring TBV - pop mean)")
        ax.set_title(f"Pareto frontier on QTLMAS2010 (N={N_MATINGS}, kappa_d={KAPPA_D})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        out_png = RESULTS / "pareto_sweep.png"
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        print(f"saved plot -> {out_png}")
    except ImportError:
        print("matplotlib unavailable; skipped plot")

    print(f"\nfinal table -> {out_csv}")
    print(pd.DataFrame(rows).to_string(index=False))


def ampl_status(a):
    return a.solve_result


if __name__ == "__main__":
    main()
