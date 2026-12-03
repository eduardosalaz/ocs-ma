"""F1 Stage 2 on QTLMAS2010: three MA variants given fixed OCS contributions.

Variants:
  (1) F1-clean        : min sum a_ij x_ij, equality sum constraints,
                        fixed total N matings (pairs the existing f1_ma.mod).
  (2) F1-GOCSMA-bin   : min c_d'(H * M)c_s, kappa_d=3 max per dam, M binary
                        (reproduces GOCSMA's MB stage from GOCSMAQTLMAS.jl).
  (3) F1-GOCSMA-int   : same as bin but M in {0,1,2,3} (GOCSMA's MI stage).

All three consume the rho-thresholded contributions from
results/f1_stage1_qtlmas2010.npz and report realized stats on a common basis:
total matings, avg parental relationship, avg offspring inbreeding F,
avg offspring TBV, and GOCSMA-style genetic gain (avg offspring BV - pop mean).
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
NPZ_F1S1 = ROOT / "results" / "f1_stage1_qtlmas2010.npz"
RESULTS = ROOT / "results"

N_TARGET_CLEAN = 150   # total matings for F1-clean (matches kappa_d=3 * 50 dams budget)
KAPPA_D = 3            # max matings per dam (GOCSMA convention)


def threshold_and_renormalize(c, sex, rho):
    """Zero sub-threshold contributions then renormalize each sex to sum 0.5."""
    c2 = c.copy()
    c2[c2 <= rho] = 0.0
    sm = c2[sex == 1].sum()
    dm = c2[sex == 0].sum()
    c2[sex == 1] *= 0.5 / sm
    c2[sex == 0] *= 0.5 / dm
    return c2


def round_to_target(values, total):
    """Largest-residual integer rounding so floor+adjust sums to `total`."""
    floored = np.floor(values).astype(int)
    deficit = int(total - floored.sum())
    if deficit > 0:
        residuals = values - floored
        order = np.argsort(-residuals, kind="stable")
        floored[order[:deficit]] += 1
    return floored


def _id_index(ids):
    return {ident: k for k, ident in enumerate(ids)}


def realized_stats(M, G_sub, mu_d_arr, mu_s_arr, pop_mean):
    """Common post-hoc metrics for any MA solution.

    M : (n_dams_sel, n_sires_sel) int matrix of mating counts.
    G_sub : same shape, parental relationships.
    mu_d_arr, mu_s_arr : 1D arrays of TBVs aligned to selected sets.
    """
    total = int(M.sum())
    if total == 0:
        return {"total_matings": 0}
    sum_a = float(np.sum(G_sub * M))
    avg_pair_a = sum_a / total
    avg_F = avg_pair_a / 2.0
    bv_sum = float(np.sum((mu_d_arr[:, None] + mu_s_arr[None, :]) / 2.0 * M))
    avg_bv = bv_sum / total
    return {
        "total_matings": total,
        "avg_pair_a": avg_pair_a,
        "avg_offspring_F": avg_F,
        "avg_offspring_bv": avg_bv,
        "genetic_gain": avg_bv - pop_mean,
    }


def run_clean(sel_sires, sel_dams, n_sires_dict, n_dams_dict,
              G_sub_sd, mu_s_arr, mu_d_arr, pop_mean):
    """min sum a_ij x_ij, with x summing to n_i^s per sire and n_j^d per dam.

    G_sub_sd : (n_sires, n_dams) with rows aligned to sel_sires, cols to sel_dams.
    """
    a_dict = {(s, d): float(G_sub_sd[i, j])
              for i, s in enumerate(sel_sires)
              for j, d in enumerate(sel_dams)}
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f1_ma.mod"))
    ampl.set["SIRES_SEL"] = sel_sires
    ampl.set["DAMS_SEL"] = sel_dams
    ampl.param["a"] = a_dict
    ampl.param["n_sire"] = n_sires_dict
    ampl.param["n_dam"] = n_dams_dict
    log = solver_log_path("f1_clean_ma", len(sel_sires), len(sel_dams))
    ampl.option["solver"] = "highs"
    ampl.option["highs_options"] = f"outlev=0 logfile={log}"
    t0 = time.time()
    ampl.solve()
    elapsed = time.time() - t0
    assert ampl.solve_result == "solved", f"clean MA: {ampl.solve_result}"
    x_df = ampl.get_variable("x").get_values().to_pandas()
    x_df.columns = ["x"]
    M = np.zeros((len(sel_dams), len(sel_sires)), dtype=int)
    s_idx = _id_index(sel_sires)
    d_idx = _id_index(sel_dams)
    for (s, d), row in x_df.iterrows():
        M[d_idx[d], s_idx[s]] = int(round(row["x"]))
    G_sub_ds = G_sub_sd.T  # (dams, sires)
    stats = realized_stats(M, G_sub_ds, mu_d_arr, mu_s_arr, pop_mean)
    stats["solve_time"] = elapsed
    stats["obj"] = ampl.get_objective("Offspring_Coancestry").value()
    return stats, M


def run_gocsma(sel_sires, sel_dams, c_s_dict, c_d_dict,
               G_sub_ds, mu_s_arr, mu_d_arr, pop_mean,
               m_cap, kappa_d=KAPPA_D):
    """GOCSMA-style: min c_d'(H * M)c_s with kappa_d cap, M in {0,..,m_cap}."""
    H_dict = {(d, s): float(G_sub_ds[i, j])
              for i, d in enumerate(sel_dams)
              for j, s in enumerate(sel_sires)}
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f1_ma_gocsma.mod"))
    ampl.set["DAMS_SEL"] = sel_dams
    ampl.set["SIRES_SEL"] = sel_sires
    ampl.param["H"] = H_dict
    ampl.param["c_d"] = c_d_dict
    ampl.param["c_s"] = c_s_dict
    ampl.param["kappa_d"] = kappa_d
    ampl.param["M_cap"] = m_cap
    log = solver_log_path("f1_gocsma_ma", m_cap, kappa_d)
    ampl.option["solver"] = "highs"
    ampl.option["highs_options"] = f"outlev=0 logfile={log}"
    t0 = time.time()
    ampl.solve()
    elapsed = time.time() - t0
    assert ampl.solve_result == "solved", f"GOCSMA M_cap={m_cap}: {ampl.solve_result}"
    M_df = ampl.get_variable("M").get_values().to_pandas()
    M_df.columns = ["M"]
    M = np.zeros((len(sel_dams), len(sel_sires)), dtype=int)
    s_idx = _id_index(sel_sires)
    d_idx = _id_index(sel_dams)
    for (d, s), row in M_df.iterrows():
        M[d_idx[d], s_idx[s]] = int(round(row["M"]))
    stats = realized_stats(M, G_sub_ds, mu_d_arr, mu_s_arr, pop_mean)
    stats["solve_time"] = elapsed
    stats["obj"] = ampl.get_objective("OC_Weighted_Coancestry").value()
    return stats, M


def main():
    print(f"loading {NPZ_DATA.name}")
    data = np.load(NPZ_DATA)
    ids, sex, mu, G = data["ids"], data["sex"], data["mu"], data["G"]
    pop_mean = float(mu.mean())
    str_ids = [str(int(i)) for i in ids]

    print(f"loading {NPZ_F1S1.name}")
    f1s1 = np.load(NPZ_F1S1)
    c, theta, rho = f1s1["c"], float(f1s1["theta"]), float(f1s1["rho"])
    print(f"  theta={theta}  rho={rho}  obj_stage1={float(f1s1['obj']):.4f}")

    # rho-threshold + renormalize per sex (standard GOCSMA preprocessing)
    c_post = threshold_and_renormalize(c, sex, rho)

    # Selected sets
    sel_mask_s = (sex == 1) & (c_post > 0)
    sel_mask_d = (sex == 0) & (c_post > 0)
    sel_sires = [str_ids[k] for k in np.where(sel_mask_s)[0]]
    sel_dams = [str_ids[k] for k in np.where(sel_mask_d)[0]]
    print(f"  selected sires={len(sel_sires)}  dams={len(sel_dams)}")

    # Per-sex contribution dicts (string id -> contribution)
    c_s_dict = {str_ids[k]: float(c_post[k]) for k in np.where(sel_mask_s)[0]}
    c_d_dict = {str_ids[k]: float(c_post[k]) for k in np.where(sel_mask_d)[0]}

    # Aligned arrays (mu, G submatrix) for selected
    sire_pos = np.where(sel_mask_s)[0]
    dam_pos = np.where(sel_mask_d)[0]
    mu_s_arr = mu[sire_pos]
    mu_d_arr = mu[dam_pos]
    G_sub_sd = G[np.ix_(sire_pos, dam_pos)]   # (sires, dams)
    G_sub_ds = G_sub_sd.T                      # (dams, sires)

    results = {}

    # ---------------- Variant 1: F1-clean ----------------
    print()
    print("=" * 64)
    print(f"F1-clean: min sum a_ij x_ij, fixed N={N_TARGET_CLEAN}")
    print("=" * 64)
    raw_s = c_post[sire_pos] * 2.0 * N_TARGET_CLEAN
    raw_d = c_post[dam_pos] * 2.0 * N_TARGET_CLEAN
    n_s_int = round_to_target(raw_s, N_TARGET_CLEAN)
    n_d_int = round_to_target(raw_d, N_TARGET_CLEAN)
    print(f"  rounded: sum n_sire={n_s_int.sum()}  sum n_dam={n_d_int.sum()}")
    keep_s = n_s_int > 0
    keep_d = n_d_int > 0
    sel_sires_c = [sel_sires[i] for i in np.where(keep_s)[0]]
    sel_dams_c = [sel_dams[i] for i in np.where(keep_d)[0]]
    n_s_dict = {sel_sires_c[k]: int(n_s_int[keep_s][k]) for k in range(len(sel_sires_c))}
    n_d_dict = {sel_dams_c[k]: int(n_d_int[keep_d][k]) for k in range(len(sel_dams_c))}
    G_sub_sd_c = G_sub_sd[np.ix_(np.where(keep_s)[0], np.where(keep_d)[0])]
    mu_s_c = mu_s_arr[keep_s]
    mu_d_c = mu_d_arr[keep_d]
    print(f"  active sires={len(sel_sires_c)}  active dams={len(sel_dams_c)} "
          f"(after rounding to nonzero)")
    stats_c, _ = run_clean(sel_sires_c, sel_dams_c, n_s_dict, n_d_dict,
                           G_sub_sd_c, mu_s_c, mu_d_c, pop_mean)
    results["F1-clean"] = stats_c

    # ---------------- Variant 2: F1-GOCSMA binary ----------------
    print()
    print("=" * 64)
    print("F1-GOCSMA-bin: min c_d'(H*M)c_s, kappa_d=3, M binary")
    print("=" * 64)
    stats_b, _ = run_gocsma(sel_sires, sel_dams, c_s_dict, c_d_dict,
                            G_sub_ds, mu_s_arr, mu_d_arr, pop_mean, m_cap=1)
    results["F1-GOCSMA-bin"] = stats_b

    # ---------------- Variant 3: F1-GOCSMA integer ----------------
    print()
    print("=" * 64)
    print("F1-GOCSMA-int: same but M in {0,1,2,3}")
    print("=" * 64)
    stats_i, _ = run_gocsma(sel_sires, sel_dams, c_s_dict, c_d_dict,
                            G_sub_ds, mu_s_arr, mu_d_arr, pop_mean, m_cap=3)
    results["F1-GOCSMA-int"] = stats_i

    # ---------------- Summary ----------------
    print()
    print("=" * 80)
    print("SUMMARY (population TBV mean = {:.4f})".format(pop_mean))
    print("=" * 80)
    cols = ["total_matings", "avg_pair_a", "avg_offspring_F",
            "avg_offspring_bv", "genetic_gain", "obj", "solve_time"]
    df = pd.DataFrame({k: results[k] for k in results}).T[cols]
    print(df.to_string(float_format=lambda x: f"{x:.4f}"))

    out = RESULTS / "f1_stage2_qtlmas2010.npz"
    np.savez(out, **{f"{k}_{c}": v for k, stats in results.items()
                     for c, v in stats.items()})
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
