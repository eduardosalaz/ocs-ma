"""F5 sweep at tight operational settings: quantify the operational gap.

The default F5 single-point on QTLMAS2010 (min_use_s=3, max_sires=30,
max_dams=100) returns gain identical to F4-sparse: the operational
constraints don't bind. To make the operational gap visible we tighten
each axis in turn while leaving the others slack.

Two 1D sweeps:

  Sweep A (max_sires): vary max_sires in {10, 15, 20, 25, 30, inf}
                       with min_use_s = 1 (slack), min_use_d = 1, max_dams = 200.
                       Reveals the cost of forcing F4's natural sire-count
                       (typically 25-27) down to 10-15.

  Sweep B (min_use_s): vary min_use_s in {1, 3, 5, 7, 10}
                       with max_sires = 200 (slack), max_dams = 200.
                       Reveals the cost of "if a sire is used, use it >=k times"
                       semi-continuous threshold.

For each cell, computes operational gap = F4_gain - F5_gain on the same
(theta_p, c_bar_o) operating point.

Saves results/f5_tight_sweep.csv plus a printed summary.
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
from ocs_utils import load_data, split_by_sex, per_dam_pareto_mask, solver_log_path

ROOT = Path(__file__).resolve().parents[2]
NPZ_DATA = ROOT / "data" / "qtlmas2010.npz"
NPZ_PAIRS = ROOT / "results" / "preprocessing_pairs.npz"
RESULTS = ROOT / "results"

N_MATINGS = 150
KAPPA_D = 3
THETA_P = 0.01
C_BAR_O = -0.05
TIME_LIMIT = 1800

# Sweep A: max_sires (with min_use_s = 1, slack)
MAX_SIRES_VALUES = [10, 15, 20, 25, 30, N_MATINGS]   # last = effectively no cap
# Sweep B: min_use_s (with max_sires = N, slack)
MIN_USE_VALUES = [1, 3, 5, 7, 10]


def build_pieces():
    print(f"loading {NPZ_DATA.name}")
    data = load_data(NPZ_DATA)
    sex, mu, G = data["sex"], data["mu"], data["G"]
    pop_mean = float(mu.mean())
    n = len(sex)
    str_ids = [str(int(i)) for i in data["ids"]]
    sire_pos, dam_pos = split_by_sex(sex)
    sire_ids = [str_ids[k] for k in sire_pos]
    dam_ids = [str_ids[k] for k in dam_pos]
    n_s, n_d = len(sire_ids), len(dam_ids)
    G_cross = G[np.ix_(sire_pos, dam_pos)]
    G_ds = G_cross.T
    mu_s = mu[sire_pos]
    mu_d = mu[dam_pos]

    pp = np.load(NPZ_PAIRS)
    keep = pp["keep"]
    keep_idx = np.where(keep)
    pair_tuples = [(sire_ids[s], dam_ids[d]) for s, d in zip(*keep_idx)]
    n_kept = int(keep.sum())
    print(f"  pairs kept: {n_kept:,}")

    return dict(
        n=n, sex=sex, mu=mu, G=G, pop_mean=pop_mean, str_ids=str_ids,
        sire_pos=sire_pos, dam_pos=dam_pos,
        sire_ids=sire_ids, dam_ids=dam_ids, n_s=n_s, n_d=n_d,
        G_cross=G_cross, G_ds=G_ds, mu_s=mu_s, mu_d=mu_d,
        keep=keep, keep_idx=keep_idx, pair_tuples=pair_tuples, n_kept=n_kept,
    )


def solve_f5(d, max_sires, max_dams, min_use_s, min_use_d, label):
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f5_joint_sparse.mod"))
    ampl.set["SIRES"] = d["sire_ids"]
    ampl.set["DAMS"] = d["dam_ids"]
    ampl.set["PAIRS"] = d["pair_tuples"]
    ampl.param["mu_s"] = dict(zip(d["sire_ids"], d["mu_s"].tolist()))
    ampl.param["mu_d"] = dict(zip(d["dam_ids"], d["mu_d"].tolist()))
    df_A = pd.DataFrame(d["G"], index=d["str_ids"], columns=d["str_ids"])
    ampl.get_parameter("A").set_values(df_A)
    ampl.param["N"] = N_MATINGS
    ampl.param["theta_p"] = THETA_P
    ampl.param["c_bar_o"] = C_BAR_O
    ampl.param["Cap_s"] = {s: N_MATINGS for s in d["sire_ids"]}
    ampl.param["Cap_d"] = {dd: KAPPA_D for dd in d["dam_ids"]}
    ampl.param["min_use_s"] = min_use_s
    ampl.param["min_use_d"] = min_use_d
    ampl.param["max_sires"] = max_sires
    ampl.param["max_dams"] = max_dams

    log = solver_log_path("f5_tight", label)
    ampl.option["solver"] = "gurobi"
    ampl.option["gurobi_options"] = f"outlev=0 timelimit={TIME_LIMIT} logfile={log}"

    t0 = time.time()
    ampl.solve()
    elapsed = time.time() - t0
    if ampl.solve_result not in ("solved", "limit"):
        return {"status": ampl.solve_result, "solve_time": elapsed}

    obj = ampl.get_objective("Genetic_Gain").value()
    nz = ampl.get_data("{(i,j) in PAIRS: x[i,j] > 0.5} x[i,j]").to_pandas()
    nz.columns = ["x"]
    s_idx = {s: i for i, s in enumerate(d["sire_ids"])}
    dd_idx = {dd: i for i, dd in enumerate(d["dam_ids"])}
    M = np.zeros((d["n_d"], d["n_s"]), dtype=int)
    for (s, dd), r in nz.iterrows():
        M[dd_idx[dd], s_idx[s]] = int(round(r["x"]))

    total = int(M.sum())
    sum_a = float(np.sum(d["G_ds"] * M))
    avg_pair_a = sum_a / total
    bv_sum = float(np.sum((d["mu_d"][:, None] + d["mu_s"][None, :]) / 2.0 * M))
    avg_bv = bv_sum / total
    gain = avg_bv - d["pop_mean"]
    sire_use = M.sum(axis=0)
    sires_used = int((sire_use > 0).sum())
    max_sire_use = int(sire_use.max())
    min_used_sire_use = int(sire_use[sire_use > 0].min()) if sires_used > 0 else 0
    return {
        "status": ampl.solve_result, "solve_time": elapsed,
        "obj": obj, "gain": gain, "avg_pair_a": avg_pair_a,
        "total_matings": total,
        "sires_used": sires_used, "max_sire_use": max_sire_use,
        "min_used_sire_use": min_used_sire_use,
    }


def get_f4_baseline_gain():
    f4 = ROOT / "results" / "f4_sparse_qtlmas2010.npz"
    if not f4.exists():
        print("WARN: F4 baseline not found; operational gap will be NaN")
        return None
    return float(np.load(f4)["genetic_gain"])


def main():
    d = build_pieces()
    f4_gain = get_f4_baseline_gain()
    print(f"F4 baseline gain (theta_p=0.01, c_bar_o=-0.05): {f4_gain}")

    rows = []
    out_csv = RESULTS / "f5_tight_sweep.csv"

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    # Sweep A: max_sires
    print("\n" + "=" * 70)
    print("Sweep A: max_sires (min_use_s = 1)")
    print("=" * 70)
    for max_s in MAX_SIRES_VALUES:
        label_A = f"maxS_{max_s}"
        print(f"\n--- F5 max_sires={max_s} (min_use_s=1) ---")
        res = solve_f5(d, max_sires=max_s, max_dams=200,
                       min_use_s=1, min_use_d=1, label=label_A)
        op_gap = (f4_gain - res.get("gain")) if res.get("gain") is not None and f4_gain else None
        rows.append({
            "sweep": "max_sires", "param_max_sires": max_s, "param_min_use_s": 1,
            **res,
            "operational_gap_vs_F4": op_gap,
        })
        flush()
        print(f"  gain={res.get('gain')}  sires_used={res.get('sires_used')}  "
              f"max_use={res.get('max_sire_use')}  op_gap={op_gap}  "
              f"({res.get('solve_time'):.1f}s)")

    # Sweep B: min_use_s
    print("\n" + "=" * 70)
    print("Sweep B: min_use_s (max_sires = 200)")
    print("=" * 70)
    for min_u in MIN_USE_VALUES:
        label_B = f"minU_{min_u}"
        print(f"\n--- F5 min_use_s={min_u} (max_sires=200) ---")
        res = solve_f5(d, max_sires=200, max_dams=200,
                       min_use_s=min_u, min_use_d=1, label=label_B)
        op_gap = (f4_gain - res.get("gain")) if res.get("gain") is not None and f4_gain else None
        rows.append({
            "sweep": "min_use_s", "param_max_sires": 200, "param_min_use_s": min_u,
            **res,
            "operational_gap_vs_F4": op_gap,
        })
        flush()
        print(f"  gain={res.get('gain')}  sires_used={res.get('sires_used')}  "
              f"min_used_use={res.get('min_used_sire_use')}  op_gap={op_gap}  "
              f"({res.get('solve_time'):.1f}s)")

    df = pd.DataFrame(rows)
    print()
    print("=" * 80)
    print("F5 operational gap sweep")
    print("=" * 80)
    print(f"F4 baseline gain: {f4_gain}")
    cols = ["sweep", "param_max_sires", "param_min_use_s",
            "gain", "operational_gap_vs_F4",
            "sires_used", "max_sire_use", "min_used_sire_use",
            "avg_pair_a", "solve_time"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nsaved -> {out_csv}")


if __name__ == "__main__":
    main()
