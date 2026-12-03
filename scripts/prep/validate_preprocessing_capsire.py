"""Validate per-dam Pareto preprocessing under finite Cap_s.

The theorem in math_models.md §11.2 proves preprocessing is exact under
unconstrained per-sire capacity. Under finite Cap_s the swap argument
breaks (a swap might violate the dominator's sire cap). This script
empirically tests whether the optimum is preserved on QTLMAS2010 at a
range of Cap_s values, by comparing F2-full vs F2-sparse at each Cap_s.

For each Cap_s in {3, 5, 10, 15, 20}:
  - Solve F2-full (2.6M variables) at fixed c_bar_o = -0.10
  - Solve F2-sparse (~14K variables, preprocessed)
  - Record both objectives, the relative gap, sires_used, max_sire_use
  - Flag if the sparse optimum is meaningfully worse (> 0.1% below full)

Saves results/preprocessing_capsire_validation.csv plus a summary line.

Total expected runtime: ~10 min (5 cells * (~75 s full + ~2 s sparse)).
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
RESULTS = ROOT / "results"

N_MATINGS = 150
KAPPA_D = 3
C_BAR = -0.10
CAP_S_VALUES = [3, 5, 10, 15, 20]
TIME_LIMIT = 1200   # seconds; F2-full timed out at 76s on Cap_s=inf so generous


def build_pieces():
    print(f"loading {NPZ_DATA.name}")
    data = load_data(NPZ_DATA)
    sex, mu, G = data["sex"], data["mu"], data["G"]
    str_ids = [str(int(i)) for i in data["ids"]]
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
    print(f"  pairs full={n_s*n_d:,}  kept={n_kept:,}")

    return dict(
        sex=sex, mu=mu, G=G, str_ids=str_ids,
        sire_ids=sire_ids, dam_ids=dam_ids, n_s=n_s, n_d=n_d,
        G_cross=G_cross, G_ds=G_ds, mu_s=mu_s, mu_d=mu_d,
        keep_idx=keep_idx, pair_tuples=pair_tuples, n_kept=n_kept,
        sire_pos=sire_pos, dam_pos=dam_pos,
    )


def solve_full(d, cap_s):
    """F2-full: original 2.6M-variable model."""
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f2_joint.mod"))
    ampl.set["SIRES"] = d["sire_ids"]
    ampl.set["DAMS"] = d["dam_ids"]
    ampl.param["mu_s"] = dict(zip(d["sire_ids"], d["mu_s"].tolist()))
    ampl.param["mu_d"] = dict(zip(d["dam_ids"], d["mu_d"].tolist()))
    df_a = pd.DataFrame(d["G_cross"], index=d["sire_ids"], columns=d["dam_ids"])
    ampl.get_parameter("a").set_values(df_a)
    ampl.param["N"] = N_MATINGS
    ampl.param["c_bar"] = C_BAR
    ampl.param["Cap_s"] = {s: cap_s for s in d["sire_ids"]}
    ampl.param["Cap_d"] = {dd: KAPPA_D for dd in d["dam_ids"]}
    log = solver_log_path("preproc_validate_full", cap_s)
    ampl.option["solver"] = "gurobi"
    ampl.option["gurobi_options"] = f"outlev=0 timelimit={TIME_LIMIT} logfile={log}"
    t0 = time.time()
    ampl.solve()
    elapsed = time.time() - t0
    if ampl.solve_result not in ("solved", "limit"):
        return {"status": ampl.solve_result, "solve_time": elapsed}
    obj = ampl.get_objective("Genetic_Gain").value()
    nz = ampl.get_data("{(i,j) in {SIRES,DAMS}: x[i,j] > 0.5} x[i,j]").to_pandas()
    nz.columns = ["x"]
    s_idx = {s: i for i, s in enumerate(d["sire_ids"])}
    dd_idx = {dd: i for i, dd in enumerate(d["dam_ids"])}
    M = np.zeros((d["n_d"], d["n_s"]), dtype=int)
    for (s, dd), r in nz.iterrows():
        M[dd_idx[dd], s_idx[s]] = int(round(r["x"]))
    sire_use = M.sum(axis=0)
    return {
        "status": ampl.solve_result, "solve_time": elapsed, "obj": obj,
        "sires_used": int((sire_use > 0).sum()),
        "max_sire_use": int(sire_use.max()),
    }


def solve_sparse(d, cap_s):
    """F2-sparse: preprocessed 14K-variable model."""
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
    ampl.param["N"] = N_MATINGS
    ampl.param["c_bar"] = C_BAR
    ampl.param["Cap_s"] = {s: cap_s for s in d["sire_ids"]}
    ampl.param["Cap_d"] = {dd: KAPPA_D for dd in d["dam_ids"]}
    log = solver_log_path("preproc_validate_sparse", cap_s)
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
    sire_use = M.sum(axis=0)
    return {
        "status": ampl.solve_result, "solve_time": elapsed, "obj": obj,
        "sires_used": int((sire_use > 0).sum()),
        "max_sire_use": int(sire_use.max()),
    }


def main():
    d = build_pieces()
    rows = []
    out_csv = RESULTS / "preprocessing_capsire_validation.csv"

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    for cap_s in CAP_S_VALUES:
        print(f"\n=== Cap_s = {cap_s} ===")
        print("  full F2 (2.6M vars)...")
        full = solve_full(d, cap_s)
        print(f"    status={full.get('status')}  obj={full.get('obj')}  "
              f"time={full.get('solve_time'):.1f}s")
        print("  sparse F2 (14K vars)...")
        sparse = solve_sparse(d, cap_s)
        print(f"    status={sparse.get('status')}  obj={sparse.get('obj')}  "
              f"time={sparse.get('solve_time'):.1f}s")

        if full.get("obj") is not None and sparse.get("obj") is not None:
            obj_full = full["obj"]
            obj_sparse = sparse["obj"]
            gap = (obj_full - obj_sparse) / max(abs(obj_full), 1e-9)
            print(f"  obj_full - obj_sparse = {obj_full - obj_sparse:+.4f}  "
                  f"({100*gap:+.4f}%)")
            preserves = abs(obj_full - obj_sparse) / max(abs(obj_full), 1e-9) < 1e-3
            verdict = "PRESERVED" if preserves else "DIFFERENT"
        else:
            obj_full = full.get("obj")
            obj_sparse = sparse.get("obj")
            gap = None
            preserves = None
            verdict = "n/a"

        rows.append({
            "Cap_s": cap_s, "c_bar": C_BAR, "N": N_MATINGS, "kappa_d": KAPPA_D,
            "full_status": full.get("status"),
            "full_obj": obj_full,
            "full_time_s": full.get("solve_time"),
            "full_sires_used": full.get("sires_used"),
            "full_max_sire_use": full.get("max_sire_use"),
            "sparse_status": sparse.get("status"),
            "sparse_obj": obj_sparse,
            "sparse_time_s": sparse.get("solve_time"),
            "sparse_sires_used": sparse.get("sires_used"),
            "sparse_max_sire_use": sparse.get("max_sire_use"),
            "rel_gap": gap,
            "preprocessing_preserves_optimum": preserves,
            "verdict": verdict,
        })
        flush()

    df = pd.DataFrame(rows)
    print()
    print("=" * 80)
    print("Variable preprocessing validation under finite Cap_s")
    print("=" * 80)
    cols = ["Cap_s", "full_obj", "sparse_obj", "rel_gap", "verdict",
            "full_time_s", "sparse_time_s",
            "full_sires_used", "sparse_sires_used"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nsaved -> {out_csv}")


if __name__ == "__main__":
    main()
