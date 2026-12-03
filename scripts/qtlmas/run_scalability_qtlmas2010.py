"""Scalability study via random subsampling of QTLMAS2010.

For each instance size (n_s, n_d), draw n_s sires and n_d dams uniformly
from QTLMAS2010 (fixed seed for reproducibility), apply per-dam Pareto
preprocessing, and solve F2-sparse, F3-sparse, and F4-sparse.

Records solve time, LP/QC relaxation gap (when reported by Gurobi via
solve_result), and preprocessing reduction ratio per (size, formulation).

Total expected runtime: 30-90 min depending on largest sizes.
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
from ocs_utils import (
    load_data, split_by_sex, per_dam_pareto_mask, solver_log_path
)

ROOT = Path(__file__).resolve().parents[2]
NPZ_DATA = ROOT / "data" / "qtlmas2010.npz"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

SIZES = [(50, 50), (100, 100), (250, 250), (500, 500), (815, 797)]
KAPPA_D = 3
THETA_P = 0.01
C_BAR_O = 0.0       # loose offspring bound; primary constraint is parental
SEED = 42


def subsample(sex, n_sires, n_dams, rng):
    sire_pos_all = np.where(sex == 1)[0]
    dam_pos_all = np.where(sex == 0)[0]
    sire_pos = np.sort(rng.choice(sire_pos_all, size=n_sires, replace=False))
    dam_pos = np.sort(rng.choice(dam_pos_all, size=n_dams, replace=False))
    return sire_pos, dam_pos


def setup_common(ampl, sire_ids, dam_ids, mu_s, mu_d, G_sub_full,
                 str_ids_full, full_n, pair_tuples, N_matings,
                 form, G_cross, keep_idx):
    """Common AMPL data load shared by sparse F2/F3/F4 models.

    F2's .mod uses sparse `param a {PAIRS}`; F3/F4 use full `param A {C, C}`.
    """
    ampl.set["SIRES"] = sire_ids
    ampl.set["DAMS"] = dam_ids
    ampl.set["PAIRS"] = pair_tuples
    ampl.param["mu_s"] = dict(zip(sire_ids, mu_s.tolist()))
    ampl.param["mu_d"] = dict(zip(dam_ids, mu_d.tolist()))
    if form == "F2":
        a_dict = {(sire_ids[s], dam_ids[d]): float(G_cross[s, d])
                  for s, d in zip(*keep_idx)}
        ampl.param["a"] = a_dict
    else:
        df_A = pd.DataFrame(G_sub_full, index=str_ids_full, columns=str_ids_full)
        ampl.get_parameter("A").set_values(df_A)
    ampl.param["N"] = N_matings
    ampl.param["Cap_s"] = {s: N_matings for s in sire_ids}
    ampl.param["Cap_d"] = {d: KAPPA_D for d in dam_ids}


def main():
    print(f"loading {NPZ_DATA.name}")
    data = load_data(NPZ_DATA)
    sex, mu, G_full = data["sex"], data["mu"], data["G"]
    pop_mean_full = float(mu.mean())
    rng = np.random.default_rng(SEED)
    n_full = len(sex)
    print(f"  n={n_full}  full sires={int((sex==1).sum())}  "
          f"full dams={int((sex==0).sum())}")

    rows = []
    out_csv = RESULTS / "scalability_qtlmas2010.csv"

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    for (n_s, n_d) in SIZES:
        size_label = f"{n_s}x{n_d}"
        print()
        print("=" * 70)
        print(f"SIZE {size_label}  (sires={n_s}  dams={n_d})")
        print("=" * 70)

        sire_pos, dam_pos = subsample(sex, n_s, n_d, rng)
        candidates_pos = np.concatenate([sire_pos, dam_pos])
        n_cand = len(candidates_pos)
        # Reduced submatrix indexed locally (0..n_cand-1)
        G_sub = G_full[np.ix_(candidates_pos, candidates_pos)]
        mu_sub = mu[candidates_pos]
        # Local string IDs in the reduced instance
        str_ids = [f"i{k}" for k in range(n_cand)]
        sire_ids = [f"i{k}" for k in range(n_s)]
        dam_ids = [f"i{k}" for k in range(n_s, n_cand)]
        mu_s = mu_sub[:n_s]
        mu_d = mu_sub[n_s:]
        G_cross = G_sub[:n_s, n_s:]                      # (n_s, n_d)

        # Per-dam Pareto preprocessing on this reduced instance
        t0 = time.time()
        keep = per_dam_pareto_mask(mu_s, G_cross)
        prep_time = time.time() - t0
        n_pairs_full = n_s * n_d
        n_kept = int(keep.sum())
        print(f"  pairs full={n_pairs_full:,}  kept={n_kept:,}  "
              f"({100*n_kept/n_pairs_full:.2f}%, {prep_time*1000:.0f}ms)")
        keep_idx = np.where(keep)
        pair_tuples = [(sire_ids[s], dam_ids[d]) for s, d in zip(*keep_idx)]

        # Match the matings count to dam-availability so all sizes solve cleanly
        N_matings = max(n_d, 50)

        for form in ("F2", "F3", "F4"):
            print(f"\n  >>> {form}-sparse on {size_label} <<<")
            mod = {
                "F2": "f2_joint_sparse.mod",
                "F3": "f3_joint_sparse.mod",
                "F4": "f4_joint_sparse.mod",
            }[form]

            ampl = AMPL()
            ampl.read(str(ROOT / "models" / mod))
            t0 = time.time()
            setup_common(ampl, sire_ids, dam_ids, mu_s, mu_d, G_sub,
                         str_ids, n_cand, pair_tuples, N_matings,
                         form, G_cross, keep_idx)
            if form == "F2":
                ampl.param["c_bar"] = C_BAR_O
            elif form == "F3":
                ampl.param["theta"] = THETA_P
            else:
                ampl.param["theta_p"] = THETA_P
                ampl.param["c_bar_o"] = C_BAR_O
            setup_time = time.time() - t0

            log = solver_log_path("scalability", form, size_label)
            ampl.option["solver"] = "gurobi"
            ampl.option["gurobi_options"] = (
                f"outlev=0 timelimit=1800 logfile={log}"
            )

            t0 = time.time()
            ampl.solve()
            solve_time = time.time() - t0
            status = ampl.solve_result
            obj = None
            if status in ("solved", "limit"):
                try:
                    obj = ampl.get_objective("Genetic_Gain").value()
                except Exception:
                    obj = None
            print(f"    setup={setup_time:.1f}s  solve={solve_time:.1f}s  "
                  f"status={status}  obj={obj}")
            rows.append({
                "size": size_label, "n_sires": n_s, "n_dams": n_d,
                "formulation": form, "status": status,
                "n_pairs_full": n_pairs_full, "n_pairs_kept": n_kept,
                "preprocessing_reduction": n_pairs_full / max(n_kept, 1),
                "prep_time_s": prep_time, "setup_time_s": setup_time,
                "solve_time_s": solve_time, "objective": obj,
                "N_matings": N_matings,
            })
            flush()

    print()
    print("=" * 70)
    print("scalability summary")
    print("=" * 70)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\nsaved -> {out_csv}")


if __name__ == "__main__":
    main()
