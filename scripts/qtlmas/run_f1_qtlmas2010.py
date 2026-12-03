"""F1 Stage 1 on QTLMAS2010: classical OCS via Gurobi.

Mirrors GOCSMA (Waldmann 2025) which solves
    max  uhat' c
    s.t. 0.5 c' G c <= theta
         sum_{i in sires} c_i = 0.5
         sum_{i in dams}  c_i = 0.5
         c >= 0
with theta = 0.01 and a post-hoc selection threshold rho = 0.0001.

f1_ocs.mod uses the relationship-matrix form (w' A w <= c_bar). To match
GOCSMA's half-coancestry convention we feed A = G and pass c_bar = 2 * theta.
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
NPZ = ROOT / "data" / "qtlmas2010.npz"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

THETA = 0.01
RHO = 1e-4


def main() -> None:
    print(f"loading {NPZ.name}")
    data = np.load(NPZ)
    ids, sex, mu, G = data["ids"], data["sex"], data["mu"], data["G"]
    n = len(ids)
    str_ids = [str(int(i)) for i in ids]
    sire_ids = [str_ids[k] for k in range(n) if sex[k] == 1]
    dam_ids = [str_ids[k] for k in range(n) if sex[k] == 0]
    print(f"  n={n}  sires={len(sire_ids)}  dams={len(dam_ids)}")

    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f1_ocs.mod"))
    ampl.set["SIRES"] = sire_ids
    ampl.set["DAMS"] = dam_ids
    ampl.param["mu"] = dict(zip(str_ids, mu.tolist()))

    print(f"  loading dense G ({n} x {n}) into param A")
    t0 = time.time()
    df_G = pd.DataFrame(G, index=str_ids, columns=str_ids)
    ampl.get_parameter("A").set_values(df_G)
    print(f"  G loaded in {time.time() - t0:.1f}s")

    ampl.param["c_bar"] = 2.0 * THETA  # half-coancestry -> w'Aw

    print(f"solving QCQP with Gurobi (theta={THETA}, c_bar={2*THETA})")
    log = solver_log_path("f1_ocs", THETA)
    ampl.option["solver"] = "gurobi"
    ampl.option["gurobi_options"] = f"outlev=1 timelimit=1800 logfile={log}"
    print(f"  log -> {log}")

    t0 = time.time()
    ampl.solve()
    elapsed = time.time() - t0
    print(f"solve_time={elapsed:.1f}s  result={ampl.solve_result}")
    if ampl.solve_result != "solved":
        raise SystemExit(f"solver returned {ampl.solve_result}")

    obj = ampl.get_objective("Genetic_Gain").value()
    w_df = ampl.get_variable("w").get_values().to_pandas()
    w_df.columns = ["c"]
    c = w_df["c"].reindex(str_ids).to_numpy()

    half_coanc = 0.5 * float(c @ G @ c)
    sum_sires = float(c[sex == 1].sum())
    sum_dams = float(c[sex == 0].sum())
    sel = c > RHO
    n_sel_sires = int((sel & (sex == 1)).sum())
    n_sel_dams = int((sel & (sex == 0)).sum())

    print()
    print(f"objective mu'c        = {obj:.4f}")
    print(f"0.5 c'Gc realized     = {half_coanc:.6f}   (target <= {THETA})")
    print(f"sum c_sires           = {sum_sires:.6f}")
    print(f"sum c_dams            = {sum_dams:.6f}")
    print(f"max c                 = {c.max():.6f}")
    print(f"selected (c > {RHO}): {sel.sum()}  ({n_sel_sires} sires, {n_sel_dams} dams)")

    out = RESULTS / "f1_stage1_qtlmas2010.npz"
    np.savez(
        out, ids=ids, sex=sex, c=c,
        theta=THETA, rho=RHO, obj=obj,
        half_coanc=half_coanc, solve_time=elapsed,
    )
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
