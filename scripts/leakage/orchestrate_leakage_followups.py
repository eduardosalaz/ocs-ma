"""Orchestrate the constraint-leakage follow-ups (referee step 2/3).

Waits for the 30-minute matched F3-sparse sweep (run_f3_matched_rerun.py,
18 cells) to finish, then runs, sequentially:

  A. analyze_pairset_restriction.py   - pair-set channel audit (cheap)
  B. summarize_matched_bounds.py      - bound intervals at uniform budget
  C. run_f3_matched_rerun.py --redo-limit --time-limit 10800
                                      - extended pass on unconverged cells
  D. run_f3_dense_matched.py          - dense >= certificate on QTLMAS
  E. summarize_matched_bounds.py      - final table incl. ext + dense

Each phase's stdout goes to results/logs/orchestrator/<phase>.log,
matching the run_all_experiments.py convention. A phase failure is
logged and the chain continues (later phases have their own resume
support and can be re-run by hand).

Usage:
    python scripts/leakage/orchestrate_leakage_followups.py
"""
from pathlib import Path
import subprocess
import sys
import time
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
ORCH_LOGS = ROOT / "results" / "logs" / "orchestrator"
MATCHED_CSV = ROOT / "results" / "f3_matched_rerun.csv"
EXPECTED_CELLS = 18
POLL_S = 120

PHASES = [
    ("A_pairset_restriction",
     [PY, str(ROOT / "scripts" / "leakage" / "analyze_pairset_restriction.py")]),
    ("B_bounds_uniform_budget",
     [PY, str(ROOT / "scripts" / "leakage" / "summarize_matched_bounds.py")]),
    ("C_ext_resolve_limit_cells",
     [PY, str(ROOT / "scripts" / "leakage" / "run_f3_matched_rerun.py"), "--redo-limit",
      "--time-limit", "10800", "--out",
      str(ROOT / "results" / "f3_matched_rerun_ext.csv")]),
    ("D_dense_certificate_qtlmas",
     [PY, str(ROOT / "scripts" / "leakage" / "run_f3_dense_matched.py"), "--time-limit", "7200"]),
    ("E_bounds_final",
     [PY, str(ROOT / "scripts" / "leakage" / "summarize_matched_bounds.py")]),
]


def matched_sweep_done():
    if not MATCHED_CSV.exists():
        return False
    try:
        df = pd.read_csv(MATCHED_CSV)
    except Exception:
        return False
    settled = df[df["status"].isin(("solved", "limit"))]
    return len(settled) >= EXPECTED_CELLS


def main():
    ORCH_LOGS.mkdir(parents=True, exist_ok=True)
    print(f"waiting for {MATCHED_CSV.name} to reach "
          f"{EXPECTED_CELLS} settled cells (poll {POLL_S}s)")
    while not matched_sweep_done():
        time.sleep(POLL_S)
    print("matched sweep complete; grace 60s for final flush")
    time.sleep(60)

    for name, cmd in PHASES:
        log_path = ORCH_LOGS / f"{name}.log"
        print(f"\n=== phase {name} ===\n  cmd: {' '.join(cmd)}\n"
              f"  log: {log_path}")
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=fh,
                                  stderr=subprocess.STDOUT)
        status = "ok" if proc.returncode == 0 else f"EXIT {proc.returncode}"
        print(f"  {status} in {time.time() - t0:.0f}s")

    print("\nall phases finished")


if __name__ == "__main__":
    main()
