"""Regenerate every experiment from scratch.

Run outside Claude Code, e.g.:
    python scripts/qtlmas/run_all_experiments.py

Each experiment runs as a separate subprocess; stdout/stderr is captured
to results/logs/orchestrator/<script>.log. The orchestrator prints a
timestamped status line per experiment, continues on failure, and writes
a final summary table to results/orchestrator_summary.csv.

Expected total runtime: ~6-8 hours (dominated by F4 2D sweep).

To rerun a subset, comment out lines in EXPERIMENTS below.
"""
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable
LOG_DIR = ROOT / "results" / "logs" / "orchestrator"
LOG_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_CSV = ROOT / "results" / "orchestrator_summary.csv"

# (script, description, ETA in minutes, requires_files)
# requires_files lists prerequisite outputs; if missing the experiment is skipped.
EXPERIMENTS = [
    ("prep/load_qtlmas2010.py",          "build data/qtlmas2010.npz",     0.2,  []),
    ("prep/run_preprocessing.py",         "Pareto pair mask",              0.1,  ["data/qtlmas2010.npz"]),

    # F1
    ("qtlmas/run_f1_qtlmas2010.py",         "F1 stage 1 (QCQP)",             1,    ["data/qtlmas2010.npz"]),
    ("qtlmas/run_f1_stage2_qtlmas2010.py",  "F1 stage 2 (3 variants)",       1,    ["results/f1_stage1_qtlmas2010.npz"]),

    # F2
    ("qtlmas/run_f2_qtlmas2010.py",         "F2 single-point (2.6M vars)",   3,    ["data/qtlmas2010.npz"]),
    ("qtlmas/run_f2_capsire_sweep.py",      "F2 Cap_s sensitivity sweep",    6,    ["data/qtlmas2010.npz"]),
    ("qtlmas/run_f2_sparse_qtlmas2010.py",  "F2-sparse + validation",        1,    ["results/preprocessing_pairs.npz"]),

    # F3
    ("qtlmas/run_f3_sparse_qtlmas2010.py",  "F3-sparse single",              12,   ["results/preprocessing_pairs.npz"]),
    ("qtlmas/run_f3_socp_qtlmas2010.py",    "F3-SOCP solo (full Cholesky)",  30,   ["data/qtlmas2010.npz"]),
    ("qtlmas/run_f3_qtlmas2010.py",         "F3-MIQCQP dense (2.6M vars)",   45,   ["data/qtlmas2010.npz"]),

    # F4
    ("qtlmas/run_f4_sparse_qtlmas2010.py",  "F4-sparse single",              12,   ["results/preprocessing_pairs.npz"]),
    ("qtlmas/run_f4_qtlmas2010.py",         "F4-MIQCQP dense",               60,   ["data/qtlmas2010.npz"]),

    # F5
    ("qtlmas/run_f5_sparse_qtlmas2010.py",  "F5-sparse (operational)",       20,   ["results/preprocessing_pairs.npz"]),

    # Sweeps
    ("qtlmas/run_pareto_sweep.py",          "F1+F2 Pareto sweep",            25,   ["data/qtlmas2010.npz"]),
    ("qtlmas/run_f3_pareto_sweep.py",       "F3 Pareto sweep (sparse)",      75,   ["results/preprocessing_pairs.npz"]),
    ("qtlmas/run_f4_pareto_sweep.py",       "F4 2D sweep (sparse, 5x5)",     240,  ["results/preprocessing_pairs.npz"]),

    # Scalability (new)
    ("qtlmas/run_scalability_qtlmas2010.py", "scalability subsample sweep",  60,   ["data/qtlmas2010.npz"]),
]


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt_duration(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"


def required_present(reqs):
    return all((ROOT / r).exists() for r in reqs)


def main():
    total_start = time.time()
    print(f"=== run_all_experiments.py started {stamp()} ===")
    print(f"writing per-script logs to {LOG_DIR}")
    print(f"summary -> {SUMMARY_CSV}")
    eta_total = sum(eta for _, _, eta, _ in EXPERIMENTS)
    print(f"estimated total: ~{eta_total:.0f} min ({eta_total/60:.1f} h)\n")

    summary = []
    for script, desc, eta, reqs in EXPERIMENTS:
        log_path = LOG_DIR / f"{Path(script).stem}.log"
        print(f"[{stamp()}] >>> {script}  ({desc})  eta ~{eta:.0f} min")
        if not required_present(reqs):
            missing = [r for r in reqs if not (ROOT / r).exists()]
            print(f"  SKIPPED -- missing prerequisites: {missing}")
            summary.append({
                "script": script, "description": desc,
                "status": "skipped", "duration_s": 0,
                "log": str(log_path), "missing_inputs": ";".join(missing),
            })
            continue

        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"=== {script} started {stamp()} ===\n\n")
            f.flush()
            proc = subprocess.run(
                [PYTHON, str(ROOT / "scripts" / script)],
                cwd=str(ROOT),
                stdout=f, stderr=subprocess.STDOUT,
                text=True,
            )
        dur = time.time() - t0
        ok = proc.returncode == 0
        tag = "OK" if ok else f"FAIL exit={proc.returncode}"
        print(f"  {tag}  in {fmt_duration(dur)}  log -> {log_path.name}")
        summary.append({
            "script": script, "description": desc,
            "status": "ok" if ok else "fail",
            "exit_code": proc.returncode,
            "duration_s": dur,
            "log": str(log_path),
            "missing_inputs": "",
        })
        # Persist summary after each step in case the orchestrator is killed
        try:
            import csv
            with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as cf:
                if summary:
                    w = csv.DictWriter(cf, fieldnames=summary[0].keys())
                    w.writeheader()
                    w.writerows(summary)
        except Exception as e:
            print(f"  WARN: failed to write summary csv: {e}")

    total_dur = time.time() - total_start
    print()
    print(f"=== finished {stamp()}  total {fmt_duration(total_dur)} ===")
    print()
    print(f"{'status':<8}  {'duration':>10}  script")
    print("-" * 60)
    for row in summary:
        st = row["status"]
        dur = fmt_duration(row.get("duration_s", 0))
        print(f"{st:<8}  {dur:>10}  {row['script']}")


if __name__ == "__main__":
    main()
