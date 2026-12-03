"""Extract (final gap, termination reason) from Gurobi/HiGHS solver logs.

Every MIQCQP/MIP solve underlying a headline
comparison should have its termination state visible. This helper
scans logs in results/logs/ and emits a CSV summarising:

  log_file, solver, status, final_gap_pct, best_obj, best_bound, runtime_s

`status` is one of: "optimal", "time-limit", "gap-limit", "infeasible",
"unbounded", "interrupted", "unknown". Logs with no recognisable
terminator string are flagged as "unknown" so they stand out.

Usage:
    python scripts/analysis/summarize_solver_logs.py
    python scripts/analysis/summarize_solver_logs.py --glob 'f3_sweep_*.log'
    python scripts/analysis/summarize_solver_logs.py --glob 'f4_sweep_*.log' --csv results/f4_sweep_gaps.csv
"""
from pathlib import Path
import argparse
import re
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "results" / "logs"

# Gurobi end-of-run patterns
GUROBI_BEST = re.compile(
    r"Best objective\s+([0-9eE+\-.]+),\s+best bound\s+([0-9eE+\-.]+),\s+gap\s+([0-9.]+)%"
)
GUROBI_OPTIMAL = re.compile(r"Optimal solution found")
GUROBI_TIMELIMIT = re.compile(r"Time limit reached")
GUROBI_GAPLIMIT = re.compile(r"Optimal solution found.*tolerance|MIP gap|gap reached")
GUROBI_INFEASIBLE = re.compile(r"Model is infeasible")
GUROBI_UNBOUNDED = re.compile(r"Model is unbounded")
GUROBI_INTERRUPTED = re.compile(r"Interrupted|Terminated|terminated by user")
GUROBI_RUNTIME = re.compile(r"Explored\s+\d+\s+nodes.*in\s+([0-9.]+)\s+seconds")

# HiGHS end-of-run patterns (different format)
HIGHS_OPTIMAL = re.compile(r"Status\s+:\s+Optimal", re.IGNORECASE)
HIGHS_TIMELIMIT = re.compile(r"Status\s+:\s+Time limit", re.IGNORECASE)
HIGHS_INFEASIBLE = re.compile(r"Status\s+:\s+Infeasible", re.IGNORECASE)
HIGHS_GAP = re.compile(r"Gap\s+:\s+([0-9.]+)%")
HIGHS_OBJ = re.compile(r"Objective value\s*:\s*([0-9eE+\-.]+)")


def parse_gurobi(text):
    out = {"solver": "gurobi"}
    if GUROBI_INFEASIBLE.search(text):
        out["status"] = "infeasible"
        return out
    if GUROBI_UNBOUNDED.search(text):
        out["status"] = "unbounded"
        return out

    if GUROBI_TIMELIMIT.search(text):
        out["status"] = "time-limit"
    elif GUROBI_INTERRUPTED.search(text):
        out["status"] = "interrupted"
    elif GUROBI_OPTIMAL.search(text):
        out["status"] = "optimal"
    else:
        out["status"] = "unknown"

    m = GUROBI_BEST.search(text)
    if m:
        out["best_obj"] = float(m.group(1))
        out["best_bound"] = float(m.group(2))
        out["final_gap_pct"] = float(m.group(3))

    m = GUROBI_RUNTIME.search(text)
    if m:
        out["runtime_s"] = float(m.group(1))
    return out


def parse_highs(text):
    out = {"solver": "highs"}
    if HIGHS_INFEASIBLE.search(text):
        out["status"] = "infeasible"
        return out
    if HIGHS_TIMELIMIT.search(text):
        out["status"] = "time-limit"
    elif HIGHS_OPTIMAL.search(text):
        out["status"] = "optimal"
    else:
        out["status"] = "unknown"

    m = HIGHS_GAP.search(text)
    if m:
        out["final_gap_pct"] = float(m.group(1))
    m = HIGHS_OBJ.search(text)
    if m:
        out["best_obj"] = float(m.group(1))
    return out


def detect_solver(text):
    """Return 'gurobi' or 'highs' based on log content."""
    if "Gurobi Optimizer" in text or "Gurobi 13" in text or "best bound" in text:
        return "gurobi"
    if "HiGHS" in text:
        return "highs"
    # Fallback: assume gurobi (more verbose, more recognisable patterns)
    return "gurobi"


def summarise_log(path):
    """Parse one log file and return a dict of summary fields."""
    text = path.read_text(errors="replace")
    solver = detect_solver(text)
    if solver == "highs":
        info = parse_highs(text)
    else:
        info = parse_gurobi(text)
    info["log_file"] = path.name
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="*.log",
                    help="glob pattern relative to results/logs/")
    ap.add_argument("--csv", default=None,
                    help="optional output CSV path "
                         "(default: print to stdout only)")
    args = ap.parse_args()

    paths = sorted(LOGS.glob(args.glob))
    if not paths:
        print(f"no logs match {args.glob} under {LOGS}", file=sys.stderr)
        sys.exit(1)

    rows = [summarise_log(p) for p in paths]
    df = pd.DataFrame(rows)
    cols = ["log_file", "solver", "status", "final_gap_pct",
            "best_obj", "best_bound", "runtime_s"]
    cols = [c for c in cols if c in df.columns]
    df = df[cols]

    if args.csv:
        out = Path(args.csv).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"saved -> {out}")

    with pd.option_context("display.max_rows", None, "display.width", 200,
                           "display.float_format", "{:.4f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
