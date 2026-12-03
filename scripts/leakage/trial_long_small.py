"""Trial: rerun the small-set integer solves with the largest gaps at a longer time limit.

Picks the K cases (status 'limit' in f3_marginal_lsstart.csv of the smallprog, smallrel
and pic_sub folders) with the largest relative gap between solver bound and best plan,
and reruns each with run_f3_marginal.py at --time-limit LIMIT, P solves at a time.
Results go to f3_marginal_lsstart_t<LIMIT/60>.csv in the same folder; the original
files are not touched. Summary: results/trial_long_small.csv.

Usage: .venv/Scripts/python.exe scripts/leakage/trial_long_small.py [K] [LIMIT_S] [P]
"""
import glob
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

K = int(sys.argv[1]) if len(sys.argv) > 1 else 12
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
P = int(sys.argv[3]) if len(sys.argv) > 3 else 4
PY = sys.executable
SUFFIX = f"_t{LIMIT // 60}"
LOG = Path(f"results/logs/trial_long_small{SUFFIX}.log")

rows = []
for f in glob.glob("results/*/f3_marginal_lsstart.csv"):
    folder = Path(f).parent.name
    if not re.search(r"smallprog|smallrel|pic_sub", folder):
        continue
    d = pd.read_csv(f)
    d["folder"] = folder
    rows.append(d)
d = pd.concat(rows)
d = d[d.status == "limit"].copy()
d["gap_pct"] = (d.f3_bound_gain - d.f3_gain) / d.f3_gain.abs() * 100
# skip cases that already have a longer run (any f3_marginal_lsstart_t<min>_<theta>.csv)
def has_long(r):
    th = str(r.theta_grid).replace(".", "p")
    return bool(glob.glob(f"results/{r.folder}/f3_marginal_lsstart_t*_{th}.csv"))
d = d[~d.apply(has_long, axis=1)]
pick = d.sort_values("gap_pct", ascending=False).head(K)


def run(r):
    ds, tag = re.fullmatch(r"(.+?)_((?:k1)?(?:s10)?n\d+)", r.folder).groups()
    m = re.fullmatch(r"(k1)?(?:s10)?n(\d+)", tag)
    kappa = 1 if m.group(1) else 3
    n = int(m.group(2))
    cmd = [PY, "scripts/leakage/run_f3_marginal.py", f"data/{ds}.npz", "--N", str(n),
           "--kappa", str(kappa), "--tag", tag, "--mode", "nominal", "--start", "localsearch",
           "--center-mu", "--miqcp-method", "0", "--time-limit", str(LIMIT), "--threads", "4",
           "--mipgap", "1e-6", "--thetas", str(r.theta_grid), "--stem-suffix",
           f"{SUFFIX}_{str(r.theta_grid).replace('.', 'p')}"]
    if "s10" in tag:
        cmd += ["--sire-cap", str(n // 10)]
    with LOG.open("a") as lg:
        lg.write(" ".join(cmd) + "\n")
        lg.flush()
        subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT)
    out = Path("results") / r.folder / f"f3_marginal_lsstart{SUFFIX}_{str(r.theta_grid).replace('.', 'p')}.csv"
    if not out.exists():
        return dict(folder=r.folder, theta=r.theta_grid, old_gap_pct=r.gap_pct, new_status="missing")
    o = pd.read_csv(out).iloc[0]
    return dict(folder=r.folder, theta=r.theta_grid, old_gap_pct=r.gap_pct, old_gain=r.f3_gain,
                new_status=o.status, new_time=o.solve_time, new_gain=o.f3_gain,
                new_gap_pct=(o.f3_bound_gain - o.f3_gain) / abs(o.f3_gain) * 100,
                gain_change_pct=(o.f3_gain - r.f3_gain) / abs(r.f3_gain) * 100)


print(pick[["folder", "theta_grid", "gap_pct"]].to_string(index=False), flush=True)
with ThreadPoolExecutor(P) as ex:
    res = list(ex.map(run, [r for r in pick.itertuples()]))
out = pd.DataFrame(res)
out.to_csv(f"results/trial_long_small{SUFFIX}.csv", index=False)
print(out.round(4).to_string(index=False))
