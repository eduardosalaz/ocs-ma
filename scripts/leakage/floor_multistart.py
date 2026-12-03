"""Coancestry floor from several starts.

The floor of a set at N matings is the smallest group coancestry 0.5 w'Gw of
any plan that respects the limits per animal. local_search_counts.py estimates
it by one descent from one plan. This script repeats the descent (one-mating
moves that lower n'Gn, gain ignored) from every stored plan of the folder
(local search, budget-respecting pipeline, integer OCS) and from random plans,
and keeps the smallest value. The result is still an upper estimate of the
true floor: every value is attained by a plan, and no useful lower bound is
available (the continuous relaxation is close to zero on a centred G).

Usage:
    python scripts/leakage/floor_multistart.py                 # every folder with local_search.csv
    python scripts/leakage/floor_multistart.py qtlmas2010_n30  # named folders

Resume-safe: a folder with coancestry_floor.csv is skipped (delete the file to redo).

Saves:
    results/<folder>/coancestry_floor.csv   (folder, N, kappa, sire_cap, floor_single,
                                             floor_multistart, starts, best_start)
"""
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "scripts" / d) for d in ("lib", "crosspop", "leakage")]
from local_search_counts import coancestry_floor
from run_pareto_sweep_dataset import build_data

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
SEED = 20261118


def dataset_of(folder):
    stems = sorted((p.stem for p in (ROOT / "data").glob("*.npz")), key=len, reverse=True)
    return next(s for s in stems if folder == s or folder.startswith(s + "_"))


def sire_cap_of(folder, N):
    """Folders tagged k1s10n<N> were run with at most N/10 matings per sire."""
    return N // 10 if re.search(r"_k1s10n\d+$", folder) else 0


def random_plan(rng, sex, caps, N):
    n = np.zeros(len(sex), int)
    for sv in (1, 0):
        pos = np.where(sex == sv)[0]
        slots = np.repeat(pos, np.minimum(caps[pos], N))
        n_sv = np.bincount(rng.choice(slots, size=N, replace=False), minlength=len(sex))
        n += n_sv
    return n


def stored_plans(d, idx, nvar):
    out = []
    for f in sorted(d.glob("local_search_n_*.npz")) + sorted(d.glob("f3_marginal_lsstart_n_*.npz")) \
            + sorted(d.glob("f3_marginal_nominal_n_*.npz")):
        z = np.load(f, allow_pickle=True)
        n = np.zeros(nvar, int)
        for k, v in zip(z["ids"], z["n"]):
            n[idx[str(k)]] = int(v)
        out.append((f.stem, n))
    for f in sorted(d.glob("f1_thetasafe_plan_*.npz")):
        z = np.load(f, allow_pickle=True)
        n = np.zeros(nvar, int)
        for a, b, c in zip(z["sire"], z["dam"], z["count"]):
            n[idx[str(a)]] += int(c)
            n[idx[str(b)]] += int(c)
        out.append((f.stem, n))
    return out


def main():
    names = sys.argv[1:] or sorted(p.parent.name for p in RES.glob("*/local_search.csv"))
    cache = {}
    for folder in names:
        d = RES / folder
        out = d / "coancestry_floor.csv"
        if out.exists():
            continue
        ls = pd.read_csv(d / "local_search.csv")
        ls = ls[ls.status == "ok"]
        if ls.empty:
            continue
        N, kappa = int(ls.N.iloc[0]), int(ls.kappa.iloc[0])
        scap = sire_cap_of(folder, N)
        ds = dataset_of(folder)
        if ds not in cache:
            cache.clear()
            cache[ds] = build_data(ROOT / "data" / f"{ds}.npz")
        dd = cache[ds]
        G, sex, ids = dd["G"], dd["sex"], dd["str_ids"]
        idx = {k: i for i, k in enumerate(ids)}
        caps = np.where(sex == 0, kappa, scap or N)
        rng = np.random.default_rng(SEED)
        starts = stored_plans(d, idx, len(ids))
        n_random = 20 if N <= 150 else 5
        starts += [(f"random_{k}", random_plan(rng, sex, caps, N)) for k in range(n_random)]
        best, best_name = np.inf, ""
        for name, n0 in starts:
            assert n0[sex == 1].sum() == N and n0[sex == 0].sum() == N and (n0 <= caps).all(), (folder, name)
            f = coancestry_floor(n0, G, sex, kappa, N, scap=scap or None)
            if f < best - 1e-15:
                best, best_name = f, name
        row = {"folder": folder, "N": N, "kappa": kappa, "sire_cap": scap,
               "floor_single": float(ls.floor_estimate.min()), "floor_multistart": best,
               "starts": len(starts), "best_start": best_name}
        pd.DataFrame([row]).to_csv(out, index=False)
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
