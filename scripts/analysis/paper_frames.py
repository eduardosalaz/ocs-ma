"""Per-budget frame of one results folder, shared by the table and figure scripts.

For a folder results/<set>[_<tag>]/ it collects, for each budget theta of the
grid (all gains in trait units, relative to the candidate mean):

    gain, real          budget-respecting plan (f1_thetasafe_sweep.csv); NaN if no plan
    stage1              stage-1 budget accepted by its search
    capped_gain, capped_real   bounded pipeline (f1_capped_sweep.csv)
    cost                capped_gain - gain, clipped at 0
    relax_gain          Lagrangian relaxation bound at theta (relaxation_ceilings.csv, kind nominal)
    matched             relaxation bound for the bounded plan at its realized coancestry, minus its gain
    ls_gain             pipeline with local search (local_search.csv)
    f3_gain, f3_bound_gain, solved   integer OCS (f3_marginal_lsstart.csv if present, else
                        f3_marginal_nominal.csv)
    best_gain           max(ls_gain, f3_gain)
    upper               relax_gain: upper bound on the integer optimum (the solver's bound is
                        recorded but not used; see frame())
    repaired_gain       bounded plan brought within the budget by the repair moves alone
    floor               estimated smallest group coancestry attainable with N matings
    nodes, gap          branch-and-bound nodes explored and final relative gap of the integer
                        solve (from its log), NaN if there is no solve

Only relaxation rows with bound_kind == "lagrangian" are used.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
THETAS = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
SD = {"qtlmas2010": 8.446714, "mobps_field_500": 0.776948, "mobps_nucleus_500": 0.617185, "pic_t5": 1.0}


def base_of(ds):
    return next(b for b in sorted(SD, key=len, reverse=True) if ds.startswith(b))


def sd_of(ds):
    """Genetic SD of a set; replicate populations use the SD of their own breeding values."""
    if ds in SD:
        return SD[ds]
    return float(np.load(ROOT / "data" / f"{ds}.npz", allow_pickle=True)["mu"].std())


def solve_log(folder, theta, stem="f3_marginal_lsstart"):
    """(nodes explored, final relative gap) of an integer solve, read from its Gurobi log."""
    p = RES / "logs" / f"{folder}_{stem}_{str(theta).replace('.', 'p')}.log"
    if not p.exists():
        return np.nan, np.nan
    txt = p.read_text(errors="replace")
    n = re.findall(r"Explored (\d+) nodes", txt)
    g = re.findall(r"best bound [-+0-9.e]+, gap ([0-9.]+)%", txt)
    return (float(n[-1]) if n else np.nan, float(g[-1]) / 100 if g else np.nan)


LONG_LIMITS = (20, 10)  # minutes; trial_long_small.py reruns of small-set solves stopped at 2 min


def long_run(d, theta):
    """(row, stem) of a longer rerun of the integer solve at theta in folder d, or (None, None).
    Written by scripts/leakage/trial_long_small.py as f3_marginal_lsstart_t<min>_<theta>.csv;
    it starts from the same local-search plan as the 2-minute solve it replaces."""
    th = str(theta).replace(".", "p")
    for m in LONG_LIMITS:
        p = d / f"f3_marginal_lsstart_t{m}_{th}.csv"
        if p.exists():
            return pd.read_csv(p).iloc[0], f"f3_marginal_lsstart_t{m}_{th}"
    return None, None


def frame(ds, tag="", partial=False, own_grid=False):
    """partial=True keeps the budgets that have a local-search plan (small sets, where tight
    budgets can be infeasible) and returns None only if there is none."""
    d = RES / (f"{ds}_{tag}" if tag else ds)
    need = ["f1_capped_sweep.csv", "f1_thetasafe_sweep.csv", "relaxation_ceilings.csv", "local_search.csv"]
    if not all((d / f).exists() for f in need):
        return None
    cap = pd.read_csv(d / "f1_capped_sweep.csv")
    cap = cap[cap.status == "solved"].set_index("theta")
    ts = pd.read_csv(d / "f1_thetasafe_sweep.csv")
    ts = ts[ts.status == "solved"].set_index("theta")
    rc = pd.read_csv(d / "relaxation_ceilings.csv")
    if "bound_kind" not in rc:
        return None
    rc = rc[(rc.status == "solved") & (rc.bound_kind == "lagrangian")]
    nom = rc[rc.kind == "nominal"].set_index("theta_grid")
    mat = rc[rc.kind == "matched"].set_index("theta_grid")
    ls = pd.read_csv(d / "local_search.csv")
    ls = ls[ls.status == "ok"].set_index("theta")
    fm, fm_stem = None, None
    for name in ("f3_marginal_lsstart.csv", "f3_marginal_nominal.csv"):
        if (d / name).exists():
            fm = pd.read_csv(d / name).set_index("theta_grid")
            fm_stem = name[:-4]
            break
    grid = sorted(set(nom.index) & set(ls.index)) if own_grid else THETAS  # own_grid: floor-share folders
    thetas = [t for t in grid if t in nom.index and t in ls.index]
    if not thetas or (not partial and len(thetas) < len(grid)):
        return None
    rows = []
    for t in thetas:
        r = {"theta": t,
             "gain": ts.loc[t, "genetic_gain"] if t in ts.index else np.nan,
             "real": ts.loc[t, "real_parental"] if t in ts.index else np.nan,
             "stage1": ts.loc[t, "theta_stage1"] if t in ts.index else np.nan,
             "capped_gain": cap.loc[t, "genetic_gain"] if t in cap.index else np.nan,
             "capped_real": cap.loc[t, "real_parental"] if t in cap.index else np.nan,
             "relax_gain": nom.loc[t, "relaxation_gain"],
             "matched": mat.loc[t, "ceiling"] if t in mat.index else np.nan,
             "ls_gain": ls.loc[t, "ls_gain"], "ls_real": ls.loc[t, "ls_real"],
             "repaired_gain": ls.loc[t, "repaired_gain"] if "repaired_gain" in ls else np.nan,
             "ls_sires": ls.loc[t, "ls_sires"], "ls_dams": ls.loc[t, "ls_dams"],
             "floor": ls.loc[t, "floor_estimate"],
             "f3_gain": np.nan, "f3_bound_gain": np.nan, "solved": False, "has_int": False,
             "ls_started": False, "nodes": np.nan, "gap": np.nan, "long_min": np.nan}
        r["cost"] = max(r["capped_gain"] - r["gain"], 0.0) if np.isfinite(r["gain"]) else np.nan
        if fm is not None and t in fm.index and fm.loc[t, "status"] in ("solved", "limit"):
            r.update(f3_gain=fm.loc[t, "f3_gain"], f3_bound_gain=fm.loc[t, "f3_bound_gain"],
                     solved=fm.loc[t, "status"] == "solved", has_int=True,
                     ls_started=fm_stem == "f3_marginal_lsstart")
            r["nodes"], r["gap"] = solve_log(d.name, t, fm_stem)
            lr, lstem = long_run(d, t)
            if lr is not None and lr.status in ("solved", "limit"):
                # the longer solve replaces the 2-minute one: its status and bound; the better plan
                r.update(f3_gain=max(lr.f3_gain, r["f3_gain"]), f3_bound_gain=lr.f3_bound_gain,
                         solved=lr.status == "solved", long_min=int(lstem.split("_t")[1].split("_")[0]))
                r["nodes"], r["gap"] = solve_log(d.name, t, lstem)
        r["best_gain"] = np.nanmax([r["ls_gain"], r["f3_gain"]])
        # Upper bound = the Lagrangian relaxation bound only. The solver's own bound is not
        # used: on mobps_field_500_cap1, theta = 0.02, Gurobi reported optimality at a value
        # that the local search beats with a strictly feasible plan (by 1.3e-5 trait units).
        r["upper"] = r["relax_gain"]
        r["solver_beaten"] = bool(np.isfinite(r["f3_bound_gain"]) and r["best_gain"] > r["f3_bound_gain"] + 1e-9)
        rows.append(r)
    f = pd.DataFrame(rows).set_index("theta")
    if (f.best_gain > f.upper + 1e-7).any():
        raise ValueError(f"{d.name}: a plan exceeds the upper bound")
    # One floor per folder: the smallest group coancestry reached by any plan (pipelines,
    # local search) or by the floor descent from any start (floor_multistart.py). It is
    # attainable, so the true floor is at most this.
    vals = [f.floor.to_numpy(), f.ls_real.to_numpy(), f.real.to_numpy(), f.capped_real.to_numpy()]
    fp = d / "coancestry_floor.csv"
    f.attrs["multistart"] = fp.exists()
    if fp.exists():
        vals.append(pd.read_csv(fp).floor_multistart.to_numpy())
    # Plans with one mating per dam (with or without a sire limit) and the same N are also
    # feasible with three per dam, so their group coancestry bounds the floor of this folder too.
    for sib in looser_siblings(ds, tag):
        vals.append(np.array([raw_floor(sib)]))
    f["floor_set"] = np.nanmin(np.concatenate(vals))
    return f


def raw_floor(d):
    """Smallest group coancestry of any plan stored in folder d (NaN if none)."""
    vals = []
    if (d / "local_search.csv").exists():
        ls = pd.read_csv(d / "local_search.csv")
        ls = ls[ls.status == "ok"]
        vals += [ls.floor_estimate.to_numpy(), ls.ls_real.to_numpy()]
    for name in ("f1_thetasafe_sweep.csv", "f1_capped_sweep.csv"):
        if (d / name).exists():
            s = pd.read_csv(d / name)
            vals.append(s[s.status == "solved"].real_parental.to_numpy())
    if (d / "coancestry_floor.csv").exists():
        vals.append(pd.read_csv(d / "coancestry_floor.csv").floor_multistart.to_numpy())
    vals = [v for v in vals if len(v)]
    return float(np.nanmin(np.concatenate(vals))) if vals else np.nan


def looser_siblings(ds, tag):
    """Folders with the same set and N whose plans are feasible for this folder: for a folder
    with at most three matings per dam, the one-per-dam folders (k1n<N>, k1s10n<N>; cap1 for the
    article sizes). Folders that are themselves one-per-dam, or with budgets set from the floor,
    have none."""
    if tag == "":
        cands = [f"{ds}_cap1"]
    elif re.fullmatch(r"n\d+", tag):
        cands = [f"{ds}_k1{tag}", f"{ds}_k1s10{tag}"]
    else:
        return []
    return [RES / c for c in cands if (RES / c).is_dir()]


NSWEEP = {"qtlmas2010": (150, [30, 60, 100, 150, 300, 600]),
          "pic_t5": (150, [30, 60, 100, 150, 300, 600]),
          "mobps_field_500": (500, [50, 100, 150, 250, 500, 1000]),
          "mobps_nucleus_500": (500, [50, 100, 150, 250, 500, 1000])}
# one mating per dam: tag of the folder without a sire limit (the Table 1 sizes are <set>_cap1)
# and with at most N/10 matings per sire
K1SWEEP = {"qtlmas2010": [30, 60, 100, 150], "pic_t5": [30, 60, 100, 150],
           "mobps_field_500": [50, 100, 250, 500], "mobps_nucleus_500": [50, 100, 250, 500]}


def k1_tag(ds, n, sire_limit):
    if sire_limit:
        return f"k1s10n{n}"
    return "cap1" if (ds, n) in (("qtlmas2010", 150), ("mobps_field_500", 500), ("mobps_nucleus_500", 500)) else f"k1n{n}"


SMALL_SETS = [f"mobps_smallprog_s{s}" for s in (42, 7, 101, 202, 303)]
SMALL_DESIGN = [(3, 25, "n25"), (3, 50, "n50"), (3, 100, "n100"), (1, 25, "k1n25"), (1, 50, "k1n50"), (1, 75, "k1n75")]


def summary(f):
    """Largest values over the budgets of one frame, as percentages of gain."""
    g = f.gain
    return {"plans": int(g.notna().sum()),
            "pipe": (100 * (f.relax_gain - g) / g).max(),
            "repaired": (100 * (f.relax_gain - f.repaired_gain) / f.repaired_gain).max(),
            "ls": (100 * (f.ls_gain - g) / g).max(),
            "found": (100 * (f.best_gain - g) / g).max(),
            "after_ls": (100 * (f.upper - f.ls_gain) / f.ls_gain).max(),
            "after": (100 * (f.upper - f.best_gain) / f.best_gain).max(),
            "excess_min": (100 * (f.capped_real / f.index.to_numpy() - 1)).min(),
            "excess_max": (100 * (f.capped_real / f.index.to_numpy() - 1)).max(),
            "unused_max": (100 * (1 - f.real / f.index.to_numpy())).max(),
            "matched": (100 * f.matched / f.capped_gain).max(),
            "sires_min": int(f.ls_sires.min()), "sires_max": int(f.ls_sires.max()),
            "dams_min": int(f.ls_dams.min()), "dams_max": int(f.ls_dams.max()),
            "floor": max(float(f.floor_set.iloc[0]), 0.0)}


REPLICATES = [f"mobps_{p}_500_{s}" for p in ("field", "nucleus") for s in ("s7", "s101", "s202")]
REPLICATE_N = {50: "n50", 100: "n100", 500: "n500"}


def cells(replicates=True):
    """Long table, one row per (set, N, theta) with a complete folder: the budget as a
    the share of the budget taken by the coancestry floor (floor / theta), and the bounds and local-search gain as % of gain."""
    out = []
    jobs = [(ds, n, "" if n == nm else f"n{n}", False) for ds, (nm, ns) in NSWEEP.items() for n in ns]
    if replicates:
        jobs += [(ds, n, tag, True) for ds in REPLICATES for n, tag in REPLICATE_N.items()]
    for ds, n, tag, rep in jobs:
        f = frame(ds, tag)
        if f is None:
            continue
        for t, r in f.iterrows():
            out.append({"set": ds, "base": base_of(ds), "replicate": rep, "N": n, "theta": t,
                        "floor": r.floor_set, "share": max(r.floor_set, 0.0) / t,
                        "pipe_pct": 100 * (r.relax_gain - r.gain) / r.gain,
                        "ls_pct": 100 * (r.ls_gain - r.gain) / r.gain,
                        "after_pct": 100 * (r.upper - r.ls_gain) / r.ls_gain,
                        "repaired_pct": 100 * (r.relax_gain - r.repaired_gain) / r.repaired_gain,
                        "best_after_pct": 100 * (r.upper - r.best_gain) / r.best_gain,
                        "has_plan": bool(np.isfinite(r.gain))})
    return pd.DataFrame(out)
