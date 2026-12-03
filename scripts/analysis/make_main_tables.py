"""Tables and quoted numbers of the article.

Reads, per candidate set and dam setting (through paper_frames.frame), the
budget-respecting pipeline, the pipeline with local search, integer OCS and the
Lagrangian relaxation bound, and writes LaTeX fragments that the article inputs:

    ocs_ma_paper/generated/tab_stated_budget.tex    rows of Table 2 (at most three matings per dam)
    ocs_ma_paper/generated/tab_stated_summary.tex   rows of Table 3 (PIC line; one mating per dam)
    ocs_ma_paper/generated/numbers.tex              macros for the numbers quoted in the text
    ocs_ma_paper/generated/pic_kinship_cells.tex    kinship cells of the PIC row of Table 1

All differences are relative to the budget-respecting plan unless stated:
    ls     gain added by the local search
    found  gain of the best plan found (local search or integer OCS)
    bound  upper bound on the integer optimum (Lagrangian relaxation bound)
    after  bound minus the gain of the best plan found, as a percentage of the latter
A set whose runs are missing is written as "pending". No solver is called.

Usage:
    python scripts/analysis/make_main_tables.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_frames import frame, cells, THETAS, SD

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ocs_ma_paper" / "generated"
WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
         9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
LABEL = {"qtlmas2010": "QTLMAS2010", "mobps_field_500": r"\texttt{field\_500}",
         "mobps_nucleus_500": r"\texttt{nucleus\_500}", "pic_t5": "PIC line"}
NMAT = {"qtlmas2010": 150, "mobps_field_500": 500, "mobps_nucleus_500": 500, "pic_t5": 150}


def load(ds, tag=""):
    f = frame(ds, tag)
    if f is None:
        return None
    sd = SD[ds]
    o = pd.DataFrame(index=f.index)
    o["gain"] = f.gain / sd
    o["cost"] = f.cost / sd
    o["ls"] = (f.ls_gain - f.gain) / sd
    o["found"] = (f.best_gain - f.gain) / sd
    o["bound"] = (f.upper - f.gain) / sd
    for c in ("ls", "found", "bound"):
        o[c + "_pct"] = 100 * o[c] / o.gain
    o["after_pct"] = 100 * (f.upper - f.best_gain) / f.best_gain
    o["cost_pct"] = 100 * o.cost / o.gain
    o["solved"] = f.solved
    return o


def kinship_cells(dataset):
    z = np.load(ROOT / "data" / f"{dataset}.npz", allow_pickle=True)
    G, sex = z["G"], z["sex"]
    off = G[~np.eye(len(G), dtype=bool)]
    cross = G[np.ix_(sex == 1, sex == 0)]
    return off.std(), off.min(), 100 * (cross < -0.05).mean()


def put(macros, key, f):
    macros.update({key + "boundSD": f"{f.bound.max():.4f}", key + "boundPct": f"{f.bound_pct.max():.2f}",
                   key + "foundSD": f"{f.found.max():.4f}", key + "foundPct": f"{f.found_pct.max():.2f}",
                   key + "lsSD": f"{f.ls.max():.4f}", key + "lsPct": f"{f.ls_pct.max():.2f}",
                   key + "afterPct": f"{f.after_pct.max():.2f}",
                   key + "costSD": f"{f.cost.max():.4f}", key + "costPct": f"{f.cost_pct.max():.1f}"})


def floor_share_macros(macros):
    """Numbers quoted with Figure 2: all (set, N, budget) cells of the N sweep and the
    replicates, grouped by the share of the budget taken by the coancestry floor."""
    c = cells()
    if c.empty:
        return
    macros["FScells"] = str(len(c))
    macros["FSnoPlan"] = WORDS[int((~c.has_plan).sum())]
    bands = (("A", 0.0, 0.05, "below 5\\%"), ("B", 0.05, 0.10, "5 to 10\\%"),
             ("C", 0.10, 0.20, "10 to 20\\%"), ("D", 0.20, 9.0, "above 20\\%"))
    rows = []
    for key, lo, hi, label in bands:
        s = c[(c.share >= lo) & (c.share < hi)]
        macros[f"FS{key}n"] = str(len(s))
        macros[f"FS{key}plans"] = str(int(s.has_plan.sum()))
        rows.append(f"    {label} & {len(s)} & {int(s.has_plan.sum())} & {s.pipe_pct.min():.2f} & "
                    f"{s.pipe_pct.median():.2f} & {s.pipe_pct.max():.2f} & {s.best_after_pct.median():.2f} & "
                    f"{s.best_after_pct.max():.2f} \\\\")
        macros[f"FS{key}PipeMax"] = f"{s.pipe_pct.max():.2f}"
        macros[f"FS{key}PipeMin"] = f"{s.pipe_pct.min():.2f}"
        macros[f"FS{key}PipeMed"] = f"{s.pipe_pct.median():.2f}"
        macros[f"FS{key}LsMax"] = f"{s.ls_pct.max():.2f}"
        macros[f"FS{key}AfterMax"] = f"{s.best_after_pct.max():.2f}"
        macros[f"FS{key}AfterMed"] = f"{s.best_after_pct.median():.2f}"
    (OUT / "si_floorbins.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    macros["FSplans"] = str(int(c.has_plan.sum()))
    macros["FSshareMax"] = f"{100 * c.share.max():.0f}"
    big = c[c.N >= 150]
    macros["FSbigSharePct"] = f"{100 * big.share.max():.1f}"
    macros["FSbigPipeMax"] = f"{big.pipe_pct.max():.2f}"
    macros["FSbigAfterMax"] = f"{big.best_after_pct.max():.2f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    macros = {}

    rows = []
    for ds in ("qtlmas2010", "mobps_field_500", "mobps_nucleus_500"):
        f = load(ds)
        rows.append(rf"    \multicolumn{{7}}{{l}}{{\textit{{{LABEL[ds]} ($N = {NMAT[ds]}$)}}}} \\")
        if f is None:
            rows.append(r"    \multicolumn{7}{c}{pending} \\")
        else:
            for t in THETAS:
                r = f.loc[t]
                rows.append(f"    {t:g} & {r.gain:.3f} & {1e3 * r.ls:.1f} & {1e3 * r.found:.1f} & "
                            f"{1e3 * r.bound:.1f} & {r.bound_pct:.2f} & {r.after_pct:.2f} \\\\")
        if ds != "mobps_nucleus_500":
            rows.append(r"    \midrule")
    (OUT / "tab_stated_budget.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    q = load("qtlmas2010")
    mf, mn = load("mobps_field_500"), load("mobps_nucleus_500")
    alls = []
    if q is not None:
        put(macros, "QTL", q)
        alls.append(q)
    if mf is not None and mn is not None:
        m = pd.concat([mf, mn])
        put(macros, "MOB", m)
        alls.append(m)

    rows = []
    for ds, tag, setting, key in (("pic_t5", "", "at most 3", "PIC"),
                                  ("qtlmas2010", "cap1", "at most 1", "QTLone"),
                                  ("mobps_field_500", "cap1", "exactly 1", "FLDone"),
                                  ("mobps_nucleus_500", "cap1", "exactly 1", "NUCone")):
        f = load(ds, tag)
        if f is None:
            rows.append(f"    {LABEL[ds]} & {setting} & \\multicolumn{{6}}{{c}}{{pending}} \\\\")
            continue
        rows.append(f"    {LABEL[ds]} & {setting} & {f.gain.min():.2f}--{f.gain.max():.2f} & {1e3 * f.ls.max():.1f} & "
                    f"{1e3 * f.found.max():.1f} & {1e3 * f.bound.max():.1f} & {f.bound_pct.max():.2f} & "
                    f"{f.after_pct.max():.2f} \\\\")
        put(macros, key, f)
        alls.append(f)
    (OUT / "tab_stated_summary.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    if alls:
        a = pd.concat(alls)
        macros.update({"ALLboundSD": f"{a.bound.max():.4f}", "ALLboundPct": f"{a.bound_pct.max():.2f}",
                       "ALLfoundSD": f"{a.found.max():.4f}", "ALLlsPct": f"{a.ls_pct.max():.2f}",
                       "ALLafterPct": f"{a.after_pct.max():.2f}"})

    floor_share_macros(macros)

    # one-hour integer solve on the case with the largest gap after the local search
    lp = ROOT / "results" / "qtlmas2010_n30" / "f3_marginal_lsstart_long.csv"
    if lp.exists():
        dg = pd.read_csv(lp).iloc[0]
        fq = frame("qtlmas2010", "n30").loc[0.005]
        macros["DiagMinutes"] = f"{dg.solve_time / 60:.0f}"
        macros["DiagFoundPct"] = f"{100 * (dg.f3_gain - fq.ls_gain) / fq.ls_gain:.2f}"
        macros["DiagRelaxPct"] = f"{100 * (fq.relax_gain - fq.ls_gain) / fq.ls_gain:.2f}"
        macros["DiagSolverPct"] = f"{100 * (dg.f3_bound_gain - fq.ls_gain) / fq.ls_gain:.2f}"

    s, mn_, sh = kinship_cells("pic_t5")
    (OUT / "pic_kinship_cells.tex").write_text(f"{s:.3f} & ${mn_:.3f}$ & {sh:.1f}\\%", encoding="utf-8")
    (OUT / "numbers.tex").write_text(
        "% generated by scripts/analysis/make_main_tables.py; do not edit\n"
        + "".join(f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in sorted(macros.items())), encoding="utf-8")
    for k, v in sorted(macros.items()):
        print(f"{k:16s} {v}")


if __name__ == "__main__":
    main()
