"""Supporting Information table for the rounding with optiSel's noffspring().

Reads results/<set>[_nN]/optisel_rounding.csv (scripts/leakage/optisel_rounding.py)
and the bounded pipeline's f1_capped_sweep.csv, and writes
ocs_ma_paper/generated/si_optisel_rounding.tex: one row per candidate set and
number of matings, ranges over the six budgets (and, for the random rule, over
the 100 draws per budget).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "ocs_ma_paper" / "generated" / "si_optisel_rounding.tex"
SETS = [("qtlmas2010", "QTLMAS2010", 150, [30, 60, 100, 150, 300, 600]),
        ("mobps_field_500", r"\texttt{field\_500}", 500, [50, 100, 150, 250, 500, 1000]),
        ("mobps_nucleus_500", r"\texttt{nucleus\_500}", 500, [50, 100, 150, 250, 500, 1000]),
        ("pic_t5", "PIC line", 150, [30, 60, 100, 150, 300, 600])]


def sgn(x, spec):
    """Format x with spec; a value that rounds to zero is printed as an unsigned zero."""
    s = format(x, spec)
    return s.lstrip("+-") if float(s) == 0 else s


def floorfmt(x):
    """Coancestry floor: 0 at or below zero, '<0.0001' when positive but below the printed precision."""
    if x <= 0:
        return "0"
    return "$<$0.0001" if round(x, 4) == 0 else f"{x:.4f}"


def rng(lo, hi):
    return f"${sgn(lo, '+.1f')}$ to ${sgn(hi, '+.1f')}$"


def summary():
    recs = []
    for ds, label, n_main, ns in SETS:
        for n in ns:
            folder = RES / (ds if n == n_main else f"{ds}_n{n}")
            o = pd.read_csv(folder / "optisel_rounding.csv")
            c = pd.read_csv(folder / "f1_capped_sweep.csv")
            c = c[c.status == "solved"]
            ours = 100 * (c.real_parental - c.theta) / c.theta
            det, rnd = o[o.draw == 0], o[o.draw > 0]
            m = det.merge(c[["theta", "real_parental"]], on="theta")
            recs.append(dict(ds=ds, label=label, N=n, budgets=det.theta.nunique(), draws=len(rnd),
                             det_lo=det.excess_pct.min(), det_hi=det.excess_pct.max(),
                             ours_lo=ours.min(), ours_hi=ours.max(),
                             same=int(((m.coancestry - m.real_parental).abs() <= 1e-9).sum()), cells=len(m),
                             rnd_lo=rnd.excess_pct.min(), rnd_hi=rnd.excess_pct.max(),
                             rnd_over=100 * (rnd.excess_pct > 0).mean(), max_dam=int(o.max_dam_use.max())))
    return pd.DataFrame(recs)


def main():
    s = summary()
    lines = []
    for ds, g in s.groupby("ds", sort=False):
        for k, (_, r) in enumerate(g.iterrows()):
            lines.append(f"    {r.label if k == 0 else ''} & {r.N} & {rng(r.det_lo, r.det_hi)} & {rng(r.ours_lo, r.ours_hi)} & "
                         f"{r.same} of {r.cells} & {rng(r.rnd_lo, r.rnd_hi)} & {r.rnd_over:.0f} \\\\")
        lines.append("    \\addlinespace")
    OUT.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    print(s.drop(columns="label").round(2).to_string(index=False))
    print("identical plans (same coancestry):", s.same.sum(), "of", s.cells.sum())
    big, small = s[s.N >= 150], s[s.N <= 60]
    print("random over budget %: all", round(s.rnd_over.min()), "to", round(s.rnd_over.max()),
          "| N>=150 excess", round(big.rnd_lo.min(), 1), "to", round(big.rnd_hi.max(), 1),
          "| N<=60 excess up to", round(small.rnd_hi.max(), 1), "| max dam use", s.max_dam.max())
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
