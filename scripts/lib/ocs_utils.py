"""Shared helpers for the OCS + MA study scripts.

Pulled out of run_*.py to eliminate copy-paste drift. Existing scripts
that already inline these helpers continue to work; new scripts should
import from here.
"""
from pathlib import Path
import numpy as np

LOG_DIR = Path(__file__).resolve().parents[2] / "results" / "logs"


def solver_log_path(run_name, *params, base=None):
    """Return a Path for a per-run solver logfile (e.g. Gurobi/HiGHS).

    Creates the parent directory if needed. Encodes parameters into the
    filename so each solve gets its own log file, floats become
    'p' (decimal), negatives become 'n' prefix.

    Example:
        solver_log_path("f3_sweep", 0.01) ->
            results/logs/f3_sweep_0p01.log

        solver_log_path("f4_sweep", 0.0075, -0.12) ->
            results/logs/f4_sweep_0p0075_n0p12.log
    """
    base = Path(base) if base is not None else LOG_DIR
    base.mkdir(parents=True, exist_ok=True)

    def _fmt(p):
        s = str(p)
        if s.startswith("-"):
            s = "n" + s[1:]
        return s.replace(".", "p")

    parts = [run_name] + [_fmt(p) for p in params]
    return base / ("_".join(parts) + ".log")


def load_data(npz_path):
    """Load QTLMAS2010 data dict (ids, sex, mu, G, n_snps, etc.)."""
    data = np.load(npz_path)
    return {k: data[k] for k in data.files}


def split_by_sex(sex):
    """Return (sire_pos, dam_pos) numpy index arrays. sex==1 is sire."""
    return np.where(sex == 1)[0], np.where(sex == 0)[0]


def threshold_and_renormalize(c, sex, rho):
    """Zero contributions <= rho, then renormalize each sex to sum 0.5.

    Standard preprocessing of OCS contributions before MA stage. Mirrors
    GOCSMA's rho=1e-4 thresholding step.
    """
    c2 = c.copy()
    c2[c2 <= rho] = 0.0
    sm = c2[sex == 1].sum()
    dm = c2[sex == 0].sum()
    if sm > 0:
        c2[sex == 1] *= 0.5 / sm
    if dm > 0:
        c2[sex == 0] *= 0.5 / dm
    return c2


def round_to_target(values, total):
    """Largest-residual rounding so sum of integers == total.

    Used by F1's MA stage to convert continuous OCS contributions to
    integer mating counts. Distributes the rounding deficit to entries
    with the largest fractional residuals.
    """
    floored = np.floor(values).astype(int)
    deficit = int(total - floored.sum())
    if deficit > 0:
        residuals = values - floored
        order = np.argsort(-residuals, kind="stable")
        floored[order[:deficit]] += 1
    return floored


def round_to_target_capped(values, total, cap):
    """Largest-residual rounding with a per-entry upper bound.

    Like round_to_target, but no entry exceeds cap. Assumes sum(values)
    == total (up to float noise); values may slightly exceed cap after
    the threshold-and-renormalize step, so targets are clipped first.

    Raises ValueError if len(values) * cap < total (not enough capacity).
    """
    v = np.minimum(values, cap)
    floored = np.floor(v).astype(int)
    deficit = int(total - floored.sum())
    if deficit < 0:
        raise ValueError("capped rounding: floor sum exceeds total")
    residuals = v - floored
    order = np.argsort(-residuals, kind="stable")
    for idx in order:
        if deficit == 0:
            break
        if floored[idx] < cap and residuals[idx] > 0:
            floored[idx] += 1
            deficit -= 1
    while deficit > 0:
        room = np.where(floored < cap)[0]
        if len(room) == 0:
            raise ValueError("capped rounding: not enough capacity for total")
        for idx in room[np.argsort(-values[room], kind="stable")]:
            if deficit == 0:
                break
            floored[idx] += 1
            deficit -= 1
    return floored


def realized_stats(M, G_ds, mu_d_arr, mu_s_arr, pop_mean):
    """Common post-hoc metrics for any mate-allocation matrix M.

    M       : (n_dams_sel, n_sires_sel) int matrix of mating counts.
    G_ds    : same shape, parental relationships G[d, s].
    mu_d_arr: 1D dam TBVs aligned to M's rows.
    mu_s_arr: 1D sire TBVs aligned to M's columns.
    pop_mean: full-population TBV mean (denominator for genetic_gain).
    """
    total = int(M.sum())
    if total == 0:
        return {"total_matings": 0}
    sum_a = float(np.sum(G_ds * M))
    avg_pair_a = sum_a / total
    bv_sum = float(np.sum((mu_d_arr[:, None] + mu_s_arr[None, :]) / 2.0 * M))
    avg_bv = bv_sum / total
    sire_use = M.sum(axis=0)
    dam_use = M.sum(axis=1)
    return {
        "total_matings": total,
        "avg_pair_a": avg_pair_a,
        "avg_offspring_F": avg_pair_a / 2.0,
        "avg_offspring_bv": avg_bv,
        "genetic_gain": avg_bv - pop_mean,
        "sires_used": int((sire_use > 0).sum()),
        "max_sire_use": int(sire_use.max()),
        "dams_used": int((dam_use > 0).sum()),
    }


def per_dam_pareto_mask(mu_s, G_cross):
    """For each dam j, return boolean mask of sires on the Pareto frontier.

    A sire i is on dam j's frontier iff no other sire i' has both
    mu_{i'} >= mu_i AND G[i',j] <= G[i,j], with at least one strict.

    EXACT preprocessing under no per-sire capacity (Cap_s = inf). The proof:
    if (i,j) appears in any optimal solution but is dominated by (i',j),
    swapping a unit of x[i,j] for x[i',j] strictly improves the objective
    while keeping coancestry feasible and using only sire i' (which has
    no capacity bound). Iterate until only frontier sires are used per dam.

    With finite Cap_s, this is an approximation: it might drop pairs that
    a tight sire-cap would force into the optimum.

    Returns: bool (n_s, n_d). Total True entries is the size of the
    preprocessed pair set.
    """
    n_s, n_d = G_cross.shape
    order = np.argsort(-mu_s, kind="stable")
    G_sorted = G_cross[order, :]
    keep_sorted = np.zeros((n_s, n_d), dtype=bool)
    running_min = np.full(n_d, np.inf)
    for k in range(n_s):
        improves = G_sorted[k, :] < running_min
        keep_sorted[k, improves] = True
        running_min[improves] = G_sorted[k, improves]
    keep = np.zeros((n_s, n_d), dtype=bool)
    keep[order, :] = keep_sorted
    return keep
