"""Is the QTLMAS2010 VanRaden-1 G matrix numerically positive definite?

The F3-SOCP variant factors G + eps*I with eps = 1e-6 (f3_socp driver).
This check asks whether the ridge is needed at all: it attempts an
unperturbed Cholesky factorization, reports the extreme eigenvalues and
the condition number, and quantifies what the ridge actually does to the
parental constraint at the solved F3 contribution vectors (eps * ||w||^2
relative to theta). Writes results/g_definiteness.csv.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
EPS = 1e-6

rows = []
ridge_rows = []
for name in ["qtlmas2010", "mobps_field_500", "mobps_nucleus_500"]:
    f = ROOT / "data" / f"{name}.npz"
    if not f.exists():
        continue
    d = np.load(f, allow_pickle=True)
    G = np.asarray(d["G"], dtype=np.float64)
    n = G.shape[0]
    sym = float(np.abs(G - G.T).max())
    t0 = time.time()
    try:
        np.linalg.cholesky(G)
        chol_ok = True
    except np.linalg.LinAlgError:
        chol_ok = False
    t_chol = time.time() - t0
    ev = np.linalg.eigvalsh(G)
    lam_min, lam_max = float(ev[0]), float(ev[-1])
    n_nonpos = int((ev <= 0).sum())
    n_snps = int(d["n_snps"]) if "n_snps" in d.files else -1
    rows.append({"dataset": name, "n": n, "n_snps": n_snps, "max_asym": sym,
                 "cholesky_no_ridge": chol_ok, "chol_seconds": round(t_chol, 2),
                 "lambda_min": lam_min, "lambda_max": lam_max,
                 "n_eig_le_0": n_nonpos, "cond": lam_max / lam_min if lam_min > 0 else np.inf,
                 "ridge_over_lambda_min": EPS / lam_min if lam_min > 0 else np.inf})
    print(f"{name}: n={n}, SNPs={n_snps}, Cholesky without ridge: {chol_ok} ({t_chol:.1f}s), "
          f"lambda_min={lam_min:.3e}, lambda_max={lam_max:.3e}, cond={lam_max/lam_min:.3e}, "
          f"eigenvalues <= 0: {n_nonpos}")

# effect of the ridge at the solved contribution vectors (dense F3 and SOCP)
for tag in ["f3_qtlmas2010", "f3_socp_qtlmas2010"]:
    f = R / f"{tag}.npz"
    if not f.exists():
        continue
    s = np.load(f, allow_pickle=True)
    w = None
    for k in ("w", "w_opt", "contrib"):
        if k in s.files:
            w = np.asarray(s[k], dtype=np.float64)
            break
    if w is None:
        print(f"{tag}: no contribution vector stored, keys {s.files}")
        continue
    w = w.ravel()
    theta = float(s["theta"])
    print(f"{tag}: ||w||^2 = {w @ w:.4e}, eps*||w||^2 = {EPS * (w @ w):.3e} "
          f"= {100 * EPS * (w @ w) / theta:.5f}% of theta = {theta}")
    ridge_rows.append({"run": tag, "theta": theta, "w_sq_norm": float(w @ w),
                       "ridge_perturbation": float(EPS * (w @ w)),
                       "perturbation_over_theta": float(EPS * (w @ w) / theta)})

pd.DataFrame(rows).to_csv(R / "g_definiteness.csv", index=False)
pd.DataFrame(ridge_rows).to_csv(R / "g_ridge_effect.csv", index=False)
print("saved ->", R / "g_definiteness.csv")
