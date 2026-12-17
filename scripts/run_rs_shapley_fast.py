"""Fast bounded Random-Slope REML-Shapley for AWSS & AWSS*."""

import itertools
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import linalg as la, optimize

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
sys.path.insert(0, str(ROOT / "scripts"))
from run_checklist_step1 import prepare_qc, MECH_SPECS_C
from run_revised_aneurysm_uq import OUT_DIR, fit_reml_full, build_named_design_matrix


def fit_rs_fast(df_sub: pd.DataFrame, target: str, specs: list, z_slope: np.ndarray) -> dict:
    X, _, _ = build_named_design_matrix(df_sub, specs)
    y = df_sub[target].to_numpy(dtype=float)
    clusters = df_sub["team_id"].astype("category").cat.codes.to_numpy()
    m = int(clusters.max() + 1)
    f_ri = fit_reml_full(df_sub, target, specs, compute_satt=False)

    # Pre-slice groups for speed
    groups = []
    for g in range(m):
        idx = clusters == g
        Zg = np.column_stack([np.ones(idx.sum()), z_slope[idx]])
        groups.append((X[idx], y[idx], Zg))

    def nll(params):
        s2_u = np.exp(params[0])
        s2_b = np.exp(params[1])
        s2_e = np.exp(params[2])
        rho = np.tanh(params[3]) * 0.98
        cov_ub = rho * np.sqrt(s2_u * s2_b)
        G = np.array([[s2_u, cov_ub], [cov_ub, s2_b]])
        XtVinvX = np.zeros((X.shape[1], X.shape[1]))
        XtVinvy = np.zeros(X.shape[1])
        yVinvy = 0.0
        logdet = 0.0
        for Xg, yg, Zg in groups:
            V = s2_e * np.eye(len(yg)) + Zg @ G @ Zg.T
            c_fac, low = la.cho_factor(V)
            logdet += 2.0 * np.sum(np.log(np.diag(c_fac)))
            VinvX = la.cho_solve((c_fac, low), Xg)
            Vinvy = la.cho_solve((c_fac, low), yg)
            XtVinvX += Xg.T @ VinvX
            XtVinvy += Xg.T @ Vinvy
            yVinvy += float(yg @ Vinvy)
        c_x, low_x = la.cho_factor(XtVinvX)
        logdet_x = 2.0 * np.sum(np.log(np.diag(c_x)))
        beta = la.cho_solve((c_x, low_x), XtVinvy)
        quad = yVinvy - float(beta @ XtVinvy)
        return 0.5 * (logdet + logdet_x + quad)

    x0 = [np.log(max(f_ri["var_team"], 1e-4)), np.log(0.05), np.log(max(f_ri["var_resid"], 1e-4)), 0.0]
    res = optimize.minimize(
        nll, x0, method="L-BFGS-B",
        bounds=[(-12.0, 4.0), (-12.0, 4.0), (-12.0, 4.0), (-2.5, 2.5)],
        options={"maxiter": 80, "ftol": 1e-7},
    )
    s2_u, s2_b, s2_e = float(np.exp(res.x[0])), float(np.exp(res.x[1])), float(np.exp(res.x[2]))
    rho = float(np.tanh(res.x[3]) * 0.98)
    cov_ub = rho * np.sqrt(s2_u * s2_b)
    G = np.array([[s2_u, cov_ub], [cov_ub, s2_b]])
    XtVinvX = np.zeros((X.shape[1], X.shape[1]))
    XtVinvy = np.zeros(X.shape[1])
    for Xg, yg, Zg in groups:
        V = s2_e * np.eye(len(yg)) + Zg @ G @ Zg.T
        c_fac, low = la.cho_factor(V)
        XtVinvX += Xg.T @ la.cho_solve((c_fac, low), Xg)
        XtVinvy += Xg.T @ la.cho_solve((c_fac, low), yg)
    beta = la.solve(XtVinvX, XtVinvy, assume_a="pos")
    var_fe = float(np.var(X @ beta, ddof=0))
    var_re = float(s2_u + 2.0 * cov_ub * np.mean(z_slope) + s2_b * np.mean(z_slope ** 2))
    return {"var_fe": var_fe, "var_re_tot": var_re, "var_resid": s2_e, "var_tot": var_fe + var_re + s2_e}


def main():
    _, df_qc = prepare_qc()
    z_slope = df_qc["logQ_dev"].to_numpy(dtype=float)
    factors = [c for c, _ in MECH_SPECS_C]
    n_f = len(factors)
    rows = []
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm"]:
        full_rs = fit_rs_fast(df_qc, tgt, MECH_SPECS_C, z_slope)
        var_tot = full_rs["var_tot"]
        r2_cache = {0: 0.0}
        for mask in range(1, 1 << n_f):
            sub_specs = [MECH_SPECS_C[i] for i in range(n_f) if (mask >> i) & 1]
            fm = fit_rs_fast(df_qc, tgt, sub_specs, z_slope)
            r2_cache[mask] = fm["var_fe"] / var_tot * 100.0
        for i, fac in enumerate(factors):
            contrib = 0.0
            others = [j for j in range(n_f) if j != i]
            for k in range(n_f):
                w = math.factorial(k) * math.factorial(n_f - k - 1) / math.factorial(n_f)
                for comb in itertools.combinations(others, k):
                    m0 = sum(1 << j for j in comb)
                    contrib += w * (r2_cache[m0 | (1 << i)] - r2_cache[m0])
            rows.append({"target": tgt, "component": fac, "pct_rs": contrib, "abs_rs": contrib * var_tot / 100.0, "var_tot_rs": var_tot})
        rows.append({"target": tgt, "component": "Random_Intercept_and_Slope", "pct_rs": full_rs["var_re_tot"] / var_tot * 100.0, "abs_rs": full_rs["var_re_tot"], "var_tot_rs": var_tot})
        rows.append({"target": tgt, "component": "Residual", "pct_rs": full_rs["var_resid"] / var_tot * 100.0, "abs_rs": full_rs["var_resid"], "var_tot_rs": var_tot})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "checklist_rs_shapley_awss.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
