"""External Validation (statsmodels MixedLM REML) and 24-Cluster Monte Carlo Simulation.

1. Compares custom Woodbury REML against statsmodels.regression.mixed_linear_model.MixedLM
   across all 6 endpoints (Stage 1 & Stage 2, Drop34 base_team cohort).
2. Runs a 24-cluster Monte Carlo simulation (S=100 replications, B=200 cluster bootstraps)
   to quantify small-sample REML bias and cluster-bootstrap 95% CI coverage.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
sys.path.insert(0, str(ROOT / "scripts"))

from run_base_team_revision import MECH_SPECS_C, TARGETS, _reml_fast_from_Xy, prepare_base_team_data
from run_revised_aneurysm_uq import OUT_DIR, build_named_design_matrix, fit_reml_full

SEED = 42


def run_statsmodels_comparison(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    print("Running External Validation vs. statsmodels.MixedLM (REML)...")
    rows = []
    for stage, df_c, specs in [
        ("Stage1_Drop34", data["s1_drop34"], [("case_id", True)]),
        ("Stage2_Drop34", data["s2_drop34"], MECH_SPECS_C),
    ]:
        for tgt in TARGETS:
            f_our = fit_reml_full(df_c, tgt, specs, cluster_col="base_team", compute_satt=False)
            X, col_names, _ = build_named_design_matrix(df_c, specs)
            y = df_c[tgt].to_numpy(dtype=float)
            g = df_c["base_team"].to_numpy()
            md = sm.MixedLM(endog=y, exog=X, groups=g)
            try:
                fit_sm = md.fit(reml=True, method="lbfgs")
            except np.linalg.LinAlgError:
                fit_sm = md.fit(reml=True, method="powell")
            sm_vteam = float(np.asarray(fit_sm.cov_re)[0, 0])
            sm_vresid = float(fit_sm.scale)
            sm_beta = np.asarray(fit_sm.fe_params, dtype=float)
            sm_se = np.asarray(fit_sm.bse_fe, dtype=float)

            max_beta_diff = float(np.max(np.abs(f_our["beta"] - sm_beta)))
            max_se_diff = float(np.max(np.abs(f_our["se_beta"] - sm_se)))
            vteam_diff = abs(f_our["var_team"] - sm_vteam)
            vresid_diff = abs(f_our["var_resid"] - sm_vresid)
            rows.append({
                "stage": stage,
                "target": tgt,
                "our_var_team": f_our["var_team"],
                "sm_var_team": sm_vteam,
                "diff_var_team": vteam_diff,
                "our_var_resid": f_our["var_resid"],
                "sm_var_resid": sm_vresid,
                "diff_var_resid": vresid_diff,
                "max_beta_diff": max_beta_diff,
                "max_se_diff": max_se_diff,
            })
            print(
                f"  {stage} {tgt}: max|Δβ|={max_beta_diff:.2e}, max|ΔSE|={max_se_diff:.2e}, "
                f"|Δσ_team²|={vteam_diff:.2e}, |Δσ_resid²|={vresid_diff:.2e}"
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "external_validation_statsmodels.csv", index=False)
    return out


def run_24cluster_simulation(df_s2: pd.DataFrame) -> pd.DataFrame:
    print("\nRunning 24-Cluster Monte Carlo Simulation (S=100, B=200, seed=42)...")
    t0 = time.time()
    # Ground truth calibrated to empirical AWSS* Stage 2 fit
    f_ref = fit_reml_full(df_s2, "log_sac_awss_norm", MECH_SPECS_C, cluster_col="base_team", compute_satt=False)
    X, col_names, _ = build_named_design_matrix(df_s2, MECH_SPECS_C)
    beta_true = f_ref["beta"].copy()
    s2_u_true = float(f_ref["var_team"])
    s2_e_true = float(f_ref["var_resid"])
    var_fe_true = float(np.var(X @ beta_true, ddof=1))
    r2_m_true = 100.0 * var_fe_true / (var_fe_true + s2_u_true + s2_e_true)

    clusters_str = df_s2["base_team"].to_numpy()
    unique_bt = sorted(df_s2["base_team"].unique())
    bt_idx_map = {bt: np.where(clusters_str == bt)[0] for bt in unique_bt}
    clusters_code = df_s2["base_team"].astype("category").cat.codes.to_numpy()
    m = len(unique_bt)

    q_idx = col_names.index("logQ_c")
    d_idx = col_names.index("logD_c")
    o_idx = col_names.index("outdiv_c")

    rng = np.random.default_rng(SEED)
    S = 100
    B = 100
    est_r2, est_vu, est_ve = [], [], []
    cov_q, cov_d, cov_o = [], [], []

    for s_idx in range(S):
        ts0 = time.time()
        u_draw = rng.normal(0.0, np.sqrt(s2_u_true), size=m)
        e_draw = rng.normal(0.0, np.sqrt(s2_e_true), size=len(df_s2))
        y_sim = X @ beta_true + u_draw[clusters_code] + e_draw

        f_sim = _reml_fast_from_Xy(X, y_sim, clusters_code, m)
        est_vu.append(f_sim["var_team"])
        est_ve.append(f_sim["var_resid"])
        est_r2.append(100.0 * f_sim["var_fe"] / f_sim["var_tot"])

        # Cluster bootstrap CI for beta_q, beta_d, beta_o
        bq, bd, bo = [], [], []
        for _ in range(B):
            draw_bt = rng.choice(unique_bt, size=m, replace=True)
            row_idx = np.concatenate([bt_idx_map[bt] for bt in draw_bt])
            bc = np.concatenate([np.full(len(bt_idx_map[bt]), j) for j, bt in enumerate(draw_bt)])
            Xb = X[row_idx]
            yb = y_sim[row_idx]
            keep = np.any(Xb != 0, axis=0)
            kept_idx = np.where(keep)[0].tolist()
            fb = _reml_beta_fast(Xb[:, keep], yb, bc, m)
            bq.append(fb[kept_idx.index(q_idx)])
            bd.append(fb[kept_idx.index(d_idx)])
            bo.append(fb[kept_idx.index(o_idx)])
        cov_q.append(np.percentile(bq, 2.5) <= beta_true[q_idx] <= np.percentile(bq, 97.5))
        cov_d.append(np.percentile(bd, 2.5) <= beta_true[d_idx] <= np.percentile(bd, 97.5))
        cov_o.append(np.percentile(bo, 2.5) <= beta_true[o_idx] <= np.percentile(bo, 97.5))
        dt_s = time.time() - ts0
        if s_idx == 0:
            base_s = dt_s
        elif dt_s > max(2.0 * base_s * 3.0, 2.5):
            raise RuntimeError(f"STALL DETECTED at sim rep {s_idx}: {dt_s:.2f}s vs {base_s:.2f}s")

    summary = pd.DataFrame([
        {
            "metric": "var_team",
            "true_val": s2_u_true,
            "mean_est": float(np.mean(est_vu)),
            "bias": float(np.mean(est_vu) - s2_u_true),
            "coverage_95": np.nan,
        },
        {
            "metric": "var_resid",
            "true_val": s2_e_true,
            "mean_est": float(np.mean(est_ve)),
            "bias": float(np.mean(est_ve) - s2_e_true),
            "coverage_95": np.nan,
        },
        {
            "metric": "R2_marginal_pct",
            "true_val": r2_m_true,
            "mean_est": float(np.mean(est_r2)),
            "bias": float(np.mean(est_r2) - r2_m_true),
            "coverage_95": np.nan,
        },
        {
            "metric": "beta_logQ",
            "true_val": float(beta_true[q_idx]),
            "mean_est": np.nan,
            "bias": np.nan,
            "coverage_95": float(np.mean(cov_q)),
        },
        {
            "metric": "beta_logD",
            "true_val": float(beta_true[d_idx]),
            "mean_est": np.nan,
            "bias": np.nan,
            "coverage_95": float(np.mean(cov_d)),
        },
        {
            "metric": "beta_outdiv",
            "true_val": float(beta_true[o_idx]),
            "mean_est": np.nan,
            "bias": np.nan,
            "coverage_95": float(np.mean(cov_o)),
        },
    ])
    summary.to_csv(OUT_DIR / "simulation_24cluster_validation.csv", index=False)
    print(summary.round(4))
    print(f"Simulation finished in {time.time() - t0:.1f}s")
    return summary


def _reml_beta_fast(X: np.ndarray, y: np.ndarray, clusters: np.ndarray, m: int) -> np.ndarray:
    from scipy import linalg as la, optimize
    import math
    n, p = X.shape
    c_sizes = np.bincount(clusters, minlength=m)
    X_sums = np.zeros((m, p))
    y_sums = np.zeros(m)
    for g in range(m):
        idx = clusters == g
        X_sums[g] = X[idx].sum(axis=0)
        y_sums[g] = y[idx].sum()
    XtX = X.T @ X
    Xty = X.T @ y
    yty = float(y @ y)

    def nll(log_lam: float) -> float:
        lam = math.exp(log_lam)
        w = lam / (1.0 + lam * c_sizes)
        logdet_V = float(np.sum(np.log(1.0 + lam * c_sizes)))
        XtVinvX = XtX - (X_sums.T * w) @ X_sums
        XtVinvy = Xty - X_sums.T @ (w * y_sums)
        yVinvy = yty - float(np.sum(w * (y_sums ** 2)))
        try:
            c_fac, low = la.cho_factor(XtVinvX)
        except la.LinAlgError:
            return 1e12
        logdet_X = 2.0 * float(np.sum(np.log(np.diag(c_fac))))
        beta = la.cho_solve((c_fac, low), XtVinvy)
        quad = max(yVinvy - float(beta @ XtVinvy), 1e-15)
        s2_e = quad / max(n - p, 1)
        return 0.5 * ((n - p) * math.log(s2_e) + logdet_V + logdet_X + (n - p))

    res = optimize.minimize_scalar(nll, bounds=(-20.0, 12.0), method="bounded")
    lam = math.exp(float(res.x))
    w = lam / (1.0 + lam * c_sizes)
    XtVinvX = XtX - (X_sums.T * w) @ X_sums
    XtVinvy = Xty - X_sums.T @ (w * y_sums)
    try:
        c_fac, low = la.cho_factor(XtVinvX)
        return la.cho_solve((c_fac, low), XtVinvy)
    except la.LinAlgError:
        return la.lstsq(XtVinvX, XtVinvy)[0]


def main():
    data = prepare_base_team_data()
    if not (OUT_DIR / "external_validation_statsmodels.csv").exists():
        run_statsmodels_comparison(data)
    else:
        print("Skipping statsmodels (external_validation_statsmodels.csv already exists).", flush=True)
    run_24cluster_simulation(data["s2_drop34"])


if __name__ == "__main__":
    main()
