"""Targeted statistical checks addressing structural & methodological review critiques:
1. Missingness matrix and exact n / cluster accounting across Stage 1 and Stage 2.
2. Viscosity (log mu) and dimensional Reynolds-number contrast (H0: beta_logQ + beta_logD = 0).
3. Outflow BC -> MCA Outflow Division coupling and GVIFs.
4. Case-ranking concordance (Kendall's W, Spearman rho) + paired bootstrap, and Random-Slope (lab x Q) LMM.
5. Paired B=1000 cluster bootstrap for Stage 1 normalization deltas (Delta Case%, Delta ICC%).
6. Heavy-tailed Student-t LMM (profile df nu) + low-tail residual audit + LSA hurdle check.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import linalg as la, optimize, stats

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
sys.path.insert(0, str(ROOT / "scripts"))
from run_revised_aneurysm_uq import (
    TIDY_PATH,
    OUT_DIR,
    fit_reml_full,
    build_named_design_matrix,
    satterthwaite_wald,
)


def term_p(fit: dict, term_k: str) -> tuple[float, float]:
    idx = [i for i, t in enumerate(fit["col_terms"]) if t == term_k]
    _, df_den, p_val = satterthwaite_wald(fit, idx)
    return float(df_den), float(p_val)

BASE_SPECS = [
    ("case_id", True),
    ("log_mca_flow_rate_mLs", False),
    ("log_mca_diameter_mm", False),
    ("mca_outflow_division", False),
    ("temporal_scheme_lbl", True),
    ("outflow_bc_lbl", True),
    ("rheology_lbl", True),
    ("exp_combined", False),
]


def sv_logit(y: np.ndarray) -> np.ndarray:
    n = len(y)
    y_adj = (y * (n - 1) + 0.5) / n
    return np.log(y_adj / (1.0 - y_adj))


def prepare_df() -> pd.DataFrame:
    df = pd.read_csv(TIDY_PATH)
    df["log_sac_awss_Pa"] = np.log(df["sac_awss_Pa"])
    df["log_sac_awss_norm"] = np.log(df["sac_awss_norm"])
    df["log_sac_mwss_Pa"] = np.log(df["sac_mwss_Pa"])
    df["log_sac_mwss_norm"] = np.log(df["sac_mwss_norm"])
    df["logit_sac_lsa"] = sv_logit(df["sac_lsa"].to_numpy(dtype=float))
    df["logit_sac_lsa_norm"] = sv_logit(df["sac_lsa_norm"].to_numpy(dtype=float))
    df["log_mca_poiseuille_wss_Pa"] = np.log(df["mca_poiseuille_wss_Pa"])
    df["log_mca_calc_wss_Pa"] = np.log(df["mca_calc_wss_Pa"])
    df["log_mca_flow_rate_mLs"] = np.log(df["mca_flow_rate_mLs"])
    df["log_mca_diameter_mm"] = np.log(df["mca_diameter_mm"])
    df["log_viscosity_cP"] = np.log(df["viscosity_cP"])
    df["log_mca_reynolds"] = np.log(df["mca_reynolds"])
    return df


def check_missingness_and_s34(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tid, g in df.groupby("team_id"):
        s1_ok = int(g["sac_awss_Pa"].notna().sum())
        s2_ok = int(
            g[["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]]
            .notna()
            .all(axis=1)
            .sum()
        )
        miss_cases_s1 = sorted(g.loc[g["sac_awss_Pa"].isna(), "case_id"].tolist())
        miss_cases_s2 = sorted(
            g.loc[
                ~g[["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]].notna().all(axis=1),
                "case_id",
            ].tolist()
        )
        if s1_ok < 5 or s2_ok < 5 or str(tid) == "34":
            rows.append(
                {
                    "submission_id": tid,
                    "stage1_n": s1_ok,
                    "stage2_n": s2_ok,
                    "missing_s1_cases": ",".join(miss_cases_s1) if miss_cases_s1 else "None",
                    "missing_s2_cases": ",".join(miss_cases_s2) if miss_cases_s2 else "None",
                    "note": "Excluded in QC (sac discrepancy)" if str(tid) == "34" else "Missing data",
                }
            )
    # Also compute self-reported / organizer ratio for S34 vs others
    sub_ok = df.dropna(subset=["reported_sac_awss_Pa", "sac_awss_Pa"]).copy()
    sub_ok["rep_over_org"] = sub_ok["reported_sac_awss_Pa"] / sub_ok["sac_awss_Pa"]
    s34_r = sub_ok[sub_ok["team_id"].astype(str) == "34"]["rep_over_org"]
    oth_r = sub_ok[sub_ok["team_id"].astype(str) != "34"]["rep_over_org"]
    print(f"S34 rep/org ratio range: {s34_r.min():.1f}x to {s34_r.max():.1f}x ({np.log10(s34_r.min()):.2f} to {np.log10(s34_r.max()):.2f} orders)")
    print(f"Non-S34 rep/org ratio 5th-95th pct: {oth_r.quantile(0.05):.2f}x to {oth_r.quantile(0.95):.2f}x (min={oth_r.min():.2f}x, max={oth_r.max():.2f}x)")
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "revised_missingness_audit.csv", index=False)
    return out


def check_viscosity_and_reynolds(df: pd.DataFrame) -> pd.DataFrame:
    df_s2 = df.dropna(subset=["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]).copy()
    df_qc = df_s2[df_s2["team_id"].astype(str) != "34"].copy()

    specs_mu = BASE_SPECS + [("log_viscosity_cP", False)]
    rows = []

    # 1. Poiseuille & Calc WSS with log(mu)
    for tgt in ["log_mca_poiseuille_wss_Pa", "log_mca_calc_wss_Pa"]:
        fit = fit_reml_full(df_qc, tgt, specs_mu)
        for term_k in ["log_mca_flow_rate_mLs", "log_mca_diameter_mm", "log_viscosity_cP"]:
            _, p_f = term_p(fit, term_k)
            idx = fit["col_names"].index(term_k)
            rows.append(
                {
                    "model": "Stage2_plus_logMu",
                    "target": tgt,
                    "term": term_k,
                    "beta": float(fit["beta"][idx]),
                    "se": float(np.sqrt(np.diag(fit["cov_beta"]))[idx]),
                    "p_F": p_f,
                    "r2_marginal_pct": fit["r2_marginal_pct"],
                    "lab_icc_pct": fit["team_icc_pct"],
                }
            )

    # 2. All 6 Stage 2 endpoints with log(mu)
    targets = [
        "log_sac_awss_Pa",
        "log_sac_awss_norm",
        "log_sac_mwss_Pa",
        "log_sac_mwss_norm",
        "logit_sac_lsa",
        "logit_sac_lsa_norm",
    ]
    for tgt in targets:
        fit = fit_reml_full(df_qc, tgt, specs_mu)
        for term_k in ["log_mca_flow_rate_mLs", "log_mca_diameter_mm", "log_viscosity_cP", "rheology_lbl"]:
            _, p_f = term_p(fit, term_k)
            cname = "rheology_lbl[Non-Newt]" if term_k == "rheology_lbl" else term_k
            idx = fit["col_names"].index(cname)
            rows.append(
                {
                    "model": "Stage2_plus_logMu",
                    "target": tgt,
                    "term": term_k,
                    "beta": float(fit["beta"][idx]),
                    "se": float(np.sqrt(np.diag(fit["cov_beta"]))[idx]),
                    "p_F": p_f,
                    "r2_marginal_pct": fit["r2_marginal_pct"],
                    "lab_icc_pct": fit["team_icc_pct"],
                }
            )

    # 3. Dimensional Re test: H0: beta_logQ + beta_logD = 0 on normalized endpoints (BASE_SPECS)
    for tgt in ["log_sac_awss_norm", "log_sac_mwss_norm", "logit_sac_lsa_norm"]:
        fit = fit_reml_full(df_qc, tgt, BASE_SPECS)
        i_q = fit["col_names"].index("log_mca_flow_rate_mLs")
        i_d = fit["col_names"].index("log_mca_diameter_mm")
        c = np.zeros(len(fit["beta"]))
        c[i_q] = 1.0
        c[i_d] = 1.0
        est = float(c @ fit["beta"])
        var_c = float(c @ fit["cov_beta"] @ c)
        se_c = np.sqrt(var_c)
        t_stat = est / se_c
        # conservative df using min of Q/D Satterthwaite df
        df_q, _ = term_p(fit, "log_mca_flow_rate_mLs")
        df_d, _ = term_p(fit, "log_mca_diameter_mm")
        df_c = min(df_q, df_d)
        p_c = float(2.0 * stats.t.sf(abs(t_stat), df=df_c))
        rows.append(
            {
                "model": "Dimensional_Re_Contrast_bQ_plus_bD",
                "target": tgt,
                "term": "beta_logQ + beta_logD",
                "beta": est,
                "se": se_c,
                "p_F": p_c,
                "r2_marginal_pct": fit["r2_marginal_pct"],
                "lab_icc_pct": fit["team_icc_pct"],
            }
        )

    # 4. Outflow BC -> MCA Outflow Division R2 check
    outdiv_fit = fit_reml_full(
        df_qc,
        "mca_outflow_division",
        [("case_id", True), ("outflow_bc_lbl", True)],
    )
    _, outdiv_p = term_p(outdiv_fit, "outflow_bc_lbl")
    rows.append(
        {
            "model": "OutflowBC_to_OutflowDiv",
            "target": "mca_outflow_division",
            "term": "outflow_bc_lbl",
            "beta": np.nan,
            "se": np.nan,
            "p_F": outdiv_p,
            "r2_marginal_pct": outdiv_fit["r2_marginal_pct"],
            "lab_icc_pct": outdiv_fit["team_icc_pct"],
        }
    )

    # 5. Random-slope LMM (1 + logQ_dev | team_id) vs Random-intercept via ML LRT
    df_qc["logQ_dev"] = df_qc["log_mca_flow_rate_mLs"] - df_qc.groupby("team_id")["log_mca_flow_rate_mLs"].transform("mean")
    X, _, _ = build_named_design_matrix(df_qc, BASE_SPECS)
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm"]:
        y = df_qc[tgt].to_numpy(dtype=float)
        clusters = df_qc["team_id"].astype("category").cat.codes.to_numpy()
        m = int(clusters.max() + 1)
        z_slope = df_qc["logQ_dev"].to_numpy(dtype=float)

        # Fit random intercept ML
        fit_ri = fit_reml_full(df_qc, tgt, BASE_SPECS)
        # Compute exact ML loglik for RI vs RS (diagonal or unstructured 2x2 G)
        def ml_nll_ri(params):
            s2_u = np.exp(params[0])
            s2_e = np.exp(params[1])
            XtVinvX = np.zeros((X.shape[1], X.shape[1]))
            XtVinvy = np.zeros(X.shape[1])
            yVinvy = 0.0
            logdet = 0.0
            for g in range(m):
                idx = clusters == g
                Xg, yg = X[idx], y[idx]
                ng = len(yg)
                V = s2_e * np.eye(ng) + s2_u * np.ones((ng, ng))
                c_fac, low = la.cho_factor(V)
                logdet += 2.0 * np.sum(np.log(np.diag(c_fac)))
                VinvX = la.cho_solve((c_fac, low), Xg)
                Vinvy = la.cho_solve((c_fac, low), yg)
                XtVinvX += Xg.T @ VinvX
                XtVinvy += Xg.T @ Vinvy
                yVinvy += float(yg @ Vinvy)
            beta = la.solve(XtVinvX, XtVinvy, assume_a="pos")
            quad = yVinvy - float(beta @ XtVinvy)
            return 0.5 * (len(y) * np.log(2 * np.pi) + logdet + quad)

        def ml_nll_rs(params):
            s2_u = np.exp(params[0])
            s2_b = np.exp(params[1])
            s2_e = np.exp(params[2])
            rho = np.tanh(params[3]) * 0.99
            cov_ub = rho * np.sqrt(s2_u * s2_b)
            G = np.array([[s2_u, cov_ub], [cov_ub, s2_b]])
            XtVinvX = np.zeros((X.shape[1], X.shape[1]))
            XtVinvy = np.zeros(X.shape[1])
            yVinvy = 0.0
            logdet = 0.0
            for g in range(m):
                idx = clusters == g
                Xg, yg, zg = X[idx], y[idx], z_slope[idx]
                Zg = np.column_stack([np.ones(len(yg)), zg])
                V = s2_e * np.eye(len(yg)) + Zg @ G @ Zg.T
                c_fac, low = la.cho_factor(V)
                logdet += 2.0 * np.sum(np.log(np.diag(c_fac)))
                VinvX = la.cho_solve((c_fac, low), Xg)
                Vinvy = la.cho_solve((c_fac, low), yg)
                XtVinvX += Xg.T @ VinvX
                XtVinvy += Xg.T @ Vinvy
                yVinvy += float(yg @ Vinvy)
            beta = la.solve(XtVinvX, XtVinvy, assume_a="pos")
            quad = yVinvy - float(beta @ XtVinvy)
            return 0.5 * (len(y) * np.log(2 * np.pi) + logdet + quad)

        res_ri = optimize.minimize(ml_nll_ri, [np.log(max(fit_ri["var_team"], 1e-4)), np.log(max(fit_ri["var_resid"], 1e-4))], method="BFGS")
        res_rs = optimize.minimize(ml_nll_rs, [res_ri.x[0], np.log(0.05), res_ri.x[1], 0.0], method="BFGS")
        lrt_2dl = max(0.0, 2.0 * (res_ri.fun - res_rs.fun))
        p_lrt = float(0.5 * stats.chi2.sf(lrt_2dl, df=1) + 0.5 * stats.chi2.sf(lrt_2dl, df=2))
        rows.append(
            {
                "model": "RandomSlope_logQdev_LRT",
                "target": tgt,
                "term": "var_slope_logQdev",
                "beta": float(np.exp(res_rs.x[1])),
                "se": lrt_2dl,
                "p_F": p_lrt,
                "r2_marginal_pct": np.nan,
                "lab_icc_pct": np.nan,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "revised_fluid_and_random_slope.csv", index=False)
    return out


def kendall_w(mat: np.ndarray) -> float:
    """Kendall's W for m raters (rows) ranking k items (cols)."""
    m, k = mat.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, mat)
    R = ranks.sum(axis=0)
    S = np.sum((R - R.mean()) ** 2)
    return float(12.0 * S / (m ** 2 * (k ** 3 - k)))


def check_case_concordance(df: pd.DataFrame) -> pd.DataFrame:
    df_qc = df[df["team_id"].astype(str) != "34"].copy()
    # Complete 5-case teams in QC
    counts = df_qc.groupby("team_id")["sac_awss_Pa"].count()
    full_teams = sorted(counts[counts == 5].index.tolist())
    sub = df_qc[df_qc["team_id"].isin(full_teams)]
    cases = ["Case_1", "Case_2", "Case_3", "Case_4", "Case_5"]
    rng = np.random.default_rng(2026)

    pairs = [
        ("sac_awss_Pa", "sac_awss_norm", "AWSS"),
        ("sac_mwss_Pa", "sac_mwss_norm", "MWSS"),
        ("sac_lsa", "sac_lsa_norm", "LSA"),
    ]
    rows = []
    for abs_col, norm_col, lbl in pairs:
        mat_abs = sub.pivot(index="team_id", columns="case_id", values=abs_col)[cases].to_numpy()
        mat_norm = sub.pivot(index="team_id", columns="case_id", values=norm_col)[cases].to_numpy()
        w_abs = kendall_w(mat_abs)
        w_norm = kendall_w(mat_norm)
        deltas = []
        m = len(full_teams)
        for _ in range(1000):
            idx = rng.integers(0, m, size=m)
            deltas.append(kendall_w(mat_norm[idx]) - kendall_w(mat_abs[idx]))
        deltas = np.array(deltas)
        p_boot = float(2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0)))
        rows.append(
            {
                "metric": lbl,
                "n_complete_teams": m,
                "W_abs": w_abs,
                "W_norm": w_norm,
                "delta_W": w_norm - w_abs,
                "delta_W_ci95_low": float(np.percentile(deltas, 2.5)),
                "delta_W_ci95_high": float(np.percentile(deltas, 97.5)),
                "p_paired_boot": p_boot,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "revised_case_concordance.csv", index=False)
    return out


def paired_stage1_bootstrap(df: pd.DataFrame, B: int = 1000) -> pd.DataFrame:
    df_s1 = df.dropna(subset=["sac_awss_Pa"]).copy()
    df_qc = df_s1[df_s1["team_id"].astype(str) != "34"].copy()
    teams = sorted(df_qc["team_id"].unique())
    groups = {t: df_qc[df_qc["team_id"] == t].copy() for t in teams}
    rng = np.random.default_rng(42)

    pairs = [
        ("log_sac_awss_Pa", "log_sac_awss_norm", "AWSS"),
        ("log_sac_mwss_Pa", "log_sac_mwss_norm", "MWSS"),
        ("logit_sac_lsa", "logit_sac_lsa_norm", "logit_LSA"),
    ]
    specs = [("case_id", True)]

    obs = {}
    for a, nrm, _ in pairs:
        for t in (a, nrm):
            f = fit_reml_full(df_qc, t, specs, compute_satt=False)
            icc_within = 100.0 * f["var_team"] / (f["var_team"] + f["var_resid"])
            obs[t] = (f["r2_marginal_pct"], f["team_icc_pct"], icc_within, f["var_tot"])

    deltas = {lbl: {"case_pct": [], "icc_tot": [], "icc_within": [], "var_tot": []} for _, _, lbl in pairs}
    for _ in range(B):
        draw = rng.choice(teams, size=len(teams), replace=True)
        parts = []
        for idx_b, t in enumerate(draw):
            g = groups[t].copy()
            g["boot_cluster"] = idx_b
            parts.append(g)
        dfb = pd.concat(parts, ignore_index=True)
        for a, nrm, lbl in pairs:
            fa = fit_reml_full(dfb, a, specs, cluster_col="boot_cluster", compute_satt=False)
            fn = fit_reml_full(dfb, nrm, specs, cluster_col="boot_cluster", compute_satt=False)
            iw_a = 100.0 * fa["var_team"] / (fa["var_team"] + fa["var_resid"])
            iw_n = 100.0 * fn["var_team"] / (fn["var_team"] + fn["var_resid"])
            deltas[lbl]["case_pct"].append(fn["r2_marginal_pct"] - fa["r2_marginal_pct"])
            deltas[lbl]["icc_tot"].append(fn["team_icc_pct"] - fa["team_icc_pct"])
            deltas[lbl]["icc_within"].append(iw_n - iw_a)
            deltas[lbl]["var_tot"].append(fn["var_tot"] - fa["var_tot"])

    rows = []
    for a, nrm, lbl in pairs:
        for stat_name, idx_o in [("case_pct", 0), ("icc_tot_pct", 1), ("icc_within_pct", 2), ("var_tot", 3)]:
            key = "icc_tot" if stat_name == "icc_tot_pct" else ("icc_within" if stat_name == "icc_within_pct" else stat_name)
            arr = np.array(deltas[lbl][key])
            p_b = float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
            rows.append(
                {
                    "pair": lbl,
                    "metric": stat_name,
                    "abs_val": obs[a][idx_o],
                    "norm_val": obs[nrm][idx_o],
                    "delta_norm_minus_abs": obs[nrm][idx_o] - obs[a][idx_o],
                    "ci95_low": float(np.percentile(arr, 2.5)),
                    "ci95_high": float(np.percentile(arr, 97.5)),
                    "p_paired_boot": p_b,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "revised_paired_stage1_boot.csv", index=False)
    return out


def fit_student_t_lmm(df_qc: pd.DataFrame, target: str) -> list[dict]:
    """Fit heavy-tailed Student-t residual LMM: y_ij = x_ij^T beta + u_j + e_ij,
    u_j ~ N(0, sigma_u^2), e_ij ~ t_nu(0, scale=sigma_e), using exact 21-point Gauss-Hermite quadrature over u_j.
    """
    X, col_names, _ = build_named_design_matrix(df_qc, BASE_SPECS)
    y = df_qc[target].to_numpy(dtype=float)
    clusters = df_qc["team_id"].astype("category").cat.codes.to_numpy()
    m = int(clusters.max() + 1)
    fit_g = fit_reml_full(df_qc, target, BASE_SPECS)

    gh_x, gh_w = np.polynomial.hermite.hermgauss(25)
    gh_u = np.sqrt(2.0) * gh_x
    gh_logw = np.log(gh_w) - 0.5 * np.log(np.pi)

    def nll(theta):
        beta = theta[: X.shape[1]]
        sig_u = np.exp(theta[X.shape[1]])
        sig_e = np.exp(theta[X.shape[1] + 1])
        nu = 2.0 + np.exp(theta[X.shape[1] + 2])  # > 2
        res = y - X @ beta
        total_ll = 0.0
        for g in range(m):
            rg = res[clusters == g][:, None] - sig_u * gh_u[None, :]  # (ng, Q)
            log_t = stats.t.logpdf(rg / sig_e, df=nu) - np.log(sig_e)
            log_marg = np.logaddexp.reduce(log_t.sum(axis=0) + gh_logw)
            total_ll += log_marg
        return -total_ll

    x0 = np.concatenate([fit_g["beta"], [np.log(max(np.sqrt(fit_g["var_team"]), 0.05)), np.log(max(np.sqrt(fit_g["var_resid"]), 0.05)), np.log(3.0)]])
    res_opt = optimize.minimize(nll, x0, method="BFGS", options={"maxiter": 400})
    hess_inv = res_opt.hess_inv
    se_all = np.sqrt(np.maximum(np.diag(hess_inv), 1e-12))
    nu_hat = float(2.0 + np.exp(res_opt.x[X.shape[1] + 2]))
    sig_u_hat = float(np.exp(res_opt.x[X.shape[1]]))
    sig_e_hat = float(np.exp(res_opt.x[X.shape[1] + 1]))

    rows = []
    for k_name in ["log_mca_flow_rate_mLs", "log_mca_diameter_mm", "mca_outflow_division", "temporal_scheme_lbl[Stdy]", "rheology_lbl[Non-Newt]", "exp_combined"]:
        idx = col_names.index(k_name)
        b_t = float(res_opt.x[idx])
        se_t = float(se_all[idx])
        z_t = b_t / se_t
        p_t = float(2.0 * stats.t.sf(abs(z_t), df=max(m - 5, 10)))
        rows.append(
            {
                "target": target,
                "term": k_name,
                "beta_gauss": float(fit_g["beta"][idx]),
                "se_gauss": float(np.sqrt(np.diag(fit_g["cov_beta"]))[idx]),
                "beta_student_t": b_t,
                "se_student_t": se_t,
                "p_student_t": p_t,
                "nu_hat": nu_hat,
                "sig_u": sig_u_hat,
                "sig_e": sig_e_hat,
            }
        )
    return rows


def check_robust_and_hurdle(df: pd.DataFrame) -> pd.DataFrame:
    df_s2 = df.dropna(subset=["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]).copy()
    df_qc = df_s2[df_s2["team_id"].astype(str) != "34"].copy()

    rows = []
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm"]:
        rows.extend(fit_student_t_lmm(df_qc, tgt))

    # Print top 5 lowest conditional residuals in AWSS*
    fit_aw = fit_reml_full(df_qc, "log_sac_awss_norm", BASE_SPECS)
    X, _, _ = build_named_design_matrix(df_qc, BASE_SPECS)
    resid = df_qc["log_sac_awss_norm"].to_numpy() - X @ fit_aw["beta"]
    df_qc["raw_fe_resid"] = resid
    low_outliers = df_qc.nsmallest(5, "raw_fe_resid")[["team_id", "case_id", "sac_awss_norm", "raw_fe_resid"]]
    print("\nTop 5 low-tail observations in log(Sac AWSS*):")
    print(low_outliers.to_string(index=False))

    # LSA Hurdle check: (sac_lsa > 0) binary LPM + conditional logit on (sac_lsa > 0)
    df_qc["lsa_pos"] = (df_qc["sac_lsa"] > 0).astype(float)
    f_hurdle1 = fit_reml_full(df_qc, "lsa_pos", BASE_SPECS)
    df_pos = df_qc[df_qc["sac_lsa"] > 0].copy()
    f_hurdle2 = fit_reml_full(df_pos, "logit_sac_lsa", BASE_SPECS)
    for cname in ["log_mca_flow_rate_mLs", "log_mca_diameter_mm", "mca_outflow_division"]:
        i1 = f_hurdle1["col_names"].index(cname)
        i2 = f_hurdle2["col_names"].index(cname)
        _, p1 = term_p(f_hurdle1, cname)
        _, p2 = term_p(f_hurdle2, cname)
        rows.append(
            {
                "target": "LSA_Hurdle_Part1_pos",
                "term": cname,
                "beta_gauss": float(f_hurdle1["beta"][i1]),
                "se_gauss": float(np.sqrt(np.diag(f_hurdle1["cov_beta"]))[i1]),
                "beta_student_t": p1,
                "se_student_t": np.nan,
                "p_student_t": np.nan,
                "nu_hat": len(df_qc),
                "sig_u": np.nan,
                "sig_e": np.nan,
            }
        )
        rows.append(
            {
                "target": "LSA_Hurdle_Part2_logit_pos",
                "term": cname,
                "beta_gauss": float(f_hurdle2["beta"][i2]),
                "se_gauss": float(np.sqrt(np.diag(f_hurdle2["cov_beta"]))[i2]),
                "beta_student_t": p2,
                "se_student_t": np.nan,
                "p_student_t": np.nan,
                "nu_hat": len(df_pos),
                "sig_u": np.nan,
                "sig_e": np.nan,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "revised_robust_and_hurdle.csv", index=False)
    return out


def main():
    df = prepare_df()
    print("=== 1. Missingness & S34 Audit ===")
    m_df = check_missingness_and_s34(df)
    print(m_df.to_string(index=False))

    print("\n=== 2. Viscosity, Re Contrast, OutflowBC->Outdiv, Random Slope ===")
    f_df = check_viscosity_and_reynolds(df)
    print(f_df.to_string(index=False))

    print("\n=== 3. Case-Ranking Concordance (Kendall's W) ===")
    c_df = check_case_concordance(df)
    print(c_df.to_string(index=False))

    print("\n=== 4. Paired Stage 1 Bootstrap (B=1000) ===")
    p_df = paired_stage1_bootstrap(df, B=1000)
    print(p_df.to_string(index=False))

    print("\n=== 5. Student-t LMM & LSA Hurdle ===")
    r_df = check_robust_and_hurdle(df)
    print(r_df.to_string(index=False))


if __name__ == "__main__":
    main()
