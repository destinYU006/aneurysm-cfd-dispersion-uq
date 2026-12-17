"""Stage 1 (Case-only baseline) and Stage 2 (Parsimonious 7-factor mechanistic)
REML/ML linear mixed-effects analysis, GLS scaling exponents, finite-sample F-tests,
LOTO sensitivity, and unified 100% REML Marginal-R2 Shapley budget
for the 2015 International Aneurysm CFD Challenge.
"""

from pathlib import Path
import itertools
import math
import sys
import numpy as np
import pandas as pd
from scipy import linalg as la, optimize, stats

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_aneurysm_2015_lmm import fit_lmm

TIDY_PATH = ROOT / "data" / "aneurysm_cfd_2015" / "aneurysm_2015_tidy.csv"
OUT_DIR = ROOT / "results" / "aneurysm_2015"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_named_design_matrix(
    df_sub: pd.DataFrame, col_specs: list[tuple[str, bool]]
) -> tuple[np.ndarray, list[str], list[str]]:
    """Build full-rank design matrix X with column names and source term names."""
    parts = [np.ones((len(df_sub), 1))]
    names = ["Intercept"]
    terms = ["Intercept"]
    for col, is_cat in col_specs:
        if is_cat:
            dummies = pd.get_dummies(df_sub[col].astype(str), drop_first=True, dtype=float)
            if dummies.shape[1] > 0:
                parts.append(dummies.to_numpy())
                names.extend([f"{col}[{lvl}]" for lvl in dummies.columns])
                terms.extend([col] * dummies.shape[1])
        else:
            parts.append(df_sub[[col]].to_numpy(dtype=float))
            names.append(col)
            terms.append(col)
    X = np.hstack(parts)
    _, r_mat = np.linalg.qr(X)
    keep = np.abs(np.diag(r_mat)) > 1e-10
    X = X[:, keep]
    names = [n for n, k in zip(names, keep) if k]
    terms = [t for t, k in zip(terms, keep) if k]
    return X, names, terms


def fit_reml_detailed(df_sub: pd.DataFrame, target: str, col_specs: list[tuple[str, bool]]) -> dict:
    """Fit REML random-intercept LMM and extract GLS beta, SEs, BLUPs, residuals, and variance components."""
    y = df_sub[target].to_numpy(dtype=float)
    X, col_names, col_terms = build_named_design_matrix(df_sub, col_specs)
    n, p = X.shape

    teams = df_sub["team_id"].astype("category").cat.codes.to_numpy()
    m = int(teams.max() + 1)
    Z = np.zeros((n, m))
    Z[np.arange(n), teams] = 1.0
    ZZt = Z @ Z.T
    I_n = np.eye(n)

    def neg_reml(log_ratio: float) -> float:
        lam = np.exp(log_ratio)
        V = I_n + lam * ZZt
        L = np.linalg.cholesky(V)
        Vinv_X = la.cho_solve((L, True), X)
        Vinv_y = la.cho_solve((L, True), y)
        XtVinvX = X.T @ Vinv_X
        beta = np.linalg.solve(XtVinvX, X.T @ Vinv_y)
        r = y - X @ beta
        Vinv_r = la.cho_solve((L, True), r)
        s2 = float(r.T @ Vinv_r) / (n - p)
        logdet_V = 2.0 * float(np.sum(np.log(np.diag(L))))
        _, logdet_X = np.linalg.slogdet(XtVinvX)
        return 0.5 * (logdet_V + float(logdet_X) + (n - p) * np.log(s2) + (n - p))

    res = optimize.minimize_scalar(neg_reml, bounds=(-14, 10), method="bounded")
    lam = float(np.exp(res.x))
    V = I_n + lam * ZZt
    L = np.linalg.cholesky(V)
    Vinv_X = la.cho_solve((L, True), X)
    Vinv_y = la.cho_solve((L, True), y)
    XtVinvX = X.T @ Vinv_X
    cov_beta_unscaled = np.linalg.inv(XtVinvX)
    beta = cov_beta_unscaled @ (X.T @ Vinv_y)
    marg_resid = y - X @ beta
    Vinv_r = la.cho_solve((L, True), marg_resid)
    var_resid = float(marg_resid.T @ Vinv_r) / (n - p)
    var_team = lam * var_resid
    cov_beta = var_resid * cov_beta_unscaled
    se_beta = np.sqrt(np.diag(cov_beta))

    # BLUP random intercepts u_hat = lam * Z^T V^{-1} (y - X beta)
    u_hat = lam * (Z.T @ Vinv_r)
    cond_resid = marg_resid - Z @ u_hat

    var_fe = float(np.var(X @ beta, ddof=1))
    var_tot = var_fe + var_team + var_resid
    return {
        "n": n,
        "p": p,
        "n_teams": m,
        "converged": bool(res.success),
        "var_fe": var_fe,
        "var_team": var_team,
        "var_resid": var_resid,
        "var_tot": var_tot,
        "r2_marginal_pct": var_fe / var_tot * 100.0,
        "team_icc_pct": var_team / var_tot * 100.0,
        "resid_pct": var_resid / var_tot * 100.0,
        "r2_conditional_pct": (var_fe + var_team) / var_tot * 100.0,
        "col_names": col_names,
        "col_terms": col_terms,
        "beta": beta,
        "se_beta": se_beta,
        "cov_beta": cov_beta,
        "marg_resid": marg_resid,
        "cond_resid": cond_resid,
    }


def compute_dispersion(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "sac_awss_Pa", "sac_awss_norm",
        "sac_mwss_Pa", "sac_mwss_norm",
        "sac_lsa", "sac_lsa_norm",
        "mca_diameter_mm", "mca_flow_rate_mLs", "mca_outflow_division",
    ]
    rows = []
    for m in metrics:
        for case_id, g in df.groupby("case_id"):
            s = g[m].dropna()
            q25, med, q75 = np.percentile(s, [25, 50, 75]) if len(s) else (np.nan, np.nan, np.nan)
            iqr = q75 - q25
            iqr_pct = (iqr / med * 100.0) if med and med != 0 else np.nan
            rows.append({
                "metric": m,
                "case_id": case_id,
                "n": len(s),
                "median": med,
                "iqr": iqr,
                "iqr_pct_of_median": iqr_pct,
                "semi_iqr_pct_of_median": iqr_pct / 2.0 if not np.isnan(iqr_pct) else np.nan,
                "mean": float(s.mean()),
                "sd": float(s.std(ddof=1)),
                "cv_pct": (float(s.std(ddof=1)) / float(s.mean()) * 100.0) if s.mean() and s.mean() != 0 else np.nan,
                "min": float(s.min()),
                "max": float(s.max()),
            })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(TIDY_PATH)
    for c in ["sac_awss_Pa", "sac_awss_norm", "sac_mwss_Pa", "sac_mwss_norm", "mca_diameter_mm", "mca_flow_rate_mLs"]:
        df[f"log_{c}"] = np.log(df[c].where(df[c] > 0))
    df["base_team"] = df["team_id"].astype(str).str.replace(r"[ab]$", "", regex=True)

    # 1. Dispersion table (all available submissions)
    disp = compute_dispersion(df)
    disp.to_csv(OUT_DIR / "dispersion_by_case.csv", index=False)
    print("=== Dispersion Summary (Mean & Range across 5 Cases) ===")
    disp_sum = disp.groupby("metric").agg(
        n_mean=("n", "mean"),
        iqr_pct_mean=("iqr_pct_of_median", "mean"),
        semi_iqr_mean=("semi_iqr_pct_of_median", "mean"),
        semi_iqr_min=("semi_iqr_pct_of_median", "min"),
        semi_iqr_max=("semi_iqr_pct_of_median", "max"),
        cv_mean=("cv_pct", "mean"),
    ).round(2)
    print(disp_sum.to_string())

    # Define parsimonious 7-factor mechanistic model
    # Submission-level terms (only 5 team-level df total across 26 submissions -> 20 residual team df):
    #   temporal_scheme_lbl (1 df), outflow_bc_lbl (2 df), rheology_lbl (1 df), exp_combined (1 df)
    # Within-submission / case-varying terms:
    #   case_id (4 df), log_mca_flow_rate_mLs (1 df), log_mca_diameter_mm (1 df), mca_outflow_division (1 df)
    mech_specs = [
        ("case_id", True),
        ("log_mca_flow_rate_mLs", False),
        ("log_mca_diameter_mm", False),
        ("mca_outflow_division", False),
        ("temporal_scheme_lbl", True),
        ("outflow_bc_lbl", True),
        ("rheology_lbl", True),
        ("exp_combined", False),
    ]
    sub_level_terms = {"temporal_scheme_lbl", "outflow_bc_lbl", "rheology_lbl", "exp_combined"}
    req_cols = ["team_id", "base_team"] + [c for c, _ in mech_specs]
    targets = ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm"]

    cohorts = [
        ("Full_Cohort", df.copy(), "team_id"),
        ("QC_Screened", df[df["team_id"].astype(str) != "34"].copy(), "team_id"),
        ("QC_BaseTeam_24", df[df["team_id"].astype(str) != "34"].copy(), "base_team"),
    ]

    # 2. Stage 1 (Case-only REML) & Stage 2 (Mechanistic REML) Variance Components
    s1_rows, s2_rows = [], []
    for coh_name, d_coh, grp_col in cohorts:
        for tgt in targets:
            sub = d_coh[req_cols + [tgt]].dropna().copy()
            sub_fit = sub.copy()
            sub_fit["team_id"] = sub_fit[grp_col]

            m1 = fit_reml_detailed(sub_fit, tgt, [("case_id", True)])
            s1_rows.append({
                "cohort": coh_name,
                "target": tgt,
                "n_obs": m1["n"],
                "n_clusters": m1["n_teams"],
                "p": m1["p"],
                "var_tot": m1["var_tot"],
                "var_case_fixed": m1["var_fe"],
                "var_team_re": m1["var_team"],
                "var_resid": m1["var_resid"],
                "case_r2_pct": m1["r2_marginal_pct"],
                "team_icc_pct": m1["team_icc_pct"],
                "resid_pct": m1["resid_pct"],
            })

            m2 = fit_reml_detailed(sub_fit, tgt, mech_specs)
            w_cond, p_cond = stats.shapiro(m2["cond_resid"])
            w_marg, p_marg = stats.shapiro(m2["marg_resid"])
            s2_rows.append({
                "cohort": coh_name,
                "target": tgt,
                "n_obs": m2["n"],
                "n_clusters": m2["n_teams"],
                "p": m2["p"],
                "var_tot": m2["var_tot"],
                "var_fixed": m2["var_fe"],
                "var_team_re": m2["var_team"],
                "var_resid": m2["var_resid"],
                "r2_marginal_pct": m2["r2_marginal_pct"],
                "team_icc_pct": m2["team_icc_pct"],
                "resid_pct": m2["resid_pct"],
                "r2_conditional_pct": m2["r2_conditional_pct"],
                "cond_resid_shapiro_W": float(w_cond),
                "cond_resid_shapiro_p": float(p_cond),
                "cond_resid_skew": float(stats.skew(m2["cond_resid"])),
                "marg_resid_shapiro_W": float(w_marg),
                "marg_resid_shapiro_p": float(p_marg),
            })

    s1_df = pd.DataFrame(s1_rows)
    s2_df = pd.DataFrame(s2_rows)
    s1_df.to_csv(OUT_DIR / "stage1_case_only_vc.csv", index=False)
    s2_df.to_csv(OUT_DIR / "stage2_mechanistic_lmm_vc.csv", index=False)

    print("\n=== Stage 1: Zero-Overfitting Case-Only REML Variance Components ===")
    print(s1_df[["cohort", "target", "n_obs", "n_clusters", "var_tot", "case_r2_pct", "team_icc_pct", "resid_pct"]].round(2).to_string(index=False))

    print("\n=== Stage 2: Parsimonious 7-Factor Mechanistic REML Variance Components ===")
    print(s2_df[["cohort", "target", "n_obs", "n_clusters", "p", "var_tot", "r2_marginal_pct", "team_icc_pct", "resid_pct", "cond_resid_shapiro_W", "cond_resid_shapiro_p"]].round(3).to_string(index=False))

    # 3. Stage 2 GLS Coefficients, ML LRTs, and Between-Within Wald F-tests (QC-Screened)
    df_qc = df[df["team_id"].astype(str) != "34"].copy()
    coef_rows, test_rows = [], []
    for tgt in targets:
        sub = df_qc[req_cols + [tgt]].dropna().copy()
        m2 = fit_reml_detailed(sub, tgt, mech_specs)
        m2_ml = fit_lmm(sub, tgt, mech_specs, method="ML")

        # Save GLS coefficients
        for cname, cterm, bval, seval in zip(m2["col_names"], m2["col_terms"], m2["beta"], m2["se_beta"]):
            coef_rows.append({
                "target": tgt,
                "term": cterm,
                "coef_name": cname,
                "beta": float(bval),
                "se": float(seval),
                "ci95_low": float(bval - 1.96 * seval),
                "ci95_high": float(bval + 1.96 * seval),
            })

        # Term-level drop-one ML LRT & Finite-sample Wald F-test
        # Between-within df (Pinheiro & Bates 2000):
        # Total clusters = 26, cluster-level predictors = 5 df (+1 intercept = 6) -> df_den_between = 26 - 6 = 20
        # Within-cluster obs = 125, minus 26 cluster intercepts - 7 within-cluster slopes = 92
        df_den_between = m2["n_teams"] - 6
        df_den_within = m2["n"] - m2["n_teams"] - 7

        for col, _ in mech_specs:
            # ML LRT
            red_ml = fit_lmm(sub, tgt, [s for s in mech_specs if s[0] != col], method="ML")
            df_num = m2_ml["p"] - red_ml["p"]
            lr_chi2 = max(0.0, 2.0 * (m2_ml["loglik"] - red_ml["loglik"]))
            p_lrt = float(stats.chi2.sf(lr_chi2, df_num))

            # Wald F-test from REML GLS covariance matrix
            idx = [i for i, t in enumerate(m2["col_terms"]) if t == col]
            b_sub = m2["beta"][idx]
            cov_sub = m2["cov_beta"][np.ix_(idx, idx)]
            f_stat = float(b_sub.T @ np.linalg.solve(cov_sub, b_sub)) / len(idx)
            df_den = df_den_between if col in sub_level_terms else df_den_within
            p_ftest = float(stats.f.sf(f_stat, len(idx), df_den))

            test_rows.append({
                "target": tgt,
                "term": col,
                "level": "Submission-level" if col in sub_level_terms else "Within-submission",
                "df_num": df_num,
                "df_den_bw": df_den,
                "ml_lr_chi2": lr_chi2,
                "p_ml_lrt": p_lrt,
                "reml_wald_F": f_stat,
                "p_wald_F": p_ftest,
            })

    coef_df = pd.DataFrame(coef_rows)
    test_df = pd.DataFrame(test_rows)
    coef_df.to_csv(OUT_DIR / "stage2_gls_coefficients.csv", index=False)
    test_df.to_csv(OUT_DIR / "stage2_ml_lrt_and_ftests.csv", index=False)

    print("\n=== Key Fluid-Mechanical Scaling Exponents (GLS beta +- SE, QC n=125) ===")
    key_terms = ["log_mca_flow_rate_mLs", "log_mca_diameter_mm", "mca_outflow_division", "exp_combined"]
    print(coef_df[coef_df["term"].isin(key_terms)][["target", "coef_name", "beta", "se", "ci95_low", "ci95_high"]].round(3).to_string(index=False))

    print("\n=== Term-Level ML LRT vs Finite-Sample Between-Within Wald F-Tests (QC n=125) ===")
    print(test_df.round(4).to_string(index=False))

    # 4. LOTO Sensitivity on Stage 1 Case-only and Stage 2 Mechanistic (Full n=130, 27 teams)
    loto_rows = []
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm"]:
        sub = df[req_cols + [tgt]].dropna().copy()
        for tid in sorted(sub["team_id"].astype(str).unique()):
            sub_drop = sub[sub["team_id"].astype(str) != tid]
            r1 = fit_reml_detailed(sub_drop, tgt, [("case_id", True)])
            r2 = fit_reml_detailed(sub_drop, tgt, mech_specs)
            loto_rows.append({
                "target": tgt,
                "dropped_submission": tid,
                "stage1_var_tot": r1["var_tot"],
                "stage1_case_r2_pct": r1["r2_marginal_pct"],
                "stage1_team_icc_pct": r1["team_icc_pct"],
                "stage2_var_tot": r2["var_tot"],
                "stage2_r2_marginal_pct": r2["r2_marginal_pct"],
                "stage2_team_icc_pct": r2["team_icc_pct"],
            })
    loto_df = pd.DataFrame(loto_rows)
    loto_df.to_csv(OUT_DIR / "loto_mechanistic_sensitivity.csv", index=False)
    print("\n=== LOTO Sensitivity (Top 2 lowest var_tot drops per target) ===")
    print(loto_df.sort_values("stage1_var_tot").groupby("target").head(2).round(3).to_string(index=False))

    # 5. Unified 100% REML Marginal-R2 Shapley + Latent ICC + Residual Budget (QC n=125)
    groups = {
        "Case_Anatomy": [("case_id", True)],
        "Inflow_Rate_Q": [("log_mca_flow_rate_mLs", False)],
        "Parent_Diameter_D": [("log_mca_diameter_mm", False)],
        "Bifurcation_Outflow": [("mca_outflow_division", False), ("outflow_bc_lbl", True)],
        "Pulsatility_Rheology": [("temporal_scheme_lbl", True), ("rheology_lbl", True)],
        "Operator_Experience": [("exp_combined", False)],
    }
    gnames = list(groups.keys())
    k = len(gnames)
    shap_rows = []
    for tgt in targets:
        sub = df_qc[req_cols + [tgt]].dropna().copy()
        cache = {}
        for r in range(k + 1):
            for comb in itertools.combinations(gnames, r):
                specs = [sp for g in comb for sp in groups[g]]
                if not specs:
                    cache[comb] = 0.0
                else:
                    res = fit_reml_detailed(sub, tgt, specs)
                    assert res["converged"], f"REML did not converge for {tgt} {comb}"
                    assert res["var_team"] >= 0 and res["var_resid"] > 0
                    cache[comb] = res["r2_marginal_pct"]

        full_res = fit_reml_detailed(sub, tgt, [sp for g in gnames for sp in groups[g]])
        shap = {g: 0.0 for g in gnames}
        for g in gnames:
            others = [x for x in gnames if x != g]
            for r in range(len(others) + 1):
                for comb in itertools.combinations(others, r):
                    ck = tuple(x for x in gnames if x in comb)
                    cwk = tuple(x for x in gnames if x in comb or x == g)
                    w = math.factorial(r) * math.factorial(k - r - 1) / math.factorial(k)
                    shap[g] += w * (cache[cwk] - cache[ck])

        for g in gnames:
            shap_rows.append({"target": tgt, "component": g, "pct_of_total_var": shap[g]})
        shap_rows.append({"target": tgt, "component": "Latent_Submission_ICC", "pct_of_total_var": full_res["team_icc_pct"]})
        shap_rows.append({"target": tgt, "component": "Case_x_Sub_Residual", "pct_of_total_var": full_res["resid_pct"]})

    shap_df = pd.DataFrame(shap_rows)
    shap_df.to_csv(OUT_DIR / "stage2_reml_shapley_budget.csv", index=False)
    piv_shap = shap_df.pivot(index="component", columns="target", values="pct_of_total_var").loc[
        gnames + ["Latent_Submission_ICC", "Case_x_Sub_Residual"]
    ]
    print("\n=== Unified 100% REML Marginal-R2 Shapley + ICC + Residual Budget (QC n=125) ===")
    print(piv_shap.round(2).to_string())
    print("Column sums:", piv_shap.sum().round(4).to_dict())


if __name__ == "__main__":
    main()
