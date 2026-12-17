"""Step 1 of Final Checklist:
1. Stage 2 conditional Kendall's W & Case-to-Unexplained SNR across all 6 endpoints.
2. 42-test Holm-Bonferroni replacing RI log(Q) p_F with Random-Slope p_RS.
3. Exact 2^8 = 256 Random-Slope (1 + logQ_dev | team_id) Shapley shares for AWSS & AWSS*.
4. Exact reported_sac_awss_Pa / sac_awss_Pa ratios for Submissions 2, 37, and 38.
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
from run_revised_aneurysm_uq import (
    TIDY_PATH,
    OUT_DIR,
    fit_reml_full,
    build_named_design_matrix,
    satterthwaite_wald,
    holm_adjust,
)

MECH_SPECS_C = [
    ("case_id", True),
    ("logQ_c", False),
    ("logD_c", False),
    ("outdiv_c", False),
    ("temporal_scheme_lbl", True),
    ("outflow_bc_lbl", True),
    ("rheology_lbl", True),
    ("exp_combined", False),
]


def sv_logit(y: np.ndarray) -> np.ndarray:
    n = len(y)
    y_adj = (y * (n - 1) + 0.5) / n
    return np.log(y_adj / (1.0 - y_adj))


def kendall_w(mat: np.ndarray) -> float:
    m, k = mat.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, mat)
    R = ranks.sum(axis=0)
    S = np.sum((R - R.mean()) ** 2)
    return float(12.0 * S / (m ** 2 * (k ** 3 - k)))


def prepare_qc() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(TIDY_PATH)
    df["log_sac_awss_Pa"] = np.log(df["sac_awss_Pa"])
    df["log_sac_awss_norm"] = np.log(df["sac_awss_norm"])
    df["log_sac_mwss_Pa"] = np.log(df["sac_mwss_Pa"])
    df["log_sac_mwss_norm"] = np.log(df["sac_mwss_norm"])
    df["log_mca_flow_rate_mLs"] = np.log(df["mca_flow_rate_mLs"])
    df["log_mca_diameter_mm"] = np.log(df["mca_diameter_mm"])

    df_qc = df.dropna(subset=["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]).copy()
    df_qc = df_qc[df_qc["team_id"].astype(str) != "34"].copy()
    df_qc["logit_sac_lsa"] = sv_logit(df_qc["sac_lsa"].to_numpy(dtype=float))
    df_qc["logit_sac_lsa_norm"] = sv_logit(df_qc["sac_lsa_norm"].to_numpy(dtype=float))
    for src, dst in [("log_mca_flow_rate_mLs", "logQ_c"), ("log_mca_diameter_mm", "logD_c"), ("mca_outflow_division", "outdiv_c")]:
        df_qc[dst] = df_qc[src] - df_qc[src].mean()
    df_qc["logQ_dev"] = df_qc["logQ_c"] - df_qc.groupby("team_id")["logQ_c"].transform("mean")
    return df, df_qc


def fit_rs_reml(df_sub: pd.DataFrame, target: str, specs: list, z_slope: np.ndarray) -> dict:
    """Fit Random-Slope REML (1 + logQ_dev | team_id) and return var_fe, var_re, var_resid, var_tot, beta."""
    X, col_names, _ = build_named_design_matrix(df_sub, specs)
    y = df_sub[target].to_numpy(dtype=float)
    clusters = df_sub["team_id"].astype("category").cat.codes.to_numpy()
    m = int(clusters.max() + 1)
    f_ri = fit_reml_full(df_sub, target, specs, compute_satt=False)

    def nll(params):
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
        c_x, low_x = la.cho_factor(XtVinvX)
        logdet_x = 2.0 * np.sum(np.log(np.diag(c_x)))
        beta = la.cho_solve((c_x, low_x), XtVinvy)
        quad = yVinvy - float(beta @ XtVinvy)
        return 0.5 * (logdet + logdet_x + quad)

    res = optimize.minimize(
        nll,
        [np.log(max(f_ri["var_team"], 1e-4)), np.log(0.05), np.log(max(f_ri["var_resid"], 1e-4)), 0.0],
        method="BFGS",
    )
    s2_u = float(np.exp(res.x[0]))
    s2_b = float(np.exp(res.x[1]))
    s2_e = float(np.exp(res.x[2]))
    rho = float(np.tanh(res.x[3]) * 0.99)
    cov_ub = rho * np.sqrt(s2_u * s2_b)
    G = np.array([[s2_u, cov_ub], [cov_ub, s2_b]])
    XtVinvX = np.zeros((X.shape[1], X.shape[1]))
    XtVinvy = np.zeros(X.shape[1])
    for g in range(m):
        idx = clusters == g
        Xg, yg, zg = X[idx], y[idx], z_slope[idx]
        Zg = np.column_stack([np.ones(len(yg)), zg])
        V = s2_e * np.eye(len(yg)) + Zg @ G @ Zg.T
        c_fac, low = la.cho_factor(V)
        XtVinvX += Xg.T @ la.cho_solve((c_fac, low), Xg)
        XtVinvy += Xg.T @ la.cho_solve((c_fac, low), yg)
    beta = la.solve(XtVinvX, XtVinvy, assume_a="pos")
    var_fe = float(np.var(X @ beta, ddof=0))
    # Marginal variance of random effects Z b: mean(diag(Zg G Zg^T))
    var_re = float(s2_u + 2.0 * cov_ub * np.mean(z_slope) + s2_b * np.mean(z_slope ** 2))
    var_tot = var_fe + var_re + s2_e
    return {
        "var_fe": var_fe,
        "var_re_int": s2_u,
        "var_re_slope_contrib": s2_b * float(np.mean(z_slope ** 2)),
        "var_re_tot": var_re,
        "var_resid": s2_e,
        "var_tot": var_tot,
    }


def main():
    df_all, df_qc = prepare_qc()

    # 1. Reported vs Organizer ratios for Sub 2, 37, 38
    print("=== 1. Sub 2, 37, 38 Reported vs Organizer Sac AWSS ===")
    sub_chk = df_all[df_all["team_id"].astype(str).isin(["2", "37", "38"])][
        ["team_id", "case_id", "reported_sac_awss_Pa", "sac_awss_Pa", "sac_awss_norm"]
    ].copy()
    sub_chk["rep_over_org"] = sub_chk["reported_sac_awss_Pa"] / sub_chk["sac_awss_Pa"]
    print(sub_chk.to_string(index=False))

    # 2. Stage 2 Conditional Kendall's W & Case/Unexplained SNR across all 6 endpoints
    targets = ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm", "logit_sac_lsa", "logit_sac_lsa_norm"]
    shap_csv = pd.read_csv(OUT_DIR / "revised_stage2_individual_shapley.csv")
    counts = df_qc.groupby("team_id")["sac_awss_Pa"].count()
    full_teams = sorted(counts[counts == 5].index.tolist())
    cases = [f"Case_{i}" for i in range(1, 6)]

    snr_rows = []
    for tgt in targets:
        f = fit_reml_full(df_qc, tgt, MECH_SPECS_C)
        X, cnames, cterms = build_named_design_matrix(df_qc, MECH_SPECS_C)
        # Residualize non-case covariates: y_cond = y - X_noncase @ beta_noncase
        noncase_idx = [i for i, t in enumerate(cterms) if t not in ("Intercept", "case_id")]
        y_cond = df_qc[tgt].to_numpy() - X[:, noncase_idx] @ f["beta"][noncase_idx]
        df_tmp = df_qc[["team_id", "case_id"]].copy()
        df_tmp["y_cond"] = y_cond
        sub_c = df_tmp[df_tmp["team_id"].isin(full_teams)]
        mat_cond = sub_c.pivot(index="team_id", columns="case_id", values="y_cond")[cases].to_numpy()
        w_cond = kendall_w(mat_cond)

        s_sub = shap_csv[shap_csv["target"] == tgt]
        v_case = float(s_sub[s_sub["component"] == "Case_Anatomy"]["abs_var"].iloc[0])
        v_unexp = float(s_sub[s_sub["component"] == "Between_Submission_Random_Effect"]["abs_var"].iloc[0]) + float(
            s_sub[s_sub["component"] == "Within_Submission_Residual"]["abs_var"].iloc[0]
        )
        snr_rows.append({
            "target": tgt,
            "n_complete_teams": len(full_teams),
            "stage2_cond_kendall_W": w_cond,
            "var_case_shap": v_case,
            "var_unexplained": v_unexp,
            "snr_case_over_unexplained": v_case / v_unexp,
        })
    snr_df = pd.DataFrame(snr_rows)
    snr_df.to_csv(OUT_DIR / "checklist_stage2_snr_condW.csv", index=False)
    print("\n=== 2. Stage 2 Conditional Kendall's W & Case/Unexplained SNR ===")
    print(snr_df.to_string(index=False))

    # 3. 42-test Holm-Bonferroni using Random-Slope p_RS for logQ_c
    rs_csv = pd.read_csv(OUT_DIR / "final_random_slope_q.csv").set_index("target")
    s2_csv = pd.read_csv(OUT_DIR / "final_stage2_centered_b1000.csv")
    non_case_terms = ["logQ_c", "logD_c", "outdiv_c", "temporal_scheme_lbl", "outflow_bc_lbl", "rheology_lbl", "exp_combined"]
    h_rows = []
    for tgt in targets:
        for tm in non_case_terms:
            if tm == "logQ_c":
                p_val = float(rs_csv.loc[tgt, "p_RS_df24"])
                src = "RandomSlope_df24"
            else:
                p_val = float(s2_csv[(s2_csv["target"] == tgt) & (s2_csv["term"] == tm)]["p_F"].iloc[0])
                src = "Satterthwaite_F"
            h_rows.append({"target": tgt, "term": tm, "source": src, "p_raw": p_val})
    h_df = pd.DataFrame(h_rows)
    h_df["p_Holm_42_RS"] = holm_adjust(h_df["p_raw"].to_numpy())
    h_df.to_csv(OUT_DIR / "checklist_holm42_with_rs.csv", index=False)
    print("\n=== 3. 42-Test Holm-Bonferroni with Random-Slope log(Q) (p_raw < 0.05) ===")
    print(h_df[h_df["p_raw"] < 0.05].sort_values("p_raw").to_string(index=False))

    # 4. Random-Slope 2^8 = 256 Shapley for AWSS & AWSS*
    z_slope = df_qc["logQ_dev"].to_numpy(dtype=float)
    factors = [c for c, _ in MECH_SPECS_C]
    n_f = len(factors)
    rs_shap_rows = []
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm"]:
        full_rs = fit_rs_reml(df_qc, tgt, MECH_SPECS_C, z_slope)
        var_tot = full_rs["var_tot"]
        r2_cache = {0: 0.0}
        for mask in range(1, 1 << n_f):
            sub_specs = [MECH_SPECS_C[i] for i in range(n_f) if (mask >> i) & 1]
            fm = fit_rs_reml(df_qc, tgt, sub_specs, z_slope)
            r2_cache[mask] = fm["var_fe"] / var_tot * 100.0
        for i, fac in enumerate(factors):
            contrib = 0.0
            others = [j for j in range(n_f) if j != i]
            for k in range(n_f):
                w = math.factorial(k) * math.factorial(n_f - k - 1) / math.factorial(n_f)
                for comb in itertools.combinations(others, k):
                    m0 = sum(1 << j for j in comb)
                    contrib += w * (r2_cache[m0 | (1 << i)] - r2_cache[m0])
            rs_shap_rows.append({"target": tgt, "component": fac, "pct_rs": contrib, "abs_rs": contrib * var_tot / 100.0, "var_tot_rs": var_tot})
        rs_shap_rows.append({"target": tgt, "component": "Random_Intercept_and_Slope", "pct_rs": full_rs["var_re_tot"] / var_tot * 100.0, "abs_rs": full_rs["var_re_tot"], "var_tot_rs": var_tot})
        rs_shap_rows.append({"target": tgt, "component": "Residual", "pct_rs": full_rs["var_resid"] / var_tot * 100.0, "abs_rs": full_rs["var_resid"], "var_tot_rs": var_tot})
    rs_shap_df = pd.DataFrame(rs_shap_rows)
    rs_shap_df.to_csv(OUT_DIR / "checklist_rs_shapley_awss.csv", index=False)
    print("\n=== 4. Random-Slope REML-Shapley for AWSS & AWSS* ===")
    print(rs_shap_df.to_string(index=False))


if __name__ == "__main__":
    main()
