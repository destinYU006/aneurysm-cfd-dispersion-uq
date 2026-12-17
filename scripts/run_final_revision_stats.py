"""Final revision statistical pipeline addressing all remaining reviewer items:
1. Unified sv_logit(QC n=134) + B=1000 Stage 1 & Paired Stage 1 Bootstrap + LSA LOTO ratios.
2. Centered Stage 2 covariates (QC mean) + B=1000 cluster bootstrap for all 6 endpoints.
3. Random-slope LMM (1 + logQ_dev | team_id) primary inference for log(Q) in AWSS & AWSS*.
4. Leave-One-Observation-Out (LOOO) & Cook's distance audit + sensitivity excluding Sub. 2 Case 4 (Shapley + LOSO-CV).
5. Case-Only LOSO-CV baseline vs 8-factor LOSO-CV.
6. Same-model Mundlak contextual effect test (beta_between - beta_within) via Satterthwaite F.
7. Total-effect Outflow BC model (omitting mediator mca_outflow_division).
8. Finite-variance Student-t LMM (nu = 4.0) for AWSS, AWSS*, MWSS, MWSS*.
9. Exact viscosity counts for Full (m=28) vs QC (m=26).
"""

from pathlib import Path
import itertools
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

MECH_SPECS = [
    ("case_id", True),
    ("log_mca_flow_rate_mLs", False),
    ("log_mca_diameter_mm", False),
    ("mca_outflow_division", False),
    ("temporal_scheme_lbl", True),
    ("outflow_bc_lbl", True),
    ("rheology_lbl", True),
    ("exp_combined", False),
]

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


def prepare_data():
    df = pd.read_csv(TIDY_PATH)
    df["log_sac_awss_Pa"] = np.log(df["sac_awss_Pa"])
    df["log_sac_awss_norm"] = np.log(df["sac_awss_norm"])
    df["log_sac_mwss_Pa"] = np.log(df["sac_mwss_Pa"])
    df["log_sac_mwss_norm"] = np.log(df["sac_mwss_norm"])
    df["log_mca_flow_rate_mLs"] = np.log(df["mca_flow_rate_mLs"])
    df["log_mca_diameter_mm"] = np.log(df["mca_diameter_mm"])

    # Viscosity counts: Full (28) vs QC (26)
    print("=== Viscosity Counts ===")
    print("Full (m=28):", df.groupby("team_id")["viscosity_cP"].first().value_counts().to_dict())
    df_s2_qc = df.dropna(subset=["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"])
    df_s2_qc = df_s2_qc[df_s2_qc["team_id"].astype(str) != "34"].copy()
    print("Stage 2 QC (m=26):", df_s2_qc.groupby("team_id")["viscosity_cP"].first().value_counts().to_dict())

    # Standardize sv_logit on QC Stage 1 (n=134) for Stage 1 & Paired Boot consistency
    df_s1_full = df.dropna(subset=["sac_awss_Pa"]).copy()
    df_s1_full["logit_sac_lsa"] = sv_logit(df_s1_full["sac_lsa"].to_numpy(dtype=float))
    df_s1_full["logit_sac_lsa_norm"] = sv_logit(df_s1_full["sac_lsa_norm"].to_numpy(dtype=float))

    df_s1_qc = df_s1_full[df_s1_full["team_id"].astype(str) != "34"].copy()
    df_s1_qc["logit_sac_lsa"] = sv_logit(df_s1_qc["sac_lsa"].to_numpy(dtype=float))
    df_s1_qc["logit_sac_lsa_norm"] = sv_logit(df_s1_qc["sac_lsa_norm"].to_numpy(dtype=float))

    # Stage 2 QC (n=125) with centered covariates
    df_s2_qc["logit_sac_lsa"] = sv_logit(df_s2_qc["sac_lsa"].to_numpy(dtype=float))
    df_s2_qc["logit_sac_lsa_norm"] = sv_logit(df_s2_qc["sac_lsa_norm"].to_numpy(dtype=float))
    for src, dst in [("log_mca_flow_rate_mLs", "logQ_c"), ("log_mca_diameter_mm", "logD_c"), ("mca_outflow_division", "outdiv_c")]:
        df_s2_qc[dst] = df_s2_qc[src] - df_s2_qc[src].mean()

    return df_s1_full, df_s1_qc, df_s2_qc


def stage1_paired_boot_1000(df_s1_full: pd.DataFrame, df_s1_qc: pd.DataFrame) -> pd.DataFrame:
    """Unified Stage 1 VC + Paired B=1000 cluster bootstrap with identical sv_logit(n=134)."""
    teams = sorted(df_s1_qc["team_id"].unique())
    groups = {t: df_s1_qc[df_s1_qc["team_id"] == t].copy() for t in teams}
    rng = np.random.default_rng(42)
    B = 1000

    pairs = [
        ("log_sac_awss_Pa", "log_sac_awss_norm", "AWSS"),
        ("log_sac_mwss_Pa", "log_sac_mwss_norm", "MWSS"),
        ("logit_sac_lsa", "logit_sac_lsa_norm", "logit_LSA"),
    ]
    specs = [("case_id", True)]

    obs = {}
    for a, nrm, _ in pairs:
        for t in (a, nrm):
            f = fit_reml_full(df_s1_qc, t, specs, compute_satt=False)
            iw = 100.0 * f["var_team"] / (f["var_team"] + f["var_resid"])
            obs[t] = (f["var_tot"], f["r2_marginal_pct"], f["team_icc_pct"], iw, f["resid_pct"] * 1.0)

    store = {t: {"var_tot": [], "case_pct": [], "icc_tot": [], "icc_within": []} for a, nrm, _ in pairs for t in (a, nrm)}
    deltas = {lbl: {"var_tot": [], "case_pct": [], "icc_tot": [], "icc_within": []} for _, _, lbl in pairs}

    for _ in range(B):
        draw = rng.choice(teams, size=len(teams), replace=True)
        parts = []
        for idx_b, t in enumerate(draw):
            g = groups[t].copy()
            g["_bc"] = idx_b
            parts.append(g)
        dfb = pd.concat(parts, ignore_index=True)
        for a, nrm, lbl in pairs:
            fa = fit_reml_full(dfb, a, specs, cluster_col="_bc", compute_satt=False)
            fn = fit_reml_full(dfb, nrm, specs, cluster_col="_bc", compute_satt=False)
            iwa = 100.0 * fa["var_team"] / (fa["var_team"] + fa["var_resid"])
            iwn = 100.0 * fn["var_team"] / (fn["var_team"] + fn["var_resid"])
            for k, fk, iwk in [(a, fa, iwa), (nrm, fn, iwn)]:
                store[k]["var_tot"].append(fk["var_tot"])
                store[k]["case_pct"].append(fk["r2_marginal_pct"])
                store[k]["icc_tot"].append(fk["team_icc_pct"])
                store[k]["icc_within"].append(iwk)
            deltas[lbl]["var_tot"].append(fn["var_tot"] - fa["var_tot"])
            deltas[lbl]["case_pct"].append(fn["r2_marginal_pct"] - fa["r2_marginal_pct"])
            deltas[lbl]["icc_tot"].append(fn["team_icc_pct"] - fa["team_icc_pct"])
            deltas[lbl]["icc_within"].append(iwn - iwa)

    rows = []
    for a, nrm, lbl in pairs:
        for t in (a, nrm):
            rows.append({
                "row_type": "QC_Single",
                "target": t,
                "var_tot": obs[t][0],
                "var_tot_lo": float(np.percentile(store[t]["var_tot"], 2.5)),
                "var_tot_hi": float(np.percentile(store[t]["var_tot"], 97.5)),
                "case_pct": obs[t][1],
                "case_lo": float(np.percentile(store[t]["case_pct"], 2.5)),
                "case_hi": float(np.percentile(store[t]["case_pct"], 97.5)),
                "icc_tot": obs[t][2],
                "icc_tot_lo": float(np.percentile(store[t]["icc_tot"], 2.5)),
                "icc_tot_hi": float(np.percentile(store[t]["icc_tot"], 97.5)),
                "icc_within": obs[t][3],
                "icc_within_lo": float(np.percentile(store[t]["icc_within"], 2.5)),
                "icc_within_hi": float(np.percentile(store[t]["icc_within"], 97.5)),
                "p_paired_case": np.nan,
                "p_paired_icc_tot": np.nan,
                "p_paired_icc_within": np.nan,
            })
        p_case = float(2.0 * min(np.mean(np.array(deltas[lbl]["case_pct"]) <= 0), np.mean(np.array(deltas[lbl]["case_pct"]) >= 0)))
        p_itot = float(2.0 * min(np.mean(np.array(deltas[lbl]["icc_tot"]) <= 0), np.mean(np.array(deltas[lbl]["icc_tot"]) >= 0)))
        p_iwin = float(2.0 * min(np.mean(np.array(deltas[lbl]["icc_within"]) <= 0), np.mean(np.array(deltas[lbl]["icc_within"]) >= 0)))
        rows.append({
            "row_type": "Paired_Delta",
            "target": f"Delta_{lbl}",
            "var_tot": obs[nrm][0] - obs[a][0],
            "var_tot_lo": float(np.percentile(deltas[lbl]["var_tot"], 2.5)),
            "var_tot_hi": float(np.percentile(deltas[lbl]["var_tot"], 97.5)),
            "case_pct": obs[nrm][1] - obs[a][1],
            "case_lo": float(np.percentile(deltas[lbl]["case_pct"], 2.5)),
            "case_hi": float(np.percentile(deltas[lbl]["case_pct"], 97.5)),
            "icc_tot": obs[nrm][2] - obs[a][2],
            "icc_tot_lo": float(np.percentile(deltas[lbl]["icc_tot"], 2.5)),
            "icc_tot_hi": float(np.percentile(deltas[lbl]["icc_tot"], 97.5)),
            "icc_within": obs[nrm][3] - obs[a][3],
            "icc_within_lo": float(np.percentile(deltas[lbl]["icc_within"], 2.5)),
            "icc_within_hi": float(np.percentile(deltas[lbl]["icc_within"], 97.5)),
            "p_paired_case": p_case,
            "p_paired_icc_tot": p_itot,
            "p_paired_icc_within": p_iwin,
        })

    # LSA LOTO ratios
    df_s2_full = df_s1_full.dropna(subset=["mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]).copy()
    for tgt in ["logit_sac_lsa", "logit_sac_lsa_norm"]:
        v1_f = fit_reml_full(df_s1_full, tgt, specs, compute_satt=False)["var_tot"]
        v2_f = fit_reml_full(df_s2_full, tgt, MECH_SPECS, compute_satt=False)["var_tot"]
        r1s = []
        r2s = []
        s34_1 = s34_2 = np.nan
        for tid in sorted(df_s1_full["team_id"].astype(str).unique()):
            r1 = fit_reml_full(df_s1_full[df_s1_full["team_id"].astype(str) != tid], tgt, specs, compute_satt=False)["var_tot"] / v1_f
            sub2 = df_s2_full[df_s2_full["team_id"].astype(str) != tid]
            r2 = (fit_reml_full(sub2, tgt, MECH_SPECS, compute_satt=False)["var_tot"] / v2_f) if tid in df_s2_full["team_id"].astype(str).values else 1.0
            if tid == "34":
                s34_1, s34_2 = r1, r2
            else:
                r1s.append(r1)
                r2s.append(r2)
        print(f"LOTO {tgt}: S1 S34={s34_1:.3f}, others=[{min(r1s):.3f}, {max(r1s):.3f}] | S2 S34={s34_2:.3f}, others=[{min(r2s):.3f}, {max(r2s):.3f}]")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "final_stage1_paired_b1000.csv", index=False)
    return out


def centered_stage2_b1000(df_s2_qc: pd.DataFrame) -> pd.DataFrame:
    """Fit centered Stage 2 model with B=1000 cluster bootstrap across all 6 endpoints."""
    targets = ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm", "logit_sac_lsa", "logit_sac_lsa_norm"]
    teams = sorted(df_s2_qc["team_id"].unique())
    groups = {t: df_s2_qc[df_s2_qc["team_id"] == t].copy() for t in teams}
    rng = np.random.default_rng(42)
    B = 1000

    # Pre-generate bootstrap draws so all 6 targets share identical draws
    boot_dfs = []
    for _ in range(B):
        draw = rng.choice(teams, size=len(teams), replace=True)
        parts = []
        for idx_b, t in enumerate(draw):
            g = groups[t].copy()
            g["_bc"] = idx_b
            parts.append(g)
        boot_dfs.append(pd.concat(parts, ignore_index=True))

    rows = []
    for tgt in targets:
        f = fit_reml_full(df_s2_qc, tgt, MECH_SPECS_C)
        se = np.sqrt(np.diag(f["cov_beta"]))
        boot_coefs = {cn: [] for cn in f["col_names"]}
        for dfb in boot_dfs:
            fb = fit_reml_full(dfb, tgt, MECH_SPECS_C, cluster_col="_bc", compute_satt=False)
            for idx_c, cn in enumerate(fb["col_names"]):
                if cn in boot_coefs:
                    boot_coefs[cn].append(float(fb["beta"][idx_c]))

        for idx_c, cn in enumerate(f["col_names"]):
            term = f["col_terms"][idx_c]
            arr = np.array(boot_coefs[cn])
            p_f = np.nan
            if term != "Intercept":
                t_idx = [i for i, t in enumerate(f["col_terms"]) if t == term]
                _, _, p_f = satterthwaite_wald(f, t_idx)
            rows.append({
                "target": tgt,
                "term": term,
                "coef_name": cn,
                "beta": float(f["beta"][idx_c]),
                "se": float(se[idx_c]),
                "p_F": float(p_f) if not np.isnan(p_f) else np.nan,
                "B_valid": len(arr),
                "boot_ci95_lo": float(np.percentile(arr, 2.5)),
                "boot_ci95_hi": float(np.percentile(arr, 97.5)),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "final_stage2_centered_b1000.csv", index=False)
    return out


def random_slope_q_inference(df_s2_qc: pd.DataFrame) -> pd.DataFrame:
    """Fit Random-Slope REML/ML LMM (1 + logQ_dev | team_id) for primary log(Q) inference."""
    df_s2_qc = df_s2_qc.copy()
    df_s2_qc["logQ_dev"] = df_s2_qc["logQ_c"] - df_s2_qc.groupby("team_id")["logQ_c"].transform("mean")
    X, col_names, _ = build_named_design_matrix(df_s2_qc, MECH_SPECS_C)
    clusters = df_s2_qc["team_id"].astype("category").cat.codes.to_numpy()
    m = int(clusters.max() + 1)
    z_slope = df_s2_qc["logQ_dev"].to_numpy(dtype=float)
    q_idx = col_names.index("logQ_c")

    rows = []
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm", "logit_sac_lsa", "logit_sac_lsa_norm"]:
        y = df_s2_qc[tgt].to_numpy(dtype=float)
        f_ri = fit_reml_full(df_s2_qc, tgt, MECH_SPECS_C)

        def reml_rs_nll(params):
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
            reml_rs_nll,
            [np.log(max(f_ri["var_team"], 1e-4)), np.log(0.05), np.log(max(f_ri["var_resid"], 1e-4)), 0.0],
            method="BFGS",
        )
        s2_u = np.exp(res.x[0])
        s2_b = np.exp(res.x[1])
        s2_e = np.exp(res.x[2])
        rho = np.tanh(res.x[3]) * 0.99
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
        cov_beta = la.inv(XtVinvX)
        beta = cov_beta @ XtVinvy
        se = np.sqrt(np.diag(cov_beta))
        t_stat = float(beta[q_idx] / se[q_idx])
        # Conservative cluster df = m - 2 = 24
        p_rs = float(2.0 * stats.t.sf(abs(t_stat), df=m - 2))
        rows.append({
            "target": tgt,
            "beta_logQ_RI": float(f_ri["beta"][q_idx]),
            "se_logQ_RI": float(np.sqrt(np.diag(f_ri["cov_beta"]))[q_idx]),
            "beta_logQ_RS": float(beta[q_idx]),
            "se_logQ_RS": float(se[q_idx]),
            "t_RS": t_stat,
            "p_RS_df24": p_rs,
            "var_slope_logQdev": float(s2_b),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "final_random_slope_q.csv", index=False)
    return out


def compute_exact_shapley(df_sub: pd.DataFrame, target: str) -> dict:
    """Exact 2^8 = 256 REML-Shapley decomposition."""
    f_full = fit_reml_full(df_sub, target, MECH_SPECS_C, compute_satt=False)
    var_tot = f_full["var_tot"]
    factors = [c for c, _ in MECH_SPECS_C]
    n_f = len(factors)
    r2_cache = {0: 0.0}
    for mask in range(1, 1 << n_f):
        sub_specs = [MECH_SPECS_C[i] for i in range(n_f) if (mask >> i) & 1]
        fm = fit_reml_full(df_sub, target, sub_specs, compute_satt=False)
        r2_cache[mask] = fm["var_fe"] / var_tot * 100.0

    import math
    shap_pct = {}
    for i, fac in enumerate(factors):
        contrib = 0.0
        others = [j for j in range(n_f) if j != i]
        for k in range(n_f):
            w = math.factorial(k) * math.factorial(n_f - k - 1) / math.factorial(n_f)
            for comb in itertools.combinations(others, k):
                m_without = sum(1 << j for j in comb)
                m_with = m_without | (1 << i)
                contrib += w * (r2_cache[m_with] - r2_cache[m_without])
        shap_pct[fac] = contrib
    shap_pct["Between_Sub_RE"] = f_full["team_icc_pct"]
    shap_pct["Residual"] = f_full["resid_pct"]
    shap_pct["var_tot"] = var_tot
    return shap_pct


def loso_cv_r2(df_sub: pd.DataFrame, target: str, specs: list) -> tuple[float, float]:
    y = df_sub[target].to_numpy(dtype=float)
    X, _, _ = build_named_design_matrix(df_sub, specs)
    f_in = fit_reml_full(df_sub, target, specs, compute_satt=False)
    in_r2 = 1.0 - float(np.sum((y - X @ f_in["beta"]) ** 2) / np.sum((y - y.mean()) ** 2))

    preds = np.empty_like(y)
    for tid in df_sub["team_id"].unique():
        tr_m = (df_sub["team_id"] != tid).to_numpy()
        te_m = ~tr_m
        f_tr = fit_reml_full(df_sub.iloc[tr_m], target, specs, compute_satt=False)
        preds[te_m] = X[te_m] @ f_tr["beta"]
    cv_r2 = 1.0 - float(np.sum((y - preds) ** 2) / np.sum((y - y.mean()) ** 2))
    return in_r2, cv_r2


def looo_and_sensitivity(df_s2_qc: pd.DataFrame) -> pd.DataFrame:
    """LOOO, Cook's distance proxy, Case-Only LOSO-CV baseline, and sensitivity excluding Sub. 2 Case 4."""
    rows = []
    # LOOO + Cook's D on AWSS*
    X, col_names, _ = build_named_design_matrix(df_s2_qc, MECH_SPECS_C)
    f_aw = fit_reml_full(df_s2_qc, "log_sac_awss_norm", MECH_SPECS_C, compute_satt=False)
    resid = df_s2_qc["log_sac_awss_norm"].to_numpy() - X @ f_aw["beta"]
    H_diag = np.diag(X @ la.inv(X.T @ X) @ X.T)
    p = X.shape[1]
    mse = float(np.mean(resid ** 2))
    cooks_d = (resid ** 2 / (p * mse)) * (H_diag / ((1.0 - H_diag) ** 2))

    df_diag = df_s2_qc[["team_id", "case_id", "sac_awss_norm"]].copy()
    df_diag["resid"] = resid
    df_diag["cooks_d"] = cooks_d
    # LOOO var_tot ratio
    looo_ratios = []
    for i in range(len(df_s2_qc)):
        fi = fit_reml_full(df_s2_qc.drop(df_s2_qc.index[i]), "log_sac_awss_norm", MECH_SPECS_C, compute_satt=False)
        looo_ratios.append(fi["var_tot"] / f_aw["var_tot"])
    df_diag["looo_var_ratio"] = looo_ratios
    print("\n=== Top 5 Influential Observations in Stage 2 AWSS* (LOOO & Cook's D) ===")
    print(df_diag.nsmallest(5, "looo_var_ratio").to_string(index=False))

    # Case-Only vs 8-Factor LOSO-CV on QC (n=125) and Excl Sub. 2 Case 4 (n=124)
    df_no_s2c4 = df_s2_qc[~((df_s2_qc["team_id"].astype(str) == "2") & (df_s2_qc["case_id"] == "Case_4"))].copy()
    for coh_lbl, sub_d in [("QC_n125", df_s2_qc), ("QC_Excl_S2C4_n124", df_no_s2c4)]:
        for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm"]:
            in_c, cv_c = loso_cv_r2(sub_d, tgt, [("case_id", True)])
            in_8, cv_8 = loso_cv_r2(sub_d, tgt, MECH_SPECS_C)
            rows.append({"analysis": "LOSO_CV", "cohort": coh_lbl, "target": tgt, "model": "Case_Only_p5", "in_r2": in_c, "cv_r2": cv_c})
            rows.append({"analysis": "LOSO_CV", "cohort": coh_lbl, "target": tgt, "model": "Mech_8Factor_p13", "in_r2": in_8, "cv_r2": cv_8})

    # Shapley comparison QC_n125 vs Excl_S2C4_n124
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm"]:
        sh_no = compute_exact_shapley(df_no_s2c4, tgt)
        for k, v in sh_no.items():
            rows.append({"analysis": "Shapley_Excl_S2C4", "cohort": "QC_Excl_S2C4_n124", "target": tgt, "model": k, "in_r2": v, "cv_r2": np.nan})

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "final_looo_and_loso_baseline.csv", index=False)
    return out


def mundlak_outflow_and_student_t(df_s2_qc: pd.DataFrame) -> pd.DataFrame:
    """Same-model Mundlak contextual effect, Total-effect Outflow BC, and nu=4 Student-t LMM."""
    rows = []
    df_s2_qc = df_s2_qc.copy()
    df_s2_qc["logQ_bar"] = df_s2_qc.groupby("team_id")["logQ_c"].transform("mean")
    df_s2_qc["logQ_dev"] = df_s2_qc["logQ_c"] - df_s2_qc["logQ_bar"]

    mund_specs = [
        ("case_id", True), ("logQ_bar", False), ("logQ_dev", False),
        ("logD_c", False), ("outdiv_c", False), ("temporal_scheme_lbl", True),
        ("outflow_bc_lbl", True), ("rheology_lbl", True), ("exp_combined", False),
    ]
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm"]:
        fm = fit_reml_full(df_s2_qc, tgt, mund_specs)
        ib = fm["col_names"].index("logQ_bar")
        iw = fm["col_names"].index("logQ_dev")
        # Contextual contrast: beta_between - beta_within
        c = np.zeros(fm["p"])
        c[ib] = 1.0
        c[iw] = -1.0
        est = float(c @ fm["beta"])
        se_c = float(np.sqrt(c @ fm["cov_beta"] @ c))
        # Satterthwaite df for logQ_bar (cluster-level)
        _, df_b, _ = satterthwaite_wald(fm, [ib])
        p_ctx = float(2.0 * stats.t.sf(abs(est / se_c), df=df_b))
        rows.append({
            "analysis": "Mundlak_Contextual",
            "target": tgt,
            "term": "beta_between_minus_within",
            "beta": est,
            "se": se_c,
            "p_val": p_ctx,
            "extra": float(df_b),
        })

    # Total-effect Outflow BC (omitting mediator outdiv_c)
    specs_no_outdiv = [s for s in MECH_SPECS_C if s[0] != "outdiv_c"]
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm"]:
        fo = fit_reml_full(df_s2_qc, tgt, specs_no_outdiv)
        idx_bc = [i for i, t in enumerate(fo["col_terms"]) if t == "outflow_bc_lbl"]
        _, _, p_bc = satterthwaite_wald(fo, idx_bc)
        iz = fo["col_names"].index("outflow_bc_lbl[Zero_Pres]")
        io = fo["col_names"].index("outflow_bc_lbl[Other]")
        rows.append({
            "analysis": "OutflowBC_Total_NoMediator",
            "target": tgt,
            "term": "outflow_bc_ZeroPres_vs_Cube",
            "beta": float(fo["beta"][iz]),
            "se": float(np.sqrt(np.diag(fo["cov_beta"]))[iz]),
            "p_val": float(p_bc),
            "extra": float(fo["beta"][io]),
        })

    # Finite-variance Student-t LMM (fixed nu = 4.0)
    X, col_names, _ = build_named_design_matrix(df_s2_qc, MECH_SPECS_C)
    clusters = df_s2_qc["team_id"].astype("category").cat.codes.to_numpy()
    m = int(clusters.max() + 1)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(25)
    gh_u = np.sqrt(2.0) * gh_x
    gh_logw = np.log(gh_w) - 0.5 * np.log(np.pi)
    nu_fixed = 4.0

    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm"]:
        y = df_s2_qc[tgt].to_numpy(dtype=float)
        fg = fit_reml_full(df_s2_qc, tgt, MECH_SPECS_C, compute_satt=False)

        def nll_nu4(theta):
            beta = theta[: X.shape[1]]
            sig_u = np.exp(theta[X.shape[1]])
            sig_e = np.exp(theta[X.shape[1] + 1])
            res = y - X @ beta
            ll = 0.0
            for g in range(m):
                rg = res[clusters == g][:, None] - sig_u * gh_u[None, :]
                lt = stats.t.logpdf(rg / sig_e, df=nu_fixed) - np.log(sig_e)
                ll += np.logaddexp.reduce(lt.sum(axis=0) + gh_logw)
            return -ll

        x0 = np.concatenate([fg["beta"], [np.log(max(np.sqrt(fg["var_team"]), 0.05)), np.log(max(np.sqrt(fg["var_resid"]), 0.05))]])
        res_opt = optimize.minimize(nll_nu4, x0, method="BFGS", options={"maxiter": 400})
        se_t = np.sqrt(np.maximum(np.diag(res_opt.hess_inv), 1e-12))
        for k_name in ["logQ_c", "logD_c", "outdiv_c"]:
            idx = col_names.index(k_name)
            b_t = float(res_opt.x[idx])
            s_t = float(se_t[idx])
            p_t = float(2.0 * stats.t.sf(abs(b_t / s_t), df=m - 2))
            rows.append({
                "analysis": "Student_t_nu4",
                "target": tgt,
                "term": k_name,
                "beta": b_t,
                "se": s_t,
                "p_val": p_t,
                "extra": nu_fixed,
            })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "final_mundlak_mediator_student_t4.csv", index=False)
    return out


def main():
    df_s1_full, df_s1_qc, df_s2_qc = prepare_data()
    print("\n=== 1. Stage 1 Paired B=1000 ===")
    s1_df = stage1_paired_boot_1000(df_s1_full, df_s1_qc)
    print(s1_df.to_string(index=False))

    print("\n=== 2. Centered Stage 2 B=1000 ===")
    s2_df = centered_stage2_b1000(df_s2_qc)
    print(s2_df[s2_df["term"].isin(["Intercept", "logQ_c", "logD_c", "outdiv_c"])].to_string(index=False))

    print("\n=== 3. Random-Slope Q Inference ===")
    rs_df = random_slope_q_inference(df_s2_qc)
    print(rs_df.to_string(index=False))

    print("\n=== 4. LOOO & Case-Only LOSO-CV Baseline ===")
    lo_df = looo_and_sensitivity(df_s2_qc)
    print(lo_df.to_string(index=False))

    print("\n=== 5. Mundlak Contextual, OutflowBC Total, Student-t nu=4 ===")
    mu_df = mundlak_outflow_and_student_t(df_s2_qc)
    print(mu_df.to_string(index=False))


if __name__ == "__main__":
    main()
