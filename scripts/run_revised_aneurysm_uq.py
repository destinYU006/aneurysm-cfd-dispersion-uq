"""Comprehensive revised statistical pipeline addressing all peer-review critiques:
- Exact denominator verification (MCA Calculated WSS) and direct parent WSS REML regression
- Raw/case-demeaned correlations, VIFs, Mundlak between/within slopes, upstream mediation, LOSO-CV
- Stage 1 unconditional REML VC across all 6 endpoints (including Smithson-Verkuilen logit LSA)
  on Full (n=139), QC-Drop34 (n=134), Replace34-SelfRep (n=139), and QC-BaseTeam (m=25)
  with B=500 non-parametric submission-cluster bootstrap 95% CIs
- Stage 2 parsimonious 8-factor mechanistic REML LMM (p=13) with Satterthwaite df Wald F-tests,
  Holm-Bonferroni multiplicity correction, cluster-bootstrap CIs on GLS slopes, TOST equivalence,
  sensitivity models (categorical experience, no-case-dummies, upstream-protocol-only, BaseTeam m=24, Replace34)
- Exact 2^8 = 256-subset individual-factor REML-Shapley decomposition in both absolute variance (sigma^2) and %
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
            cats = sorted(df_sub[col].astype(str).unique())
            if len(cats) > 1:
                dummies = pd.get_dummies(
                    pd.Categorical(df_sub[col].astype(str), categories=cats),
                    drop_first=True,
                    dtype=float,
                )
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


def fit_reml_full(
    df_sub: pd.DataFrame,
    target: str,
    col_specs: list[tuple[str, bool]],
    cluster_col: str = "team_id",
    compute_satt: bool = True,
) -> dict:
    """Fit random-intercept REML LMM via exact sufficient-statistic Woodbury/Sherman-Morrison identity."""
    y = df_sub[target].to_numpy(dtype=float)
    X, col_names, col_terms = build_named_design_matrix(df_sub, col_specs)
    n, p = X.shape

    clusters = df_sub[cluster_col].astype("category").cat.codes.to_numpy()
    m = int(clusters.max() + 1)

    # Sufficient statistics by cluster (avoids O(n^3) dense Cholesky inside optimizer)
    n_k = np.bincount(clusters, minlength=m).astype(float)
    ZX = np.zeros((m, p), dtype=float)
    np.add.at(ZX, clusters, X)
    Zy = np.bincount(clusters, weights=y, minlength=m).astype(float)
    XtX = X.T @ X
    Xty = X.T @ y
    yty = float(y @ y)

    def neg_reml(log_ratio: float) -> float:
        lam = np.exp(log_ratio)
        w = lam / (1.0 + lam * n_k)
        XtVinvX = XtX - (ZX.T * w) @ ZX
        XtVinvy = Xty - ZX.T @ (w * Zy)
        beta = np.linalg.solve(XtVinvX, XtVinvy)
        quad = max(1e-15, (yty - float(np.sum(w * (Zy ** 2)))) - float(XtVinvy @ beta))
        s2 = quad / (n - p)
        logdet_V = float(np.sum(np.log(1.0 + lam * n_k)))
        _, logdet_X = np.linalg.slogdet(XtVinvX)
        return 0.5 * (logdet_V + float(logdet_X) + (n - p) * np.log(s2) + (n - p))

    res = optimize.minimize_scalar(neg_reml, bounds=(-14, 10), method="bounded")
    lam = float(np.exp(res.x))
    w = lam / (1.0 + lam * n_k)
    XtVinvX = XtX - (ZX.T * w) @ ZX
    XtVinvy = Xty - ZX.T @ (w * Zy)
    cov_beta_unscaled = np.linalg.inv(XtVinvX)
    beta = cov_beta_unscaled @ XtVinvy

    marg_resid = y - X @ beta
    Zr = np.bincount(clusters, weights=marg_resid, minlength=m).astype(float)
    quad = float(marg_resid @ marg_resid) - float(np.sum(w * (Zr ** 2)))
    var_resid = quad / (n - p)
    var_team = lam * var_resid
    cov_beta = var_resid * cov_beta_unscaled
    se_beta = np.sqrt(np.diag(cov_beta))

    # BLUP u_hat_k = lam / (1 + lam * n_k) * sum_{i in k} r_i = w_k * Zr_k
    u_hat = w * Zr
    cond_resid = marg_resid - u_hat[clusters]

    var_fe = float(np.var(X @ beta, ddof=1)) if p > 1 else 0.0
    var_tot = var_fe + var_team + var_resid

    out = {
        "n": n,
        "p": p,
        "n_clusters": m,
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
    if compute_satt:
        Z = np.zeros((n, m))
        Z[np.arange(n), clusters] = 1.0
        ZZt = Z @ Z.T
        Vinv = (np.eye(n) - (Z * w) @ Z.T) / var_resid
        VinvX = Vinv @ X
        A_cov = cov_beta
        P = Vinv - VinvX @ A_cov @ VinvX.T
        P_ZZt = P @ ZZt
        I_11 = 0.5 * float(np.sum(P_ZZt * P_ZZt.T))
        I_12 = 0.5 * float(np.sum(P_ZZt * P.T))
        I_22 = 0.5 * float(np.sum(P * P.T))
        I_info = np.array([[I_11, I_12], [I_12, I_22]])
        I_cov = np.linalg.pinv(I_info) if np.linalg.cond(I_info) > 1e10 else np.linalg.inv(I_info)
        out["dA_dlab"] = A_cov @ (VinvX.T @ ZZt @ VinvX) @ A_cov
        out["dA_dres"] = A_cov @ (VinvX.T @ VinvX) @ A_cov
        out["I_cov"] = I_cov
    return out


def satterthwaite_wald(m_fit: dict, idx: list[int]) -> tuple[float, float, float]:
    """Compute Wald F-statistic, Fai-Cornelius Satterthwaite df_den, and p-value."""
    L = np.zeros((len(idx), m_fit["p"]))
    for r_i, c_i in enumerate(idx):
        L[r_i, c_i] = 1.0
    b_sub = L @ m_fit["beta"]
    C = L @ m_fit["cov_beta"] @ L.T
    q = len(idx)
    f_stat = float(b_sub.T @ np.linalg.solve(C, b_sub)) / q

    # Eigen-decompose C for Fai-Cornelius (1996) Satterthwaite df
    eigvals, eigvecs = np.linalg.eigh(C)
    nu_list = []
    for k in range(q):
        l_k = eigvecs[:, k] @ L
        v_k = float(eigvals[k])
        g1 = float(l_k @ m_fit["dA_dlab"] @ l_k)
        g2 = float(l_k @ m_fit["dA_dres"] @ l_k)
        g = np.array([g1, g2])
        denom = float(g.T @ m_fit["I_cov"] @ g)
        nu_k = (2.0 * (v_k ** 2) / denom) if denom > 1e-16 else float(m_fit["n"] - m_fit["p"])
        nu_k = max(2.1, min(float(m_fit["n"] - m_fit["p"]), nu_k))
        nu_list.append(nu_k)

    if q == 1:
        df_den = nu_list[0]
    else:
        E = sum(nu / (nu - 2.0) for nu in nu_list if nu > 2.01)
        df_den = (2.0 * E / (E - q)) if E > q + 1e-6 else 2.1
    df_den = max(1.0, min(float(m_fit["n"] - m_fit["p"]), df_den))
    p_val = float(stats.f.sf(f_stat, q, df_den))
    return f_stat, df_den, p_val


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        val = max(prev, val)
        adj[idx] = val
        prev = val
    return adj


def cluster_bootstrap_stage1(
    df_sub: pd.DataFrame, target: str, cluster_col: str = "team_id", B: int = 500, seed: int = 42
) -> dict:
    """Non-parametric submission-cluster bootstrap (95% percentile CIs) for Stage 1 REML."""
    rng = np.random.default_rng(seed)
    clusters = sorted(df_sub[cluster_col].astype(str).unique())
    m = len(clusters)
    grouped = {c: df_sub[df_sub[cluster_col].astype(str) == c].copy() for c in clusters}

    recs = []
    for _ in range(B):
        sampled = rng.choice(clusters, size=m, replace=True)
        parts = []
        for idx, c in enumerate(sampled):
            part = grouped[c].copy()
            part["_boot_cid"] = f"B_{idx}"
            parts.append(part)
        boot_df = pd.concat(parts, ignore_index=True)
        res = fit_reml_full(boot_df, target, [("case_id", True)], cluster_col="_boot_cid", compute_satt=False)
        if res["converged"]:
            recs.append({
                "var_tot": res["var_tot"],
                "var_fe": res["var_fe"],
                "var_team": res["var_team"],
                "var_resid": res["var_resid"],
                "case_pct": res["r2_marginal_pct"],
                "icc_pct": res["team_icc_pct"],
                "resid_pct": res["resid_pct"],
            })
    bdf = pd.DataFrame(recs)
    out = {"B_valid": len(bdf)}
    for k in bdf.columns:
        out[f"{k}_ci_low"] = float(np.percentile(bdf[k], 2.5))
        out[f"{k}_ci_high"] = float(np.percentile(bdf[k], 97.5))
    return out


def cluster_bootstrap_stage2(
    df_sub: pd.DataFrame, target: str, col_specs: list[tuple[str, bool]], B: int = 500, seed: int = 42
) -> dict:
    """Submission-cluster bootstrap for Stage 2 REML variance components and GLS slopes."""
    rng = np.random.default_rng(seed)
    clusters = sorted(df_sub["team_id"].astype(str).unique())
    m = len(clusters)
    grouped = {c: df_sub[df_sub["team_id"].astype(str) == c].copy() for c in clusters}

    vc_recs = []
    beta_recs: dict[str, list[float]] = {}
    for _ in range(B):
        sampled = rng.choice(clusters, size=m, replace=True)
        parts = []
        for idx, c in enumerate(sampled):
            part = grouped[c].copy()
            part["_boot_cid"] = f"B_{idx}"
            parts.append(part)
        boot_df = pd.concat(parts, ignore_index=True)
        res = fit_reml_full(boot_df, target, col_specs, cluster_col="_boot_cid", compute_satt=False)
        if res["converged"]:
            vc_recs.append({
                "var_tot": res["var_tot"],
                "var_fe": res["var_fe"],
                "var_team": res["var_team"],
                "var_resid": res["var_resid"],
                "r2_marginal_pct": res["r2_marginal_pct"],
                "team_icc_pct": res["team_icc_pct"],
                "resid_pct": res["resid_pct"],
            })
            for nm, bval in zip(res["col_names"], res["beta"]):
                beta_recs.setdefault(nm, []).append(float(bval))

    vdf = pd.DataFrame(vc_recs)
    out = {"vc_B_valid": len(vdf), "vc": {}, "beta": {}}
    for k in vdf.columns:
        out["vc"][k] = (float(np.percentile(vdf[k], 2.5)), float(np.percentile(vdf[k], 97.5)))
    for nm, vals in beta_recs.items():
        arr = np.asarray(vals)
        out["beta"][nm] = (len(arr), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))
    return out


def compute_dispersion_table(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "sac_awss_Pa", "sac_awss_norm",
        "sac_mwss_Pa", "sac_mwss_norm",
        "sac_lsa", "sac_lsa_norm",
        "mca_diameter_mm", "mca_flow_rate_mLs", "mca_outflow_division",
    ]
    rows = []
    for coh_name, d_coh in [("Full_All_Submissions", df), ("QC_Excl_S34", df[df["team_id"].astype(str) != "34"])]:
        for m in metrics:
            for case_id, g in d_coh.groupby("case_id"):
                s = g[m].dropna()
                q25, med, q75 = np.percentile(s, [25, 50, 75]) if len(s) else (np.nan, np.nan, np.nan)
                iqr = q75 - q25
                is_lsa = m.startswith("sac_lsa")
                iqr_pct = (iqr / med * 100.0) if (not is_lsa and med and med != 0) else np.nan
                rows.append({
                    "cohort": coh_name,
                    "metric": m,
                    "case_id": case_id,
                    "n": len(s),
                    "median": float(med),
                    "q25": float(q25),
                    "q75": float(q75),
                    "iqr": float(iqr),
                    "iqr_pct_of_median": float(iqr_pct) if not np.isnan(iqr_pct) else np.nan,
                    "semi_iqr_pct_of_median": float(iqr_pct / 2.0) if not np.isnan(iqr_pct) else np.nan,
                    "mean": float(s.mean()),
                    "sd": float(s.std(ddof=1)),
                    "cv_pct": float(s.std(ddof=1) / s.mean() * 100.0) if (not is_lsa and s.mean() != 0) else np.nan,
                    "min": float(s.min()),
                    "max": float(s.max()),
                })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(TIDY_PATH)
    for c in [
        "sac_awss_Pa", "sac_awss_norm", "sac_mwss_Pa", "sac_mwss_norm",
        "mca_diameter_mm", "mca_flow_rate_mLs", "mca_calc_wss_Pa",
        "mca_poiseuille_wss_Pa", "mca_wss_ratio",
    ]:
        df[f"log_{c}"] = np.log(df[c].where(df[c] > 0))

    # Smithson-Verkuilen shrinkage logit transform using N_total = 139 valid LSA records
    n_sv = float(df["sac_lsa"].notna().sum())
    assert int(n_sv) == 139, f"Expected 139 valid LSA rows, got {n_sv}"
    for c in ["sac_lsa", "sac_lsa_norm"]:
        p_shrunk = (df[c] * (n_sv - 1.0) + 0.5) / n_sv
        df[f"logit_{c}"] = np.log(p_shrunk / (1.0 - p_shrunk))

    df["base_team"] = df["team_id"].astype(str).str.replace(r"[ab]$", "", regex=True)
    df["exp_cat"] = df["exp_combined"].map({0: "Low_None", 1: "Low_None", 2: "Med", 3: "High"})

    # Replacement sensitivity dataframe (Submission 34's sac_awss_Pa replaced by reported_sac_awss_Pa)
    df_rep = df.copy()
    m34 = df_rep["team_id"].astype(str) == "34"
    df_rep.loc[m34, "sac_awss_Pa"] = df_rep.loc[m34, "reported_sac_awss_Pa"]
    df_rep.loc[m34, "sac_awss_norm"] = df_rep.loc[m34, "reported_sac_awss_Pa"] / df_rep.loc[m34, "mca_calc_wss_Pa"]
    df_rep.loc[m34, "log_sac_awss_Pa"] = np.log(df_rep.loc[m34, "sac_awss_Pa"])
    df_rep.loc[m34, "log_sac_awss_norm"] = np.log(df_rep.loc[m34, "sac_awss_norm"])

    # 1. Dispersion summary (Full & QC)
    disp = compute_dispersion_table(df)
    disp.to_csv(OUT_DIR / "revised_dispersion_by_case.csv", index=False)

    # 2. Direct Parent WSS Regression, Collinearity/VIF, Mediation, & LOSO-CV
    df_qc = df[df["team_id"].astype(str) != "34"].copy()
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
    req_cols = ["team_id", "base_team"] + [c for c, _ in mech_specs]

    parent_rows = []
    for ptgt in ["log_mca_poiseuille_wss_Pa", "log_mca_calc_wss_Pa", "log_mca_wss_ratio"]:
        sub_p = df_qc[req_cols + [ptgt]].dropna().copy()
        mp = fit_reml_full(sub_p, ptgt, mech_specs)
        for idx, (nm, tm, bval, seval) in enumerate(zip(mp["col_names"], mp["col_terms"], mp["beta"], mp["se_beta"])):
            if tm == "Intercept":
                continue
            fval, dfd, pval = satterthwaite_wald(mp, [idx])
            parent_rows.append({
                "target": ptgt,
                "term": tm,
                "coef_name": nm,
                "beta": float(bval),
                "se": float(seval),
                "ci95_low": float(bval - 1.96 * seval),
                "ci95_high": float(bval + 1.96 * seval),
                "wald_F": fval,
                "satt_df_den": dfd,
                "p_F": pval,
                "r2_marginal_pct": mp["r2_marginal_pct"],
                "lab_icc_pct": mp["team_icc_pct"],
                "var_tot": mp["var_tot"],
                "var_lab": mp["var_team"],
                "var_resid": mp["var_resid"],
            })
    pd.DataFrame(parent_rows).to_csv(OUT_DIR / "revised_parent_wss_audit.csv", index=False)

    # Collinearity, VIF, Predictor Variance Partitions, Mediation, LOSO-CV
    sub_cm = df_qc[req_cols + ["log_sac_awss_Pa", "log_sac_awss_norm"]].dropna().copy()
    for col in ["log_mca_flow_rate_mLs", "log_mca_diameter_mm", "mca_outflow_division"]:
        sub_cm[f"{col}_dm"] = sub_cm[col] - sub_cm.groupby("case_id")[col].transform("mean")
    corr_raw = sub_cm[["log_mca_flow_rate_mLs", "log_mca_diameter_mm", "mca_outflow_division"]].corr()
    corr_dm = sub_cm[["log_mca_flow_rate_mLs_dm", "log_mca_diameter_mm_dm", "mca_outflow_division_dm"]].corr()
    vifs_dm = np.diag(np.linalg.inv(corr_dm.to_numpy()))

    audit_rows = []
    for i, col in enumerate(["log_mca_flow_rate_mLs", "log_mca_diameter_mm", "mca_outflow_division"]):
        m_pvc = fit_reml_full(sub_cm, col, [("case_id", True)])
        audit_rows.append({
            "check": "Predictor_VC_and_VIF",
            "variable": col,
            "vif_case_demeaned": float(vifs_dm[i]),
            "var_tot": m_pvc["var_tot"],
            "case_pct": m_pvc["r2_marginal_pct"],
            "between_sub_icc_pct": m_pvc["team_icc_pct"],
            "within_sub_resid_pct": m_pvc["resid_pct"],
        })

    # Upstream-to-Q mediation
    sub_med = df_qc[["team_id", "case_id", "inflow_scaling_lbl", "inlet_location_lbl", "inflow_bc_lbl", "log_mca_flow_rate_mLs"]].dropna().copy()
    mq0 = fit_reml_full(sub_med, "log_mca_flow_rate_mLs", [("case_id", True)])
    mq1 = fit_reml_full(sub_med, "log_mca_flow_rate_mLs", [("case_id", True), ("inflow_scaling_lbl", True), ("inlet_location_lbl", True), ("inflow_bc_lbl", True)])
    audit_rows.append({
        "check": "Upstream_BC_to_logQ_Mediation",
        "variable": "log_mca_flow_rate_mLs",
        "vif_case_demeaned": np.nan,
        "var_tot": mq1["var_tot"],
        "case_pct": mq0["r2_marginal_pct"],
        "between_sub_icc_pct": mq1["team_icc_pct"],
        "within_sub_resid_pct": mq1["r2_marginal_pct"],  # stores R2m with upstream BCs
    })

    # LOSO-CV R2: 8-factor mechanistic (p=13) vs 12-factor full questionnaire (p=25)
    full_q_specs = [
        ("case_id", True), ("temporal_scheme_lbl", True), ("inlet_location_lbl", True),
        ("inflow_scaling_lbl", True), ("inflow_bc_lbl", True), ("outflow_bc_lbl", True),
        ("log_mca_diameter_mm", False), ("mca_outflow_division", False),
        ("rheology_lbl", True), ("viscosity_cP", False), ("exp_seg_lbl", True), ("exp_cfd_lbl", True),
    ]
    all_q_cols = list(set(["team_id"] + [c for c, _ in full_q_specs] + [c for c, _ in mech_specs]))
    sub_cv = df_qc[all_q_cols + ["log_sac_awss_Pa", "log_sac_awss_norm"]].dropna().copy()
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm"]:
        for mname, sp in [("Mechanistic_8Factor_p13", mech_specs), ("Full_Questionnaire_p25", full_q_specs)]:
            X_all, _, _ = build_named_design_matrix(sub_cv, sp)
            y_all = sub_cv[tgt].to_numpy()
            preds = np.zeros_like(y_all)
            for tid in sub_cv["team_id"].unique():
                mask = (sub_cv["team_id"] == tid).to_numpy()
                beta_tr, _, _, _ = np.linalg.lstsq(X_all[~mask], y_all[~mask], rcond=None)
                preds[mask] = X_all[mask] @ beta_tr
            r2_in = 1.0 - float(np.sum((y_all - X_all @ np.linalg.lstsq(X_all, y_all, rcond=None)[0]) ** 2) / np.sum((y_all - y_all.mean()) ** 2))
            r2_cv = 1.0 - float(np.sum((y_all - preds) ** 2) / np.sum((y_all - y_all.mean()) ** 2))
            audit_rows.append({
                "check": f"LOSO_CV_{mname}",
                "variable": tgt,
                "vif_case_demeaned": np.nan,
                "var_tot": float(X_all.shape[1]),
                "case_pct": r2_in,
                "between_sub_icc_pct": r2_cv,
                "within_sub_resid_pct": np.nan,
            })
    pd.DataFrame(audit_rows).to_csv(OUT_DIR / "revised_collinearity_and_mediation.csv", index=False)

    # 3. Stage 1 Unconditional Variance Components (All 6 endpoints, all 4 cohorts + B=500 cluster bootstrap)
    all_targets = [
        "log_sac_awss_Pa", "log_sac_awss_norm",
        "log_sac_mwss_Pa", "log_sac_mwss_norm",
        "logit_sac_lsa", "logit_sac_lsa_norm",
    ]
    s1_cohorts = [
        ("Full_n139", df, "team_id", False),
        ("QC_Drop34_n134", df_qc, "team_id", True),
        ("Replace34_SelfRep_n139", df_rep, "team_id", False),
        ("QC_BaseTeam_n134", df_qc, "base_team", False),
    ]
    s1_rows = []
    for coh_name, d_coh, grp_col, do_boot in s1_cohorts:
        for tgt in all_targets:
            sub = d_coh[[grp_col, "case_id", tgt]].dropna().copy()
            sub_fit = (
                sub.drop(columns=["team_id"], errors="ignore").rename(columns={grp_col: "team_id"})
                if grp_col != "team_id"
                else sub
            )
            m1 = fit_reml_full(sub_fit, tgt, [("case_id", True)])
            row = {
                "cohort": coh_name,
                "target": tgt,
                "n_obs": m1["n"],
                "n_clusters": m1["n_clusters"],
                "var_tot": m1["var_tot"],
                "var_case": m1["var_fe"],
                "var_lab": m1["var_team"],
                "var_resid": m1["var_resid"],
                "case_pct": m1["r2_marginal_pct"],
                "lab_icc_pct": m1["team_icc_pct"],
                "resid_pct": m1["resid_pct"],
            }
            if do_boot or (coh_name == "Full_n139" and tgt in ["log_sac_awss_Pa", "log_sac_awss_norm"]):
                b_ci = cluster_bootstrap_stage1(sub_fit, tgt, cluster_col="team_id", B=500, seed=42)
                row.update(b_ci)
            s1_rows.append(row)
    s1_df = pd.DataFrame(s1_rows)
    s1_df.to_csv(OUT_DIR / "revised_stage1_vc_with_boot.csv", index=False)

    # LOTO influence diagnostics across all 4 WSS metrics (Stage 1 n=139 and Stage 2 n=130)
    loto_rows = []
    wss_targets = ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm"]
    for tgt in wss_targets:
        sub1 = df[["team_id", "case_id", tgt]].dropna().copy()
        base1 = fit_reml_full(sub1, tgt, [("case_id", True)])["var_tot"]
        sub2 = df[req_cols + [tgt]].dropna().copy()
        base2 = fit_reml_full(sub2, tgt, mech_specs)["var_tot"]
        for tid in sorted(sub1["team_id"].astype(str).unique()):
            r1 = fit_reml_full(sub1[sub1["team_id"].astype(str) != tid], tgt, [("case_id", True)])
            row_l = {
                "target": tgt,
                "dropped_submission": tid,
                "stage1_var_tot": r1["var_tot"],
                "stage1_ratio": r1["var_tot"] / base1,
                "stage1_base_var_tot": base1,
            }
            if tid in set(sub2["team_id"].astype(str).unique()):
                r2 = fit_reml_full(sub2[sub2["team_id"].astype(str) != tid], tgt, mech_specs)
                row_l["stage2_var_tot"] = r2["var_tot"]
                row_l["stage2_ratio"] = r2["var_tot"] / base2
                row_l["stage2_base_var_tot"] = base2
            else:
                row_l["stage2_var_tot"] = np.nan
                row_l["stage2_ratio"] = np.nan
                row_l["stage2_base_var_tot"] = base2
            loto_rows.append(row_l)
    pd.DataFrame(loto_rows).to_csv(OUT_DIR / "revised_loto_all_metrics.csv", index=False)

    # 4. Stage 2 Mechanistic LMM: Full (n=130), QC (n=125 + B=500 bootstrap), Replace34 (n=130), BaseTeam (m=24)
    s2_cohorts = [
        ("Full_n130", df, "team_id", False),
        ("QC_Drop34_n125", df_qc, "team_id", True),
        ("Replace34_SelfRep_n130", df_rep, "team_id", False),
        ("QC_BaseTeam_m24", df_qc, "base_team", False),
    ]
    s2_vc_rows = []
    s2_test_rows = []
    s2_coef_rows = []

    for coh_name, d_coh, grp_col, is_primary_qc in s2_cohorts:
        for tgt in all_targets:
            sub = d_coh[req_cols + [tgt]].dropna().copy()
            sub_fit = (
                sub.drop(columns=["team_id"], errors="ignore").rename(columns={grp_col: "team_id"})
                if grp_col != "team_id"
                else sub
            )
            m2 = fit_reml_full(sub_fit, tgt, mech_specs)
            w_cond, p_cond = stats.shapiro(m2["cond_resid"])
            vc_row = {
                "cohort": coh_name,
                "target": tgt,
                "n_obs": m2["n"],
                "n_clusters": m2["n_clusters"],
                "p": m2["p"],
                "var_tot": m2["var_tot"],
                "var_fixed": m2["var_fe"],
                "var_lab": m2["var_team"],
                "var_resid": m2["var_resid"],
                "r2_marginal_pct": m2["r2_marginal_pct"],
                "lab_icc_pct": m2["team_icc_pct"],
                "resid_pct": m2["resid_pct"],
                "cond_shapiro_W": float(w_cond),
                "cond_shapiro_p": float(p_cond),
            }

            boot_res = None
            if is_primary_qc:
                boot_res = cluster_bootstrap_stage2(sub_fit, tgt, mech_specs, B=500, seed=42)
                for k, (lo, hi) in boot_res["vc"].items():
                    vc_row[f"{k}_ci_low"] = lo
                    vc_row[f"{k}_ci_high"] = hi
            s2_vc_rows.append(vc_row)

            # Extract term tests (primary inference via Satterthwaite REML Wald F)
            for col, _ in mech_specs:
                idx = [i for i, t in enumerate(m2["col_terms"]) if t == col]
                f_stat, df_den, p_f = satterthwaite_wald(m_fit=m2, idx=idx)
                s2_test_rows.append({
                    "cohort": coh_name,
                    "target": tgt,
                    "term": col,
                    "df_num": len(idx),
                    "satt_df_den": df_den,
                    "reml_wald_F": f_stat,
                    "p_F": p_f,
                })

            # Save GLS coefficients (+ bootstrap CIs for QC)
            if is_primary_qc or coh_name == "Full_n130":
                for idx_c, (nm, tm, bval, seval) in enumerate(zip(m2["col_names"], m2["col_terms"], m2["beta"], m2["se_beta"])):
                    c_row = {
                        "cohort": coh_name,
                        "target": tgt,
                        "term": tm,
                        "coef_name": nm,
                        "beta": float(bval),
                        "se": float(seval),
                        "ci95_low": float(bval - 1.96 * seval),
                        "ci95_high": float(bval + 1.96 * seval),
                    }
                    if boot_res and nm in boot_res["beta"]:
                        b_cnt, blo, bhi = boot_res["beta"][nm]
                        c_row["boot_B_valid"] = b_cnt
                        c_row["boot_ci95_low"] = blo
                        c_row["boot_ci95_high"] = bhi
                    if tm != "Intercept":
                        _, df_d, p_s = satterthwaite_wald(m2, [idx_c])
                        c_row["satt_df_den"] = df_d
                        c_row["p_wald_F"] = p_s
                    s2_coef_rows.append(c_row)

    s2_vc_df = pd.DataFrame(s2_vc_rows)
    s2_test_df = pd.DataFrame(s2_test_rows)
    s2_coef_df = pd.DataFrame(s2_coef_rows)

    # Apply Holm-Bonferroni correction across the 7 non-case predictors x 6 endpoints (42 tests) within QC_Drop34_n125
    # and also within each 7-test family per endpoint
    s2_test_df["p_Holm_42"] = np.nan
    s2_test_df["p_Holm_within7"] = np.nan
    mask_qc = (s2_test_df["cohort"] == "QC_Drop34_n125") & (s2_test_df["term"] != "case_id")
    s2_test_df.loc[mask_qc, "p_Holm_42"] = holm_adjust(s2_test_df.loc[mask_qc, "p_F"].to_numpy())
    for coh_name in s2_test_df["cohort"].unique():
        for tgt in all_targets:
            mk = (s2_test_df["cohort"] == coh_name) & (s2_test_df["target"] == tgt) & (s2_test_df["term"] != "case_id")
            s2_test_df.loc[mk, "p_Holm_within7"] = holm_adjust(s2_test_df.loc[mk, "p_F"].to_numpy())

    s2_vc_df.to_csv(OUT_DIR / "revised_stage2_vc_and_tests.csv", index=False)
    s2_test_df.to_csv(OUT_DIR / "revised_stage2_term_tests.csv", index=False)
    s2_coef_df.to_csv(OUT_DIR / "revised_stage2_coefficients.csv", index=False)

    # 5. TOST Equivalence & Slope-Difference Check + Sensitivity Models
    sens_rows = []
    for tgt_abs, tgt_norm in [("log_sac_awss_Pa", "log_sac_awss_norm"), ("log_sac_mwss_Pa", "log_sac_mwss_norm")]:
        c_n = s2_coef_df[(s2_coef_df["cohort"] == "QC_Drop34_n125") & (s2_coef_df["target"] == tgt_norm) & (s2_coef_df["term"] == "log_mca_diameter_mm")].iloc[0]
        b_n, se_n, df_n = float(c_n["beta"]), float(c_n["se"]), float(c_n["satt_df_den"])
        t95 = float(stats.t.ppf(0.95, df_n))
        delta_90 = abs(b_n) + t95 * se_n
        p_tost_10 = max(
            float(stats.t.sf((b_n - (-1.0)) / se_n, df_n)),
            float(stats.t.cdf((b_n - 1.0) / se_n, df_n)),
        )
        p_tost_05 = max(
            float(stats.t.sf((b_n - (-0.5)) / se_n, df_n)),
            float(stats.t.cdf((b_n - 0.5) / se_n, df_n)),
        )
        sens_rows.append({
            "analysis": "TOST_Diameter_Equivalence",
            "target": tgt_norm,
            "beta_logD": b_n,
            "se_logD": se_n,
            "satt_df_den": df_n,
            "min_equiv_margin_90pct": delta_90,
            "p_tost_delta_1.0": p_tost_10,
            "p_tost_delta_0.5": p_tost_05,
        })

    # Categorical Experience (Low/None, Med, High) vs Continuous, Mundlak, No-Case, Upstream-Only
    sub_s = df_qc[req_cols + ["exp_cat", "inflow_scaling_lbl", "inlet_location_lbl", "inflow_bc_lbl"] + wss_targets].dropna().copy()
    for col in ["log_mca_flow_rate_mLs", "log_mca_diameter_mm", "mca_outflow_division"]:
        sub_s[f"{col}_bar"] = sub_s.groupby("team_id")[col].transform("mean")
        sub_s[f"{col}_dev"] = sub_s[col] - sub_s[f"{col}_bar"]

    # Categorical Experience test in QC_Drop34_n125
    cat_specs = [s if s[0] != "exp_combined" else ("exp_cat", True) for s in mech_specs]
    for tgt in wss_targets:
        mc = fit_reml_full(sub_s, tgt, cat_specs)
        idx_e = [i for i, t in enumerate(mc["col_terms"]) if t == "exp_cat"]
        f_e, dfd_e, p_e = satterthwaite_wald(mc, idx_e)
        sens_rows.append({
            "analysis": "Categorical_Experience_2df",
            "target": tgt,
            "beta_logD": f_e,
            "se_logD": dfd_e,
            "satt_df_den": p_e,
            "min_equiv_margin_90pct": np.nan,
            "p_tost_delta_1.0": np.nan,
            "p_tost_delta_0.5": np.nan,
        })

    # Upstream-Protocol-Only LMM (no downstream Q, D, Division)
    up_only_specs = [
        ("case_id", True), ("inflow_scaling_lbl", True), ("inlet_location_lbl", True),
        ("inflow_bc_lbl", True), ("outflow_bc_lbl", True), ("temporal_scheme_lbl", True),
        ("rheology_lbl", True), ("exp_combined", False),
    ]
    for tgt in wss_targets:
        mu = fit_reml_full(sub_s, tgt, up_only_specs)
        sens_rows.append({
            "analysis": "Upstream_Protocol_Only_LMM",
            "target": tgt,
            "beta_logD": mu["r2_marginal_pct"],
            "se_logD": mu["team_icc_pct"],
            "satt_df_den": mu["var_tot"],
            "min_equiv_margin_90pct": mu["var_team"],
            "p_tost_delta_1.0": mu["var_resid"],
            "p_tost_delta_0.5": np.nan,
        })

    # Mundlak between/within slopes & No-Case model
    mund_specs = [
        ("case_id", True),
        ("log_mca_flow_rate_mLs_bar", False), ("log_mca_flow_rate_mLs_dev", False),
        ("log_mca_diameter_mm_bar", False), ("log_mca_diameter_mm_dev", False),
        ("mca_outflow_division_dev", False),
    ]
    for tgt in wss_targets:
        mm = fit_reml_full(sub_s, tgt, mund_specs)
        d_b = dict(zip(mm["col_names"], zip(mm["beta"], mm["se_beta"])))
        sens_rows.append({
            "analysis": "Mundlak_Q_between_vs_within",
            "target": tgt,
            "beta_logD": d_b["log_mca_flow_rate_mLs_bar"][0],
            "se_logD": d_b["log_mca_flow_rate_mLs_bar"][1],
            "satt_df_den": d_b["log_mca_flow_rate_mLs_dev"][0],
            "min_equiv_margin_90pct": d_b["log_mca_flow_rate_mLs_dev"][1],
            "p_tost_delta_1.0": d_b["log_mca_diameter_mm_bar"][0],
            "p_tost_delta_0.5": d_b["log_mca_diameter_mm_dev"][0],
        })
        mn = fit_reml_full(sub_s, tgt, [s for s in mech_specs if s[0] != "case_id"])
        dn = dict(zip(mn["col_names"], zip(mn["beta"], mn["se_beta"])))
        sens_rows.append({
            "analysis": "No_Case_Dummies_Pooled",
            "target": tgt,
            "beta_logD": dn["log_mca_flow_rate_mLs"][0],
            "se_logD": dn["log_mca_flow_rate_mLs"][1],
            "satt_df_den": dn["log_mca_diameter_mm"][0],
            "min_equiv_margin_90pct": dn["log_mca_diameter_mm"][1],
            "p_tost_delta_1.0": mn["r2_marginal_pct"],
            "p_tost_delta_0.5": mn["team_icc_pct"],
        })
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "revised_sensitivity_models.csv", index=False)

    # 6. Exact 2^8 = 256-subset Individual-Factor REML-Shapley Budget (All 6 endpoints, QC_Drop34_n125)
    groups8 = {
        "Case_Anatomy": [("case_id", True)],
        "Inflow_Rate_Q": [("log_mca_flow_rate_mLs", False)],
        "Parent_Diameter_D": [("log_mca_diameter_mm", False)],
        "MCA_Outflow_Division": [("mca_outflow_division", False)],
        "Temporal_Scheme": [("temporal_scheme_lbl", True)],
        "Outflow_BC": [("outflow_bc_lbl", True)],
        "Blood_Rheology": [("rheology_lbl", True)],
        "Combined_Experience": [("exp_combined", False)],
    }
    gnames = list(groups8.keys())
    k = len(gnames)
    shap_rows = []
    for tgt in all_targets:
        sub = df_qc[req_cols + [tgt]].dropna().copy()
        cache = {}
        for r in range(k + 1):
            for comb in itertools.combinations(gnames, r):
                sp = [s for g in comb for s in groups8[g]]
                cache[comb] = 0.0 if not sp else fit_reml_full(sub, tgt, sp, compute_satt=False)["r2_marginal_pct"]
        full_m = fit_reml_full(sub, tgt, [s for g in gnames for s in groups8[g]])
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
            pct = shap[g]
            shap_rows.append({
                "target": tgt,
                "component": g,
                "pct_of_total_var": pct,
                "abs_var": pct / 100.0 * full_m["var_tot"],
                "var_tot_full": full_m["var_tot"],
            })
        shap_rows.append({
            "target": tgt,
            "component": "Between_Submission_Random_Effect",
            "pct_of_total_var": full_m["team_icc_pct"],
            "abs_var": full_m["var_team"],
            "var_tot_full": full_m["var_tot"],
        })
        shap_rows.append({
            "target": tgt,
            "component": "Within_Submission_Residual",
            "pct_of_total_var": full_m["resid_pct"],
            "abs_var": full_m["var_resid"],
            "var_tot_full": full_m["var_tot"],
        })

    shap_df = pd.DataFrame(shap_rows)
    shap_df.to_csv(OUT_DIR / "revised_stage2_individual_shapley.csv", index=False)

    print("=== Stage 1 VC Summary (Full n=139 vs QC n=134 vs Replaced n=139 vs BaseTeam m=25) ===")
    print(s1_df[["cohort", "target", "n_obs", "n_clusters", "var_tot", "var_case", "var_lab", "var_resid", "case_pct", "lab_icc_pct"]].round(3).to_string(index=False))

    print("\n=== Stage 2 Unified 8-Factor REML-Shapley Budget (QC n=125) [% Share] ===")
    piv_pct = shap_df.pivot(index="component", columns="target", values="pct_of_total_var").loc[
        gnames + ["Between_Submission_Random_Effect", "Within_Submission_Residual"]
    ]
    print(piv_pct.round(2).to_string())
    print("Col sums (%):", piv_pct.sum().round(4).to_dict())

    print("\n=== Stage 2 Unified 8-Factor REML-Shapley Budget [Absolute Variance] ===")
    piv_abs = shap_df.pivot(index="component", columns="target", values="abs_var").loc[
        gnames + ["Between_Submission_Random_Effect", "Within_Submission_Residual"]
    ]
    print(piv_abs.round(4).to_string())

    print("\n=== Stage 2 Holm-Adjusted Predictors (QC n=125, p_Holm_42 < 0.10 or p_F < 0.05) ===")
    t_qc = s2_test_df[(s2_test_df["cohort"] == "QC_Drop34_n125") & (s2_test_df["term"] != "case_id") & (s2_test_df["p_F"] < 0.10)]
    print(t_qc[["target", "term", "df_num", "satt_df_den", "reml_wald_F", "p_F", "p_Holm_within7", "p_Holm_42"]].round(4).to_string(index=False))

    print("\n=== Sensitivity Summary ===")
    print(pd.DataFrame(sens_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
