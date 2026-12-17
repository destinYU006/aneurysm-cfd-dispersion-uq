"""Rigorous LMM likelihood-ratio tests, GUM uncertainty budget, and LOTO sensitivity
for the 2015 International Aneurysm CFD Challenge.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize, linalg as la, stats

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
TIDY_PATH = ROOT / "data" / "aneurysm_cfd_2015" / "aneurysm_2015_tidy.csv"
OUT_DIR = ROOT / "results" / "aneurysm_2015"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_design_matrix(df_sub: pd.DataFrame, col_specs: list[tuple[str, bool]]) -> np.ndarray:
    parts = [np.ones((len(df_sub), 1))]
    for col, is_cat in col_specs:
        if is_cat:
            dummies = pd.get_dummies(df_sub[col].astype(str), drop_first=True, dtype=float)
            if dummies.shape[1] > 0:
                parts.append(dummies.to_numpy())
        else:
            parts.append(df_sub[[col]].to_numpy(dtype=float))
    X = np.hstack(parts)
    # Drop rank-deficient columns deterministically
    q, r_mat = np.linalg.qr(X)
    keep = np.abs(np.diag(r_mat)) > 1e-10
    return X[:, keep]


def fit_lmm(df_sub: pd.DataFrame, target: str, col_specs: list[tuple[str, bool]], method: str = "ML") -> dict:
    """Fit random-intercept LMM: y = X beta + Z u + eps via ML or REML."""
    y = df_sub[target].to_numpy(dtype=float)
    X = build_design_matrix(df_sub, col_specs)
    n, p = X.shape

    teams = df_sub["team_id"].astype("category").cat.codes.to_numpy()
    m = int(teams.max() + 1)
    Z = np.zeros((n, m))
    Z[np.arange(n), teams] = 1.0
    ZZt = Z @ Z.T
    I_n = np.eye(n)

    def objective(log_ratio: float) -> float:
        lam = np.exp(log_ratio)
        V = I_n + lam * ZZt
        L = np.linalg.cholesky(V)
        Vinv_X = la.cho_solve((L, True), X)
        Vinv_y = la.cho_solve((L, True), y)
        XtVinvX = X.T @ Vinv_X
        beta = np.linalg.solve(XtVinvX, X.T @ Vinv_y)
        r = y - X @ beta
        Vinv_r = la.cho_solve((L, True), r)
        quad = float(r.T @ Vinv_r)
        logdet_V = 2.0 * float(np.sum(np.log(np.diag(L))))
        if method == "REML":
            s2 = quad / (n - p)
            _, logdet_X = np.linalg.slogdet(XtVinvX)
            return 0.5 * (logdet_V + float(logdet_X) + (n - p) * np.log(s2) + (n - p))
        else:
            s2 = quad / n
            return 0.5 * (logdet_V + n * np.log(s2) + n + n * np.log(2.0 * np.pi))

    res = optimize.minimize_scalar(objective, bounds=(-14, 10), method="bounded")
    lam = float(np.exp(res.x))
    V = I_n + lam * ZZt
    L = np.linalg.cholesky(V)
    Vinv_X = la.cho_solve((L, True), X)
    Vinv_y = la.cho_solve((L, True), y)
    XtVinvX = X.T @ Vinv_X
    beta = np.linalg.solve(XtVinvX, X.T @ Vinv_y)
    r = y - X @ beta
    Vinv_r = la.cho_solve((L, True), r)
    quad = float(r.T @ Vinv_r)
    denom = (n - p) if method == "REML" else n
    var_resid = quad / denom
    var_team = lam * var_resid
    var_fe = float(np.var(X @ beta, ddof=1))
    var_tot = var_fe + var_team + var_resid
    loglik = -float(res.fun)
    return {
        "n": n,
        "p": p,
        "n_teams": m,
        "loglik": loglik,
        "var_fe": var_fe,
        "var_team": var_team,
        "var_resid": var_resid,
        "var_tot": var_tot,
        "r2_marginal_pct": var_fe / var_tot * 100.0,
        "team_icc_pct": var_team / var_tot * 100.0,
        "resid_pct": var_resid / var_tot * 100.0,
        "r2_conditional_pct": (var_fe + var_team) / var_tot * 100.0,
    }


def main():
    df = pd.read_csv(TIDY_PATH)
    for c in ["sac_awss_Pa", "sac_awss_norm", "sac_mwss_Pa", "sac_mwss_norm", "mca_diameter_mm"]:
        df[f"log_{c}"] = np.log(df[c].where(df[c] > 0))

    factors = [
        ("case_id", True, "Case_Anatomy"),
        ("temporal_scheme_lbl", True, "Boundary_Conditions"),
        ("inlet_location_lbl", True, "Boundary_Conditions"),
        ("inflow_scaling_lbl", True, "Boundary_Conditions"),
        ("inflow_bc_lbl", True, "Boundary_Conditions"),
        ("outflow_bc_lbl", True, "Boundary_Conditions"),
        ("log_mca_diameter_mm", False, "Segmentation_Geometry"),
        ("mca_outflow_division", False, "Segmentation_Geometry"),
        ("rheology_lbl", True, "Blood_Properties"),
        ("viscosity_cP", False, "Blood_Properties"),
        ("exp_seg_lbl", True, "Team_Experience"),
        ("exp_cfd_lbl", True, "Team_Experience"),
    ]
    all_specs = [(col, is_cat) for col, is_cat, _ in factors]
    pred_cols = ["team_id"] + [col for col, _, _ in factors]

    targets = ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm", "sac_lsa", "sac_lsa_norm"]

    lrt_rows = []
    gum_rows = []

    for tgt in targets:
        sub = df[pred_cols + [tgt]].dropna().copy()
        full_ml = fit_lmm(sub, tgt, all_specs, method="ML")
        full_reml = fit_lmm(sub, tgt, all_specs, method="REML")

        # 1. Individual factor LRTs (drop-one from full ML model)
        for col, is_cat, domain in factors:
            reduced_specs = [(c, ic) for c, ic, _ in factors if c != col]
            red_ml = fit_lmm(sub, tgt, reduced_specs, method="ML")
            df_diff = full_ml["p"] - red_ml["p"]
            lr_stat = max(0.0, 2.0 * (full_ml["loglik"] - red_ml["loglik"]))
            p_val = float(stats.chi2.sf(lr_stat, df_diff)) if df_diff > 0 else np.nan
            lrt_rows.append({
                "target": tgt,
                "level": "Factor",
                "domain": domain,
                "term": col,
                "df": df_diff,
                "lr_chi2": lr_stat,
                "p_value": p_val,
                "delta_var_fe": full_ml["var_fe"] - red_ml["var_fe"],
            })

        # 2. Domain-level LRTs & sequential/drop-one GUM variance budget
        domains = ["Case_Anatomy", "Boundary_Conditions", "Segmentation_Geometry", "Blood_Properties", "Team_Experience"]
        for dom in domains:
            reduced_specs = [(c, ic) for c, ic, d in factors if d != dom]
            red_ml = fit_lmm(sub, tgt, reduced_specs, method="ML")
            df_diff = full_ml["p"] - red_ml["p"]
            lr_stat = max(0.0, 2.0 * (full_ml["loglik"] - red_ml["loglik"]))
            p_val = float(stats.chi2.sf(lr_stat, df_diff)) if df_diff > 0 else np.nan
            lrt_rows.append({
                "target": tgt,
                "level": "Domain",
                "domain": dom,
                "term": dom,
                "df": df_diff,
                "lr_chi2": lr_stat,
                "p_value": p_val,
                "delta_var_fe": full_ml["var_fe"] - red_ml["var_fe"],
            })

        # GUM budget summary (REML variance components + geometric CV for log targets)
        is_log = tgt.startswith("log_")
        u_c = np.sqrt(full_reml["var_tot"])
        # Within-case (inter-lab) total variance = var_tot - var_case_only
        # Approximate within-case variance by fitting case-only model vs full
        case_only_reml = fit_lmm(sub, tgt, [("case_id", True)], method="REML")
        var_interlab = case_only_reml["var_team"] + case_only_reml["var_resid"]
        u_interlab = np.sqrt(var_interlab)
        gum_rows.append({
            "target": tgt,
            "n_obs": full_reml["n"],
            "n_teams": full_reml["n_teams"],
            "var_tot": full_reml["var_tot"],
            "var_interlab_within_case": var_interlab,
            "u_interlab": u_interlab,
            "geom_cv_interlab_pct": (np.sqrt(np.exp(var_interlab) - 1.0) * 100.0) if is_log else np.nan,
            "r2_marginal_pct": full_reml["r2_marginal_pct"],
            "team_icc_pct": full_reml["team_icc_pct"],
            "resid_pct": full_reml["resid_pct"],
            "r2_conditional_pct": full_reml["r2_conditional_pct"],
        })

    lrt_df = pd.DataFrame(lrt_rows)
    lrt_df.to_csv(OUT_DIR / "lmm_likelihood_ratio_tests.csv", index=False)
    gum_df = pd.DataFrame(gum_rows)
    gum_df.to_csv(OUT_DIR / "gum_uncertainty_budget_summary.csv", index=False)

    print("=== Domain-Level LRTs in Mixed-Effects Model (ML) ===")
    dom_view = lrt_df[lrt_df["level"] == "Domain"].copy()
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_norm", "sac_lsa_norm"]:
        print(f"\n[{tgt}]")
        print(dom_view[dom_view["target"] == tgt][["term", "df", "lr_chi2", "p_value"]].round(4).to_string(index=False))

    print("\n=== Significant Individual Factors (p < 0.10) ===")
    fac_view = lrt_df[(lrt_df["level"] == "Factor") & (lrt_df["p_value"] < 0.10)]
    print(fac_view[["target", "domain", "term", "df", "lr_chi2", "p_value"]].round(4).to_string(index=False))

    print("\n=== GUM Uncertainty Budget Summary (REML) ===")
    print(gum_df.round(3).to_string(index=False))

    # 3. Leave-One-Team-Out (LOTO) Sensitivity for log_sac_awss_Pa & log_sac_awss_norm
    loto_rows = []
    for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm"]:
        sub = df[pred_cols + [tgt]].dropna().copy()
        for tid in sorted(sub["team_id"].unique()):
            sub_drop = sub[sub["team_id"] != tid]
            res = fit_lmm(sub_drop, tgt, all_specs, method="REML")
            loto_rows.append({
                "target": tgt,
                "dropped_team": tid,
                "var_tot": res["var_tot"],
                "r2_marginal_pct": res["r2_marginal_pct"],
                "team_icc_pct": res["team_icc_pct"],
                "resid_pct": res["resid_pct"],
            })
    loto_df = pd.DataFrame(loto_rows)
    loto_df.to_csv(OUT_DIR / "loto_sensitivity.csv", index=False)
    print("\n=== Leave-One-Team-Out (LOTO) Range ===")
    print(loto_df.groupby("target")[["var_tot", "r2_marginal_pct", "team_icc_pct", "resid_pct"]].agg(["min", "median", "max"]).round(2))


if __name__ == "__main__":
    main()
