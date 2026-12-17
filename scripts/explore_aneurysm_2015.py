"""Exploratory data extraction and variance decomposition for the 2015 International Aneurysm CFD Challenge."""

from pathlib import Path
import itertools
import math
import numpy as np
import pandas as pd
import openpyxl
from scipy import optimize, linalg as la

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
DATA_PATH = ROOT / "data" / "aneurysm_cfd_2015" / "rawdata.xlsx"
OUT_DIR = ROOT / "results" / "aneurysm_2015"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEAM_META_COLS = {
    1: "team_id",
    2: "exp_seg",
    3: "exp_cfd",
    4: "exp_combined",
    5: "rheology",
    6: "viscosity_cP",
    7: "density_code",
    8: "temporal_scheme",
    9: "inlet_location",
    10: "inflow_scaling",
    11: "inflow_bc",
    12: "outflow_bc",
}

CASE_METRICS = {
    "reported_inflow_mLs": range(13, 18),
    "reported_sac_awss_Pa": range(19, 24),
    "mca_diameter_mm": range(25, 30),
    "mca_flow_rate_mLs": range(31, 36),
    "mca_velocity_cms": range(37, 42),
    "mca_reynolds": range(43, 48),
    "mca_poiseuille_wss_Pa": range(49, 54),
    "mca_calc_wss_Pa": range(55, 60),
    "mca_wss_ratio": range(61, 66),
    "mca_outflow_division": range(67, 72),
    "sac_awss_Pa": range(73, 78),
    "sac_awss_norm": range(79, 84),
    "sac_mwss_Pa": range(85, 90),
    "sac_mwss_norm": range(91, 96),
    "sac_lsa": range(97, 102),
    "sac_lsa_norm": range(103, 108),
}

CODE_MAPS = {
    "exp_seg": {1: "Low", 2: "Med", 3: "High"},
    "exp_cfd": {0: "No_Exp", 1: "Low", 2: "Med", 3: "High"},
    "exp_combined": {0: "No_Exp", 1: "Low", 2: "Med", 3: "High"},
    "rheology": {1: "Newt", 2: "Non-Newt"},
    "density_code": {0: "1.05-1.06", 1: "Other"},
    "temporal_scheme": {1: "Stdy", 2: "Puls"},
    "inlet_location": {1: "MCA", 2: "ICA"},
    "inflow_scaling": {0: "Same_Flow", 1: "Same_Re", 2: "Same_Vel", 3: "Same_WSS", 4: "Other"},
    "inflow_bc": {0: "Plug", 1: "Pois", 2: "Womer", 3: "Other"},
    "outflow_bc": {0: "Zero_Pres", 1: "Cube_Law", 2: "Other"},
}


def load_tidy() -> pd.DataFrame:
    wb = openpyxl.load_workbook(DATA_PATH, data_only=True)
    ws = wb["Sheet1"]
    rows = []
    for r in range(3, 31):
        team_id = ws.cell(r, 1).value
        if team_id is None:
            continue
        meta = {name: ws.cell(r, col).value for col, name in TEAM_META_COLS.items()}
        for case_idx in range(1, 6):
            rec = dict(meta)
            rec["case_id"] = f"Case_{case_idx}"
            for metric_name, col_range in CASE_METRICS.items():
                col = list(col_range)[case_idx - 1]
                val = ws.cell(r, col).value
                rec[metric_name] = pd.to_numeric(val, errors="coerce") if val is not None else np.nan
            rows.append(rec)
    df = pd.DataFrame(rows)
    for col, mapping in CODE_MAPS.items():
        df[f"{col}_lbl"] = df[col].map(mapping).fillna("Missing")
    return df


def summarize_dispersion(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "sac_awss_Pa", "sac_awss_norm",
        "sac_mwss_Pa", "sac_mwss_norm",
        "sac_lsa", "sac_lsa_norm",
        "mca_diameter_mm", "mca_flow_rate_mLs", "mca_outflow_division",
    ]
    out = []
    for m in metrics:
        for case_id, g in df.groupby("case_id"):
            s = g[m].dropna()
            q25, med, q75 = np.percentile(s, [25, 50, 75]) if len(s) else (np.nan, np.nan, np.nan)
            iqr = q75 - q25
            out.append({
                "metric": m,
                "case_id": case_id,
                "n": len(s),
                "median": med,
                "iqr": iqr,
                "iqr_pct_of_median": (iqr / med * 100.0) if med and med != 0 else np.nan,
                "mean": s.mean(),
                "sd": s.std(ddof=1),
                "cv_pct": (s.std(ddof=1) / s.mean() * 100.0) if s.mean() and s.mean() != 0 else np.nan,
                "min": s.min(),
                "max": s.max(),
            })
    res = pd.DataFrame(out)
    return res


def build_design_matrix(df_sub: pd.DataFrame, col_specs: list[tuple[str, bool]]) -> np.ndarray:
    """Build design matrix X with intercept; col_specs is [(col, is_categorical)]."""
    parts = [np.ones((len(df_sub), 1))]
    for col, is_cat in col_specs:
        if is_cat:
            dummies = pd.get_dummies(df_sub[col].astype(str), drop_first=True, dtype=float)
            if dummies.shape[1] > 0:
                parts.append(dummies.to_numpy())
        else:
            parts.append(df_sub[[col]].to_numpy(dtype=float))
    return np.hstack(parts)


def ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def shapley_grouped_r2(df_sub: pd.DataFrame, target: str, groups: dict[str, list[tuple[str, bool]]]) -> pd.DataFrame:
    """Exact Shapley R^2 decomposition across grouped predictors."""
    group_names = list(groups.keys())
    k = len(group_names)
    y = df_sub[target].to_numpy(dtype=float)

    cache = {}
    for r in range(k + 1):
        for comb in itertools.combinations(group_names, r):
            specs = [spec for g in comb for spec in groups[g]]
            X = build_design_matrix(df_sub, specs)
            cache[comb] = ols_r2(y, X)

    shapley = {g: 0.0 for g in group_names}
    for g in group_names:
        others = [x for x in group_names if x != g]
        for r in range(len(others) + 1):
            for comb in itertools.combinations(others, r):
                comb_key = tuple(x for x in group_names if x in comb)
                comb_with_key = tuple(x for x in group_names if x in comb or x == g)
                weight = math.factorial(r) * math.factorial(k - r - 1) / math.factorial(k)
                shapley[g] += weight * (cache[comb_with_key] - cache[comb_key])

    full_r2 = cache[tuple(group_names)]
    rows = []
    for g in group_names:
        rows.append({
            "target": target,
            "component": g,
            "r2_contrib": shapley[g],
            "pct_of_total_var": shapley[g] * 100.0,
            "pct_of_explained_var": (shapley[g] / full_r2 * 100.0) if full_r2 > 0 else np.nan,
        })
    rows.append({
        "target": target,
        "component": "Unexplained_Residual",
        "r2_contrib": 1.0 - full_r2,
        "pct_of_total_var": (1.0 - full_r2) * 100.0,
        "pct_of_explained_var": np.nan,
    })
    return pd.DataFrame(rows)


def fit_mixed_vc(df_sub: pd.DataFrame, target: str, col_specs: list[tuple[str, bool]]) -> dict:
    """Exact REML random-intercept linear mixed model: y = X beta + Z u + eps."""
    y = df_sub[target].to_numpy(dtype=float)
    X = build_design_matrix(df_sub, col_specs)
    # Drop rank-deficient columns if any
    q, r_mat = np.linalg.qr(X)
    keep = np.abs(np.diag(r_mat)) > 1e-10
    X = X[:, keep]
    n, p = X.shape

    teams = df_sub["team_id"].astype("category").cat.codes.to_numpy()
    m = int(teams.max() + 1)
    Z = np.zeros((n, m))
    Z[np.arange(n), teams] = 1.0
    ZZt = Z @ Z.T
    I_n = np.eye(n)

    def neg_reml(log_ratio: float) -> float:
        lam = np.exp(log_ratio)  # var_team / var_resid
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
        return 0.5 * (logdet_V + float(logdet_X) + (n - p) * np.log(s2))

    res = optimize.minimize_scalar(neg_reml, bounds=(-12, 8), method="bounded")
    lam = float(np.exp(res.x))
    V = I_n + lam * ZZt
    L = np.linalg.cholesky(V)
    Vinv_X = la.cho_solve((L, True), X)
    Vinv_y = la.cho_solve((L, True), y)
    XtVinvX = X.T @ Vinv_X
    beta = np.linalg.solve(XtVinvX, X.T @ Vinv_y)
    r = y - X @ beta
    Vinv_r = la.cho_solve((L, True), r)
    var_resid = float(r.T @ Vinv_r) / (n - p)
    var_team = lam * var_resid
    var_fe = float(np.var(X @ beta, ddof=1))
    var_tot = var_fe + var_team + var_resid
    return {
        "target": target,
        "n_obs": n,
        "n_teams": df_sub["team_id"].nunique(),
        "var_fixed": var_fe,
        "var_team_re": var_team,
        "var_resid": var_resid,
        "r2_marginal_pct": var_fe / var_tot * 100.0,
        "team_icc_pct": var_team / var_tot * 100.0,
        "resid_pct": var_resid / var_tot * 100.0,
        "r2_conditional_pct": (var_fe + var_team) / var_tot * 100.0,
    }


def main():
    df = load_tidy()
    tidy_path = ROOT / "data" / "aneurysm_cfd_2015" / "aneurysm_2015_tidy.csv"
    df.to_csv(tidy_path, index=False)
    print(f"Saved tidy dataset: {tidy_path} ({len(df)} rows, {df['team_id'].nunique()} teams)")

    print("\n=== Factor Distributions (Team-level, n=28) ===")
    teams = df.drop_duplicates("team_id")
    for col in ["exp_seg_lbl", "exp_cfd_lbl", "rheology_lbl", "temporal_scheme_lbl",
                "inlet_location_lbl", "inflow_scaling_lbl", "inflow_bc_lbl", "outflow_bc_lbl"]:
        print(f"  {col}: {teams[col].value_counts().to_dict()}")

    disp = summarize_dispersion(df)
    disp.to_csv(OUT_DIR / "dispersion_by_case.csv", index=False)
    print("\n=== Mean across 5 Cases: IQR (% of median) & CV (%) ===")
    disp_summary = disp.groupby("metric")[["n", "iqr_pct_of_median", "cv_pct"]].mean().round(2)
    print(disp_summary)

    # Prepare modeling subset for log(WSS) and LSA
    df_mod = df.copy()
    for c in ["sac_awss_Pa", "sac_awss_norm", "sac_mwss_Pa", "sac_mwss_norm", "mca_diameter_mm"]:
        df_mod[f"log_{c}"] = np.log(df_mod[c].where(df_mod[c] > 0))
    df_mod["log_mca_flow"] = np.log(df_mod["mca_flow_rate_mLs"].where(df_mod["mca_flow_rate_mLs"] > 0))

    groups = {
        "Case_Anatomy": [("case_id", True)],
        "Boundary_Conditions": [
            ("temporal_scheme_lbl", True), ("inlet_location_lbl", True),
            ("inflow_scaling_lbl", True), ("inflow_bc_lbl", True), ("outflow_bc_lbl", True)
        ],
        "Segmentation_Geometry": [("log_mca_diameter_mm", False), ("mca_outflow_division", False)],
        "Blood_Properties": [("rheology_lbl", True), ("viscosity_cP", False)],
        "Team_Experience": [("exp_seg_lbl", True), ("exp_cfd_lbl", True)],
    }

    # Check complete cases for all predictors
    all_pred_cols = [
        "case_id", "team_id", "temporal_scheme_lbl", "inlet_location_lbl",
        "inflow_scaling_lbl", "inflow_bc_lbl", "outflow_bc_lbl",
        "log_mca_diameter_mm", "mca_outflow_division", "rheology_lbl",
        "viscosity_cP", "exp_seg_lbl", "exp_cfd_lbl"
    ]

    targets = ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm", "sac_lsa", "sac_lsa_norm"]
    shap_all = []
    vc_all = []
    fixed_specs = [spec for terms in groups.values() for spec in terms]

    for tgt in targets:
        sub = df_mod[all_pred_cols + [tgt]].dropna()
        print(f"\n--- Target: {tgt} (complete obs = {len(sub)}, teams = {sub['team_id'].nunique()}) ---")
        sh = shapley_grouped_r2(sub, tgt, groups)
        shap_all.append(sh)
        print(sh.to_string(index=False))
        vc = fit_mixed_vc(sub, tgt, fixed_specs)
        vc_all.append(vc)

    pd.concat(shap_all, ignore_index=True).to_csv(OUT_DIR / "shapley_r2_decomposition.csv", index=False)
    vc_df = pd.DataFrame(vc_all)
    vc_df.to_csv(OUT_DIR / "mixed_effects_variance_components.csv", index=False)
    print("\n=== Mixed-Effects Variance Components Summary ===")
    print(vc_df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
