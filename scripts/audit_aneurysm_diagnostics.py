"""Audit diagnostics: QC-screened individual factor LRTs, base-team clustering sensitivity,
and residual normality checks for the 2015 Aneurysm CFD Challenge.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_aneurysm_2015_lmm import build_design_matrix, fit_lmm

df = pd.read_csv(ROOT / "data" / "aneurysm_cfd_2015" / "aneurysm_2015_tidy.csv")
for c in ["sac_awss_Pa", "sac_awss_norm", "sac_mwss_Pa", "sac_mwss_norm", "mca_diameter_mm"]:
    df[f"log_{c}"] = np.log(df[c].where(df[c] > 0))

df_qc = df[df["team_id"].astype(str) != "34"].copy()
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
all_specs = [(c, ic) for c, ic, _ in factors]
pred_cols = ["team_id"] + [c for c, _, _ in factors]

print("=== QC-Screened Individual Factor LRTs (n=125, 26 teams) ===")
for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_norm"]:
    sub = df_qc[pred_cols + [tgt]].dropna().copy()
    full_ml = fit_lmm(sub, tgt, all_specs, method="ML")
    print(f"\n[{tgt}]")
    for col, is_cat, dom in factors:
        red = fit_lmm(sub, tgt, [(c, ic) for c, ic, _ in factors if c != col], method="ML")
        df_d = full_ml["p"] - red["p"]
        lr = max(0.0, 2.0 * (full_ml["loglik"] - red["loglik"]))
        p = float(stats.chi2.sf(lr, df_d)) if df_d > 0 else np.nan
        if p < 0.10:
            print(f"  {dom:22s} | {col:22s} | df={df_d:2d} | chi2={lr:7.3f} | p={p:.4f}")

print("\n=== Base-Team Clustering Sensitivity (19a/19b->19, 35a/35b->35) ===")
df_qc["base_team"] = df_qc["team_id"].astype(str).str.replace(r"[ab]$", "", regex=True)
for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm"]:
    sub = df_qc[pred_cols + ["base_team", tgt]].dropna().copy()
    sub_bt = sub.copy()
    sub_bt["team_id"] = sub_bt["base_team"]
    res = fit_lmm(sub_bt, tgt, all_specs, method="REML")
    print(f"  {tgt}: n_base={res['n_teams']}, var_tot={res['var_tot']:.3f}, R2_marg={res['r2_marginal_pct']:.2f}%, ICC={res['team_icc_pct']:.2f}%")

print("\n=== OLS Residual Normality (Shapiro-Wilk) on QC-Screened Cohort ===")
for tgt in ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm"]:
    sub = df_qc[pred_cols + [tgt]].dropna().copy()
    X = build_design_matrix(sub, all_specs)
    y = sub[tgt].to_numpy(dtype=float)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    w, p = stats.shapiro(resid)
    print(f"  {tgt}: Shapiro-Wilk W={w:.4f}, p={p:.4f}, skew={stats.skew(resid):.3f}")
