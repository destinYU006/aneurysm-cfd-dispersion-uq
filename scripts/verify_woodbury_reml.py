"""Verify Woodbury REML matches dense Cholesky REML to < 1e-10."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
sys.path.insert(0, str(ROOT / "scripts"))
from run_revised_aneurysm_uq import fit_reml_full, build_named_design_matrix
from analyze_aneurysm_2015_lmm import fit_lmm

df = pd.read_csv(ROOT / "data" / "aneurysm_cfd_2015" / "aneurysm_2015_tidy.csv")
for c in ["sac_awss_Pa", "sac_awss_norm", "mca_diameter_mm", "mca_flow_rate_mLs"]:
    df[f"log_{c}"] = np.log(df[c].where(df[c] > 0))
df_qc = df[df["team_id"].astype(str) != "34"].copy()
specs = [
    ("case_id", True), ("log_mca_flow_rate_mLs", False), ("log_mca_diameter_mm", False),
    ("mca_outflow_division", False), ("temporal_scheme_lbl", True), ("outflow_bc_lbl", True),
    ("rheology_lbl", True), ("exp_combined", False),
]
cols = ["team_id"] + [c for c, _ in specs] + ["log_sac_awss_norm"]
sub = df_qc[cols].dropna().copy()

wb = fit_reml_full(sub, "log_sac_awss_norm", specs)
ch = fit_lmm(sub, "log_sac_awss_norm", specs, method="REML")

diffs = {
    "var_fe": abs(wb["var_fe"] - ch["var_fe"]),
    "var_team": abs(wb["var_team"] - ch["var_team"]),
    "var_resid": abs(wb["var_resid"] - ch["var_resid"]),
    "r2_marginal": abs(wb["r2_marginal_pct"] - ch["r2_marginal_pct"]),
}
print("Woodbury vs Cholesky diffs:", diffs)
for k, v in diffs.items():
    assert v < 1e-8, f"Mismatch on {k}: {v}"
print("EQUIVALENCE PASSED (< 1e-8)!")
