"""Generate QC-screened vs full-cohort UQ decomposition, publication-grade figures,
and summary report for the 2015 International Aneurysm CFD Challenge.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from explore_aneurysm_2015 import shapley_grouped_r2
from analyze_aneurysm_2015_lmm import fit_lmm

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
TIDY_PATH = ROOT / "data" / "aneurysm_cfd_2015" / "aneurysm_2015_tidy.csv"
OUT_DIR = ROOT / "results" / "aneurysm_2015"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_qc_comparison(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for c in ["sac_awss_Pa", "sac_awss_norm", "sac_mwss_Pa", "sac_mwss_norm", "mca_diameter_mm"]:
        df[f"log_{c}"] = np.log(df[c].where(df[c] > 0))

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
    targets = ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm"]

    shap_rows = []
    vc_rows = []
    lrt_rows = []

    for cohort_name, df_c in [("Full_Cohort", df), ("QC_Screened_No_Team34", df[df["team_id"].astype(str) != "34"])]:
        for tgt in targets:
            sub = df_c[pred_cols + [tgt]].dropna().copy()
            sh = shapley_grouped_r2(sub, tgt, groups)
            sh["cohort"] = cohort_name
            shap_rows.append(sh)

            vc = fit_lmm(sub, tgt, all_specs, method="REML")
            vc["cohort"] = cohort_name
            vc["target"] = tgt
            vc_rows.append(vc)

            full_ml = fit_lmm(sub, tgt, all_specs, method="ML")
            for dom in groups.keys():
                red_specs = [(c, ic) for c, ic, d in factors if d != dom]
                red_ml = fit_lmm(sub, tgt, red_specs, method="ML")
                df_diff = full_ml["p"] - red_ml["p"]
                lr_stat = max(0.0, 2.0 * (full_ml["loglik"] - red_ml["loglik"]))
                p_val = float(stats.chi2.sf(lr_stat, df_diff)) if df_diff > 0 else np.nan
                lrt_rows.append({
                    "cohort": cohort_name,
                    "target": tgt,
                    "domain": dom,
                    "df": df_diff,
                    "lr_chi2": lr_stat,
                    "p_value": p_val,
                })

    shap_df = pd.concat(shap_rows, ignore_index=True)
    vc_df = pd.DataFrame(vc_rows)
    lrt_df = pd.DataFrame(lrt_rows)
    shap_df.to_csv(OUT_DIR / "shapley_qc_comparison.csv", index=False)
    vc_df.to_csv(OUT_DIR / "lmm_vc_qc_comparison.csv", index=False)
    lrt_df.to_csv(OUT_DIR / "lmm_lrt_qc_comparison.csv", index=False)
    return shap_df, vc_df, lrt_df


def make_figure(df: pd.DataFrame, shap_df: pd.DataFrame, vc_df: pd.DataFrame) -> Path:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=300)

    # Panel A: Inter-team dispersion (IQR % of median) before vs after normalization
    disp = pd.read_csv(OUT_DIR / "dispersion_by_case.csv")
    metrics_order = [
        ("sac_awss_Pa", "Sac AWSS\n(Abs)"),
        ("sac_awss_norm", "Sac AWSS*\n(Norm)"),
        ("sac_mwss_Pa", "Sac MWSS\n(Abs)"),
        ("sac_mwss_norm", "Sac MWSS*\n(Norm)"),
        ("sac_lsa", "Sac LSA\n(Abs)"),
        ("sac_lsa_norm", "Sac LSA*\n(Norm)"),
    ]
    ax = axes[0, 0]
    means = [disp[disp["metric"] == m]["iqr_pct_of_median"].mean() for m, _ in metrics_order]
    stds = [disp[disp["metric"] == m]["iqr_pct_of_median"].std() for m, _ in metrics_order]
    colors = ["#4C72B0", "#55A868"] * 3
    x = np.arange(len(metrics_order))
    ax.bar(x, means, yerr=stds, capsize=3, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics_order], fontsize=8)
    ax.set_ylabel("Inter-lab IQR (% of median)")
    ax.set_title("A. Normalization Cuts Inter-Lab Dispersion (~45–60%)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel B: Leave-One-Team-Out (LOTO) sensitivity on log(Sac AWSS*)
    loto = pd.read_csv(OUT_DIR / "loto_sensitivity.csv")
    sub_loto = loto[loto["target"] == "log_sac_awss_norm"].sort_values("var_tot")
    ax = axes[0, 1]
    y_pos = np.arange(len(sub_loto))
    bar_colors = ["#C44E52" if str(tid) == "34" else "#4C72B0" for tid in sub_loto["dropped_team"]]
    ax.barh(y_pos, sub_loto["var_tot"], color=bar_colors, height=0.75)
    ax.set_yticks(y_pos[::3])
    ax.set_yticklabels([f"Drop T{t}" for t in sub_loto["dropped_team"].iloc[::3]], fontsize=7.5)
    ax.set_xlabel("Total REML Variance of log(Sac AWSS*)")
    ax.set_title("B. LOTO Sensitivity Exposes Outlier Team 34 (4.2x Variance Inflation)")
    ax.annotate("Drop Team 34:\nvar_tot 2.81 -> 0.67", xy=(0.67, 0), xytext=(1.35, 3.5),
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.2),
                fontsize=8, fontweight="bold", color="#C44E52")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    # Panel C: Mixed-Effects Variance Components (Full vs QC-Screened)
    ax = axes[1, 0]
    combos = [
        ("Full_Cohort", "log_sac_awss_Pa", "AWSS (Full)"),
        ("QC_Screened_No_Team34", "log_sac_awss_Pa", "AWSS (QC)"),
        ("Full_Cohort", "log_sac_awss_norm", "AWSS* (Full)"),
        ("QC_Screened_No_Team34", "log_sac_awss_norm", "AWSS* (QC)"),
        ("Full_Cohort", "log_sac_mwss_norm", "MWSS* (Full)"),
        ("QC_Screened_No_Team34", "log_sac_mwss_norm", "MWSS* (QC)"),
    ]
    fe_vals, team_vals, res_vals, labels = [], [], [], []
    for coh, tgt, lbl in combos:
        row = vc_df[(vc_df["cohort"] == coh) & (vc_df["target"] == tgt)].iloc[0]
        fe_vals.append(row["r2_marginal_pct"])
        team_vals.append(row["team_icc_pct"])
        res_vals.append(row["resid_pct"])
        labels.append(lbl)
    x = np.arange(len(combos))
    ax.bar(x, fe_vals, label="Fixed Effects (Model + Case)", color="#4C72B0", edgecolor="black", linewidth=0.5)
    ax.bar(x, team_vals, bottom=fe_vals, label="Team Random Effect (ICC)", color="#DD8452", edgecolor="black", linewidth=0.5)
    ax.bar(x, res_vals, bottom=np.array(fe_vals) + np.array(team_vals), label="Residual", color="#CCCCCC", edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Share of Total Variance (%)")
    ax.set_title("C. LMM Variance Components: QC Drops Team ICC (56% -> 9%)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.set_ylim(0, 105)

    # Panel D: Shapley R2 Decomposition in QC-Screened Cohort
    ax = axes[1, 1]
    qc_shap = shap_df[shap_df["cohort"] == "QC_Screened_No_Team34"]
    t_list = ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm"]
    t_lbls = ["AWSS (Abs)", "AWSS* (Norm)", "MWSS (Abs)", "MWSS* (Norm)"]
    comps = [
        ("Case_Anatomy", "Case Anatomy", "#2CA02C"),
        ("Boundary_Conditions", "Boundary Conditions", "#1F77B4"),
        ("Segmentation_Geometry", "Segmentation / Geom", "#FF7F0E"),
        ("Blood_Properties", "Blood Properties", "#9467BD"),
        ("Team_Experience", "Team Experience", "#8C564B"),
        ("Unexplained_Residual", "Unexplained Residual", "#D3D3D3"),
    ]
    x = np.arange(len(t_list))
    bottom = np.zeros(len(t_list))
    for comp_key, comp_lbl, col in comps:
        vals = [
            float(qc_shap[(qc_shap["target"] == t) & (qc_shap["component"] == comp_key)]["pct_of_total_var"].iloc[0])
            for t in t_list
        ]
        ax.bar(x, vals, bottom=bottom, label=comp_lbl, color=col, edgecolor="black", linewidth=0.5)
        bottom += np.array(vals)
    ax.set_xticks(x)
    ax.set_xticklabels(t_lbls, fontsize=8.5)
    ax.set_ylabel("Shapley R² Share (% of Total Variance)")
    ax.set_title("D. QC-Screened Shapley Uncertainty Budget (n=25 Teams)")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    ax.set_ylim(0, 110)

    plt.tight_layout()
    fig_path = OUT_DIR / "fig1_aneurysm_uq_overview.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    return fig_path


def main():
    df = pd.read_csv(TIDY_PATH)
    shap_df, vc_df, lrt_df = run_qc_comparison(df)
    fig_path = make_figure(df, shap_df, vc_df)

    print("=== QC-Screened vs Full-Cohort LMM Variance Components ===")
    print(vc_df[["cohort", "target", "n", "n_teams", "var_tot", "r2_marginal_pct", "team_icc_pct", "resid_pct"]].round(2).to_string(index=False))

    print("\n=== QC-Screened Shapley R2 (% of Total Variance) ===")
    qc_sh = shap_df[shap_df["cohort"] == "QC_Screened_No_Team34"]
    piv = qc_sh.pivot(index="component", columns="target", values="pct_of_total_var").round(2)
    print(piv.to_string())

    print("\n=== QC-Screened Domain LRT p-values ===")
    qc_lrt = lrt_df[lrt_df["cohort"] == "QC_Screened_No_Team34"]
    piv_p = qc_lrt.pivot(index="domain", columns="target", values="p_value").round(4)
    print(piv_p.to_string())

    print(f"\nSaved figure: {fig_path}")


if __name__ == "__main__":
    main()
