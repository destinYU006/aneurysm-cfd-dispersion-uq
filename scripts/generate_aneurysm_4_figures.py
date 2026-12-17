"""Generate 4 separate 300-dpi publication figures synchronized with final_*.csv (B=1000)
and log-scale boxplot whiskers for Figure 1A/B.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
sys.path.insert(0, str(ROOT / "scripts"))
from run_revised_aneurysm_uq import fit_reml_full


def save_cvet_fig(fig, stem: str) -> Path:
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=600, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    with Image.open(png_path) as im:
        im.convert("RGB").save(png_path, dpi=(600, 600))
    return png_path

TIDY_PATH = ROOT / "data" / "aneurysm_cfd_2015" / "aneurysm_2015_tidy.csv"
OUT_DIR = ROOT / "results" / "aneurysm_2015"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


def sv_logit(y: np.ndarray) -> np.ndarray:
    n = len(y)
    y_adj = (y * (n - 1) + 0.5) / n
    return np.log(y_adj / (1.0 - y_adj))


def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_sac_awss_Pa"] = np.log(df["sac_awss_Pa"])
    df["log_sac_awss_norm"] = np.log(df["sac_awss_norm"])
    df["log_sac_mwss_Pa"] = np.log(df["sac_mwss_Pa"])
    df["log_sac_mwss_norm"] = np.log(df["sac_mwss_norm"])
    df["logit_sac_lsa"] = sv_logit(df["sac_lsa"].to_numpy(dtype=float))
    df["logit_sac_lsa_norm"] = sv_logit(df["sac_lsa_norm"].to_numpy(dtype=float))
    df["log_mca_calc_wss_Pa"] = np.log(df["mca_calc_wss_Pa"])
    df["log_mca_flow_rate_mLs"] = np.log(df["mca_flow_rate_mLs"])
    df["log_mca_diameter_mm"] = np.log(df["mca_diameter_mm"])
    return df


def make_figure_1(df: pd.DataFrame) -> Path:
    """Figure 1: Case-by-case dispersion with log10-scale 1.5xIQR whiskers in Panels A & B."""
    df_qc = df[df["team_id"].astype(str) != "34"]
    df_s34 = df[df["team_id"].astype(str) == "34"]
    cases = [f"Case_{i}" for i in range(1, 6)]
    n_labels = [
        f"C{i}\n(n={int(df_qc[df_qc['case_id'] == c]['sac_awss_Pa'].notna().sum())})"
        for i, c in enumerate(cases, 1)
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7), dpi=300)
    pairs = [
        ("sac_awss_Pa", "sac_awss_norm", "Sac AWSS (Pa) vs. AWSS* (--)", "A. Sac-AWSS (QC Semi-IQR: ±49.2% -> ±21.7%)"),
        ("sac_mwss_Pa", "sac_mwss_norm", "Sac MWSS (Pa) vs. MWSS* (--)", "B. Sac-Maximum WSS (QC + S34)"),
        ("sac_lsa", "sac_lsa_norm", "Sac LSA (--) vs. LSA* (--)", "C. Low Shear Area (QC + S34)"),
    ]
    for idx, (ax, (abs_col, norm_col, ylabel, title)) in enumerate(zip(axes, pairs)):
        pos_abs = np.arange(len(cases)) * 2.5
        pos_norm = pos_abs + 0.9
        raw_abs = [df_qc[df_qc["case_id"] == c][abs_col].dropna().to_numpy() for c in cases]
        raw_norm = [df_qc[df_qc["case_id"] == c][norm_col].dropna().to_numpy() for c in cases]
        s34_abs = [float(df_s34[df_s34["case_id"] == c][abs_col].iloc[0]) for c in cases]
        s34_norm = [float(df_s34[df_s34["case_id"] == c][norm_col].iloc[0]) for c in cases]

        if abs_col != "sac_lsa":
            # Compute boxplots & 1.5*IQR whiskers strictly on log10 scale
            data_abs = [np.log10(arr) for arr in raw_abs]
            data_norm = [np.log10(arr) for arr in raw_norm]
            s34_abs_p = np.log10(s34_abs)
            s34_norm_p = np.log10(s34_norm)
        else:
            data_abs = raw_abs
            data_norm = raw_norm
            s34_abs_p = s34_abs
            s34_norm_p = s34_norm

        bp1 = ax.boxplot(
            data_abs, positions=pos_abs, widths=0.7, patch_artist=True, whis=1.5,
            boxprops=dict(facecolor="#4C72B0", alpha=0.78),
            medianprops=dict(color="black", linewidth=1.2),
            flierprops=dict(marker="o", markersize=3.2, alpha=0.6),
        )
        bp2 = ax.boxplot(
            data_norm, positions=pos_norm, widths=0.7, patch_artist=True, whis=1.5,
            boxprops=dict(facecolor="#55A868", alpha=0.78),
            medianprops=dict(color="black", linewidth=1.2),
            flierprops=dict(marker="o", markersize=3.2, alpha=0.6),
        )
        sc1 = ax.scatter(
            pos_abs, s34_abs_p, marker="D", s=26, facecolor="none", edgecolor="#C44E52",
            linewidth=1.3, zorder=5, label="Sub. 34",
        )
        ax.scatter(
            pos_norm, s34_norm_p, marker="D", s=26, facecolor="none", edgecolor="#C44E52",
            linewidth=1.3, zorder=5,
        )

        if abs_col != "sac_lsa":
            for pn, arr in zip(pos_norm, raw_norm):
                med = np.median(arr)
                ax.fill_between(
                    [pn - 0.42, pn + 0.42],
                    np.log10(0.7 * med),
                    np.log10(1.3 * med),
                    color="#55A868", alpha=0.18, zorder=1,
                )

        ax.set_xticks((pos_abs + pos_norm) / 2)
        ax.set_xticklabels(n_labels, fontsize=7.5)
        ax.set_xlabel("MCA Aneurysm Case")
        ax.set_ylabel(ylabel)
        tag = ["a", "b", "c"][idx]
        ax.text(-0.10, 1.03, tag, transform=ax.transAxes, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        if idx == 0:
            ax.set_ylim(-3.65, 2.38)
            yticks = [-3, -2, -1, 0, 1, 2]
            ax.set_yticks(yticks)
            ax.set_yticklabels([f"$10^{{{y}}}$" for y in yticks])
            ax2 = ax.twinx()
            ax2.set_ylim(ax.get_ylim())
            ax2.set_yticks([])
            ax2.set_ylabel("AWSS* Ratio [-]", fontsize=7.5)
            band_patch = Patch(facecolor="#55A868", alpha=0.18, label="±30% Band")
            ax.legend(
                [bp1["boxes"][0], bp2["boxes"][0], band_patch, sc1],
                ["Absolute (Drop34)", "Normalized* (Drop34)", "±30% Band", "Sub. 34"],
                fontsize=6.9, loc="upper right", ncol=2,
            )
        elif idx == 1:
            ax.set_ylim(-0.65, 3.35)
            yticks = [0, 1, 2, 3]
            ax.set_yticks(yticks)
            ax.set_yticklabels([f"$10^{{{y}}}$" for y in yticks])
            ax2 = ax.twinx()
            ax2.set_ylim(ax.get_ylim())
            ax2.set_yticks([])
            ax2.set_ylabel("MWSS* Ratio [-]", fontsize=7.5)
            band_patch = Patch(facecolor="#55A868", alpha=0.18, label="±30% Band")
            ax.legend(
                [bp1["boxes"][0], bp2["boxes"][0], band_patch, sc1],
                ["Absolute (Drop34)", "Normalized* (Drop34)", "±30% Band", "Sub. 34"],
                fontsize=6.9, loc="upper right", ncol=2,
            )
        elif idx == 2:
            ax.set_ylim(-0.05, 1.34)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.legend(
                [bp1["boxes"][0], bp2["boxes"][0], sc1],
                ["Absolute (Drop34)", "Normalized* (Drop34)", "Sub. 34"],
                fontsize=6.9, loc="upper right",
            )
            ax.text(
                0.03, 0.855,
                "Drop34 mean raw IQR:\n0.118 (LSA) | 0.153 (LSA*)",
                transform=ax.transAxes,
                fontsize=6.9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#999999", alpha=0.92),
            )

    plt.tight_layout()
    return save_cvet_fig(fig, "Figure_1")


def make_figure_2(df: pd.DataFrame) -> Path:
    """Figure 2: Multi-metric LOTO influence (all 6 endpoints) & Submission 34 diagnostic."""
    loto = pd.read_csv(OUT_DIR / "revised_loto_all_metrics.csv")

    df_s1 = df.dropna(subset=["sac_awss_Pa"]).copy()
    df_s2 = df.dropna(subset=["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]).copy()
    mech_specs = [
        ("case_id", True), ("log_mca_flow_rate_mLs", False), ("log_mca_diameter_mm", False),
        ("mca_outflow_division", False), ("temporal_scheme_lbl", True), ("outflow_bc_lbl", True),
        ("rheology_lbl", True), ("exp_combined", False),
    ]
    extra_rows = []
    for tgt in ["logit_sac_lsa", "logit_sac_lsa_norm"]:
        v1_full = fit_reml_full(df_s1, tgt, [("case_id", True)], compute_satt=False)["var_tot"]
        v2_full = fit_reml_full(df_s2, tgt, mech_specs, compute_satt=False)["var_tot"]
        for tid in sorted(df_s1["team_id"].astype(str).unique()):
            r1 = fit_reml_full(df_s1[df_s1["team_id"].astype(str) != tid], tgt, [("case_id", True)], compute_satt=False)["var_tot"] / v1_full
            sub2 = df_s2[df_s2["team_id"].astype(str) != tid]
            r2 = (fit_reml_full(sub2, tgt, mech_specs, compute_satt=False)["var_tot"] / v2_full) if tid in df_s2["team_id"].astype(str).values else 1.0
            extra_rows.append({"target": tgt, "dropped_submission": tid, "stage1_ratio": r1, "stage2_ratio": r2})
    loto_all = pd.concat([loto, pd.DataFrame(extra_rows)], ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.22, 1.0, 1.0]})

    ax = axes[0]
    metrics_info = [
        ("log_sac_awss_Pa", "AWSS (Abs)", 0.0),
        ("log_sac_awss_norm", "AWSS* (Norm)", 1.0),
        ("log_sac_mwss_Pa", "MWSS (Abs)", 2.0),
        ("log_sac_mwss_norm", "MWSS* (Norm)", 3.0),
        ("logit_sac_lsa", "logit(LSA)", 4.0),
        ("logit_sac_lsa_norm", "logit(LSA*)", 5.0),
    ]
    for tgt, lbl, y0 in metrics_info:
        sub_l = loto_all[loto_all["target"] == tgt]
        oth = sub_l[sub_l["dropped_submission"].astype(str) != "34"]
        s34 = sub_l[sub_l["dropped_submission"].astype(str) == "34"].iloc[0]
        ax.plot([oth["stage1_ratio"].min(), oth["stage1_ratio"].max()], [y0 - 0.15, y0 - 0.15], color="#4C72B0", lw=3.0, alpha=0.75)
        ax.scatter(oth["stage1_ratio"], np.full(len(oth), y0 - 0.15), color="#4C72B0", s=12, alpha=0.6, label="Non-S34 (Stage 1)" if y0 == 0 else None)
        ax.scatter([s34["stage1_ratio"]], [y0 - 0.15], color="#C44E52", marker="D", s=45, edgecolor="black", zorder=5, label="Drop S34 (Stage 1)" if y0 == 0 else None)

        ax.plot([oth["stage2_ratio"].min(), oth["stage2_ratio"].max()], [y0 + 0.15, y0 + 0.15], color="#55A868", lw=3.0, alpha=0.75)
        ax.scatter(oth["stage2_ratio"], np.full(len(oth), y0 + 0.15), color="#55A868", s=12, alpha=0.6, label="Non-S34 (Stage 2)" if y0 == 0 else None)
        ax.scatter([s34["stage2_ratio"]], [y0 + 0.15], color="#DD8452", marker="s", s=42, edgecolor="black", zorder=5, label="Drop S34 (Stage 2)" if y0 == 0 else None)

    ax.axvline(1.0, color="black", linestyle="--", lw=1.0)
    ax.set_yticks([m[2] for m in metrics_info])
    ax.set_yticklabels([m[1] for m in metrics_info], fontsize=8.2)
    ax.set_xlabel("Leave-One-Submission-Out Variance Ratio (var_tot,-i / var_tot,full)")
    ax.text(-0.10, 1.03, "a", transform=ax.transAxes, fontsize=11, fontweight="bold")
    ax.set_xlim(0.24, 1.15)
    ax.set_ylim(-1.45, 5.55)
    ax.legend(fontsize=6.7, loc="lower left", ncol=2)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    ax = axes[1]
    other = df[df["team_id"].astype(str) != "34"].dropna(subset=["reported_sac_awss_Pa", "sac_awss_Pa"])
    s34 = df[df["team_id"].astype(str) == "34"].dropna(subset=["reported_sac_awss_Pa", "sac_awss_Pa"])
    ax.scatter(other["reported_sac_awss_Pa"], other["sac_awss_Pa"], alpha=0.65, s=22, color="#4C72B0", label="Other Submissions")
    ax.scatter(s34["reported_sac_awss_Pa"], s34["sac_awss_Pa"], s=52, color="#C44E52", marker="D", edgecolor="black", label="Sub. 34 (Cases 1–5)")
    ax.plot([1e-3, 30], [1e-3, 30], "k--", lw=1.0, label="1:1 Identity")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 30)
    ax.set_ylim(1e-3, 30)
    ax.set_xlabel("Self-Reported Sac AWSS (Pa)")
    ax.set_ylabel("Organizer-Integrated Sac AWSS (Pa)")
    ax.text(-0.10, 1.03, "b", transform=ax.transAxes, fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.0, loc="lower right")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)

    ax = axes[2]
    other_c = df[df["team_id"].astype(str) != "34"].dropna(subset=["mca_calc_wss_Pa", "sac_mwss_Pa"])
    s34_c = df[df["team_id"].astype(str) == "34"].dropna(subset=["mca_calc_wss_Pa", "sac_mwss_Pa"])
    ax.scatter(other_c["mca_calc_wss_Pa"], other_c["sac_mwss_Pa"], alpha=0.65, s=22, color="#4C72B0", label="Other Submissions")
    ax.scatter(s34_c["mca_calc_wss_Pa"], s34_c["sac_mwss_Pa"], s=52, color="#C44E52", marker="D", edgecolor="black", label="Sub. 34 (Lower-End Parent WSS)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.4, 80)
    ax.set_ylim(0.55, 450)
    ax.set_xlabel("Parent MCA Calculated WSS (Pa)")
    ax.set_ylabel("Organizer-Integrated Sac MWSS (Pa)")
    ax.text(-0.10, 1.03, "c", transform=ax.transAxes, fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.0, loc="lower right")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)

    plt.tight_layout()
    return save_cvet_fig(fig, "Figure_2")


def make_figure_3(df: pd.DataFrame) -> Path:
    """Figure 3: Stage 1 absolute sigma^2 (bt_stage1_paired_b1000.csv) & Stage 2 Shapley (bt_shapley_boot.csv)."""
    s1_bt = pd.read_csv(OUT_DIR / "bt_stage1_paired_b1000.csv")
    s1_bt = s1_bt[s1_bt["row_type"] == "Single"].copy()
    shap = pd.read_csv(OUT_DIR / "bt_shapley_boot.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)

    ax = axes[0]
    combos = [
        ("Full", "log_sac_awss_Pa", "AWSS\nFull"),
        ("Drop34", "log_sac_awss_Pa", "AWSS\nDrop34"),
        ("Replace34_SelfRep", "log_sac_awss_Pa", "AWSS\nRepl"),
        ("Full", "log_sac_awss_norm", "AWSS*\nFull"),
        ("Drop34", "log_sac_awss_norm", "AWSS*\nDrop34"),
        ("Replace34_SelfRep", "log_sac_awss_norm", "AWSS*\nRepl"),
        ("Full", "log_sac_mwss_Pa", "MWSS\nFull"),
        ("Drop34", "log_sac_mwss_Pa", "MWSS\nDrop34"),
        ("Full", "log_sac_mwss_norm", "MWSS*\nFull"),
        ("Drop34", "log_sac_mwss_norm", "MWSS*\nDrop34"),
    ]
    v_case, v_lab, v_res, tot_vals, y_lo, y_hi, lbls = [], [], [], [], [], [], []
    for coh, tgt, lbl in combos:
        r = s1_bt[(s1_bt["cohort"] == coh) & (s1_bt["target"] == tgt)].iloc[0]
        vt = float(r["var_tot"])
        vc = float(r["var_case"])
        vl = vt * float(r["icc_tot"]) / 100.0
        vr = max(0.0, vt - vc - vl)
        v_case.append(vc)
        v_lab.append(vl)
        v_res.append(vr)
        tot_vals.append(vt)
        y_lo.append(max(0.0, vt - float(r["var_tot_lo"])))
        y_hi.append(max(0.0, float(r["var_tot_hi"]) - vt))
        lbls.append(lbl)

    x = np.arange(len(combos))
    ax.bar(x, v_case, label="Case Effect (sigma_case^2)", color="#009E73", edgecolor="black", linewidth=0.5)
    ax.bar(x, v_lab, bottom=v_case, label="Between-Team (sigma_team^2)", color="#D55E00", edgecolor="black", linewidth=0.5)
    ax.bar(x, v_res, bottom=np.array(v_case) + np.array(v_lab), label="team x case + Residual (sigma_resid^2)", color="#CCCCCC", edgecolor="black", linewidth=0.5)
    ax.errorbar(x, tot_vals, yerr=[y_lo, y_hi], fmt="none", ecolor="black", elinewidth=1.0, capsize=3, zorder=5, label="95% Base-Team Boot CI")

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.2)
    ax.set_ylabel("Absolute Log-Variance (sigma^2)")
    ax.text(-0.08, 1.03, "a", transform=ax.transAxes, fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax = axes[1]
    t_list = ["log_sac_awss_Pa", "log_sac_awss_norm", "log_sac_mwss_Pa", "log_sac_mwss_norm", "logit_sac_lsa", "logit_sac_lsa_norm"]
    t_lbls = ["AWSS", "AWSS*", "MWSS", "MWSS*", "logit\nLSA", "logit\nLSA*"]
    comps = [
        ("case_id", "Case Effect", "#009E73"),
        ("logQ_c", "Inflow Rate Q", "#0072B2"),
        ("logD_c", "Parent Diameter D", "#56B4E9"),
        ("outdiv_c", "MCA Outflow Division", "#F0E442"),
        ("outflow_bc_lbl", "Outflow BC", "#CC79A7"),
        ("temporal_scheme_lbl", "Temporal Scheme", "#9467BD"),
        ("rheology_lbl", "Blood Rheology", "#8C564B"),
        ("exp_combined", "Combined Experience", "#333333"),
        ("RE", "Cond. Between-Team (sigma_team,cond^2)", "#D55E00"),
        ("Resid", "team x case + Resid (sigma_resid,cond^2)", "#D3D3D3"),
    ]
    x2 = np.arange(len(t_list))
    bottom = np.zeros(len(t_list))
    for comp_key, comp_lbl, col in comps:
        vals = [
            float(shap[(shap["target"] == t) & (shap["component"] == comp_key)]["pct"].iloc[0])
            for t in t_list
        ]
        ax.bar(x2, vals, bottom=bottom, label=comp_lbl, color=col, edgecolor="black", linewidth=0.45)
        bottom += np.array(vals)

    for xi, t_key in zip(x2, t_list):
        sub_s = shap[shap["target"] == t_key]
        vtot = float(sub_s[sub_s["component"] == "var_tot"]["pct"].iloc[0])
        lab_re = float(sub_s[sub_s["component"] == "RE"]["pct"].iloc[0])
        ax.text(xi, 101.8, f"tot={vtot:.2f}\n({lab_re:.1f}%)", ha="center", va="bottom", fontsize=6.6)

    ax.set_xticks(x2)
    ax.set_xticklabels(t_lbls, fontsize=8.0)
    ax.set_ylabel("Share of Total Variance (% of sigma_tot^2)")
    ax.text(-0.08, 1.03, "b", transform=ax.transAxes, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 146)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(fontsize=6.3, loc="upper right", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    return save_cvet_fig(fig, "Figure_3")


def make_figure_4(df: pd.DataFrame) -> Path:
    """Figure 4: Synchronized w/ bt_stage2_centered_b1000.csv (B=1000 base_team) & bt_holm42_with_rs.csv."""
    coefs_b1000 = pd.read_csv(OUT_DIR / "bt_stage2_centered_b1000.csv")
    parent = pd.read_csv(OUT_DIR / "revised_parent_wss_audit.csv")
    holm_rs = pd.read_csv(OUT_DIR / "bt_holm42_with_rs.csv")
    s2_case = coefs_b1000[coefs_b1000["term"] == "case_id"].groupby("target")["p_F"].first()

    # B=1000 base_team cluster-bootstrap 95% CIs for Parent MCA Calculated WSS
    df_s2 = df.dropna(subset=["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]).copy()
    df_qc = df_s2[df_s2["team_id"].astype(str) != "34"].copy()
    df_qc["base_team"] = df_qc["team_id"].astype(str).str.replace(r"[ab]$", "", regex=True)
    mech_specs = [
        ("case_id", True), ("log_mca_flow_rate_mLs", False), ("log_mca_diameter_mm", False),
        ("mca_outflow_division", False), ("temporal_scheme_lbl", True), ("outflow_bc_lbl", True),
        ("rheology_lbl", True), ("exp_combined", False),
    ]
    teams = sorted(df_qc["base_team"].unique())
    t_groups = {t: df_qc[df_qc["base_team"] == t].copy() for t in teams}
    rng = np.random.default_rng(42)
    parent_boot = {k: [] for k in ["log_mca_flow_rate_mLs", "log_mca_diameter_mm", "mca_outflow_division"]}
    for _ in range(1000):
        draw = rng.choice(teams, size=len(teams), replace=True)
        parts = []
        for idx_b, t in enumerate(draw):
            g = t_groups[t].copy()
            g["_bc"] = idx_b
            parts.append(g)
        dfb = pd.concat(parts, ignore_index=True)
        fb = fit_reml_full(dfb, "log_mca_calc_wss_Pa", mech_specs, cluster_col="_bc", compute_satt=False)
        for k in parent_boot:
            parent_boot[k].append(float(fb["beta"][fb["col_names"].index(k)]))
    parent_ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in parent_boot.items()}

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.25]})

    ax = axes[0]
    terms_plot = [
        ("log_mca_flow_rate_mLs", "logQ_c", "Inflow Rate\nlog(Q) [Elasticity]"),
        ("log_mca_diameter_mm", "logD_c", "Parent Diameter\nlog(D) [Elasticity]"),
        ("mca_outflow_division", "outdiv_c", "Outflow Division\n[Per +1.0 Fraction]"),
    ]
    series = [
        ("parent", "log_mca_calc_wss_Pa", "Parent MCA WSS (gamma)", "black", "X", -0.28),
        ("sac", "log_sac_awss_Pa", "Sac AWSS (Abs)", "#0072B2", "o", -0.14),
        ("sac", "log_sac_awss_norm", "Sac AWSS* (Norm)", "#009E73", "s", 0.00),
        ("sac", "log_sac_mwss_Pa", "Sac MWSS (Abs)", "#E69F00", "^", 0.14),
        ("sac", "log_sac_mwss_norm", "Sac MWSS* (Norm)", "#CC79A7", "D", 0.28),
    ]
    x_base = np.arange(len(terms_plot))
    for src, tgt, lbl, col, mk, offset in series:
        betas, y_lo, y_hi = [], [], []
        for tkey_p, tkey_c, _ in terms_plot:
            if src == "parent":
                row = parent[(parent["target"] == tgt) & (parent["term"] == tkey_p)].iloc[0]
                b = float(row["beta"])
                c_lo, c_hi = parent_ci[tkey_p]
                lo = b - c_lo
                hi = c_hi - b
            else:
                row = coefs_b1000[(coefs_b1000["target"] == tgt) & (coefs_b1000["term"] == tkey_c)].iloc[0]
                b = float(row["beta"])
                lo = b - float(row["boot_ci95_lo"])
                hi = float(row["boot_ci95_hi"]) - b
            betas.append(b)
            y_lo.append(lo)
            y_hi.append(hi)
        ax.errorbar(
            x_base + offset, betas, yerr=[y_lo, y_hi],
            fmt=mk, color=col, markersize=5.2, capsize=2.8, elinewidth=1.1, label=lbl,
        )
    ax.axhline(0.0, color="black", linestyle="--", lw=0.9)
    ax.axvline(1.5, color="#888888", linestyle=":", lw=1.0)
    ax.set_xticks(x_base)
    ax.set_xticklabels([lbl for _, _, lbl in terms_plot], fontsize=7.8)
    ax.set_ylabel("REML GLS Slope (95% B=1000 Base-Team Boot CI)")
    ax.text(-0.08, 1.03, "a", transform=ax.transAxes, fontsize=11, fontweight="bold")
    ax.legend(fontsize=6.8, loc="lower left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax = axes[1]
    term_order = [
        ("case_id", "Case Effect"),
        ("logQ_c", "Inflow Rate log(Q)"),
        ("logD_c", "Parent Diameter log(D)"),
        ("outdiv_c", "MCA Outflow Division"),
        ("temporal_scheme_lbl", "Temporal Scheme"),
        ("outflow_bc_lbl", "Outflow BC"),
        ("rheology_lbl", "Blood Rheology"),
        ("exp_combined", "Combined Experience"),
    ]
    t_cols = [
        ("log_sac_awss_Pa", "AWSS"),
        ("log_sac_awss_norm", "AWSS*"),
        ("log_sac_mwss_Pa", "MWSS"),
        ("log_sac_mwss_norm", "MWSS*"),
        ("logit_sac_lsa", "logit\nLSA"),
        ("logit_sac_lsa_norm", "logit\nLSA*"),
    ]
    mat = np.zeros((len(term_order), len(t_cols)))
    pmat = np.ones((len(term_order), len(t_cols)))
    hmat = np.ones((len(term_order), len(t_cols)))
    for i, (t_key, _) in enumerate(term_order):
        for j, (tgt, _) in enumerate(t_cols):
            if t_key == "case_id":
                pv = float(s2_case.loc[tgt])
                hv = pv
            else:
                row = holm_rs[(holm_rs["target"] == tgt) & (holm_rs["term"] == t_key)].iloc[0]
                pv = float(row["p_F_RI"])
                hv = float(row["p_Holm_42_RI"])
            pmat[i, j] = pv
            hmat[i, j] = hv
            mat[i, j] = -np.log10(max(pv, 1e-27))

    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=27)
    ax.set_xticks(np.arange(len(t_cols)))
    ax.set_xticklabels([lbl for _, lbl in t_cols], fontsize=8.2)
    ax.set_yticks(np.arange(len(term_order)))
    ax.set_yticklabels([lbl for _, lbl in term_order], fontsize=8.2)
    for i, (t_key, _) in enumerate(term_order):
        for j in range(len(t_cols)):
            pv = pmat[i, j]
            hv = hmat[i, j]
            if pv < 0.001:
                txt = "<0.001"
            else:
                txt = f"{pv:.3f}"
            if t_key != "case_id" and hv < 0.05:
                txt += "†"
            col = "white" if mat[i, j] > 14.0 else "black"
            weight = "bold" if pv < 0.05 else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=col, fontsize=6.5, fontweight=weight)

    cbar = plt.colorbar(im, ax=ax, shrink=0.88, ticks=[0, 5, 10, 15, 20, 27])
    cbar.set_label("-log10(p_F) [RI Wald F] (bold: p_F<0.05; †: p_Holm,42<0.05)", fontsize=7.0)
    ax.text(-0.08, 1.03, "b", transform=ax.transAxes, fontsize=11, fontweight="bold")

    plt.tight_layout()
    return save_cvet_fig(fig, "Figure_4")


def main():
    df = prepare_df(pd.read_csv(TIDY_PATH))
    for p in [make_figure_1(df), make_figure_2(df), make_figure_3(df), make_figure_4(df)]:
        print("Saved:", p)


if __name__ == "__main__":
    main()
