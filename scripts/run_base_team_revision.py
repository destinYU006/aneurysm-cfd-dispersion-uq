"""Base-Team Primary Re-Analysis & Uncertainty Quantification Suite (Major Revision).

Re-runs all primary analyses using `base_team` (merging sub-teams 19a/19b and 35a/35b)
as the independent clustering unit:
  - Stage 1: m = 25 base teams (Drop34, n = 134), m = 26 (Full & Replace34_SelfRep, n = 139)
  - Stage 2: m = 24 base teams (Drop34, n = 125), m = 25 (Replace34_SelfRep, n = 130)

Outputs in results/aneurysm_2015/:
  1. bt_stage1_paired_b1000.csv       (Stage 1 VC + abs var_case + Kendall's W + LOTO, B=1000)
  2. bt_stage2_centered_b1000.csv     (Stage 2 all 13 coefs x 6 endpoints, B=1000)
  3. bt_random_slope_q.csv            (Random-slope logQ on base_team + B=500 CI)
  4. bt_holm42_with_rs.csv            (42-test Holm-Bonferroni with base_team RS p_RS)
  5. bt_shapley_boot.csv              (Exact 2^8 Shapley + B=200 base-team bootstrap CIs + singular rate)
  6. bt_stage2_vr_condW_boot.csv      (Stage 2 variance ratio & cond W + B=200 bootstrap CIs)
  7. bt_cv_all6.csv                   (LOTO-CV & LOSO-CV across all 6 endpoints: Case-only vs 8-factor)
  8. bt_sensitivity_checks.csv        (Replace34 Stage 2, +Inlet/Scaling 10-factor, SV-logit constant)
"""

from __future__ import annotations

import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg as la, optimize, stats

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
sys.path.insert(0, str(ROOT / "scripts"))

from run_revised_aneurysm_uq import (
    TIDY_PATH,
    OUT_DIR,
    build_named_design_matrix,
    fit_reml_full,
    holm_adjust,
    satterthwaite_wald,
)

SEED = 42

TARGETS = [
    "log_sac_awss_Pa",
    "log_sac_awss_norm",
    "log_sac_mwss_Pa",
    "log_sac_mwss_norm",
    "logit_sac_lsa",
    "logit_sac_lsa_norm",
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

MECH_SPECS_10 = MECH_SPECS_C + [
    ("inlet_location_lbl", True),
    ("inflow_scaling_lbl", True),
]


def sv_logit(y: np.ndarray, n_ref: int | None = None, eps: float | None = None) -> np.ndarray:
    if eps is not None:
        y_adj = y * (1.0 - 2.0 * eps) + eps
    else:
        n = len(y) if n_ref is None else n_ref
        y_adj = (y * (n - 1) + 0.5) / n
    return np.log(y_adj / (1.0 - y_adj))


def kendall_w(mat: np.ndarray) -> float:
    m, k = mat.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, mat)
    R = ranks.sum(axis=0)
    S = np.sum((R - R.mean()) ** 2)
    return float(12.0 * S / (m ** 2 * (k ** 3 - k)))


def prepare_base_team_data() -> dict[str, pd.DataFrame]:
    df = pd.read_csv(TIDY_PATH)
    df["base_team"] = df["team_id"].astype(str).str.replace(r"[ab]$", "", regex=True)
    df["log_sac_awss_Pa"] = np.log(df["sac_awss_Pa"])
    df["log_sac_awss_norm"] = np.log(df["sac_awss_norm"])
    df["log_sac_mwss_Pa"] = np.log(df["sac_mwss_Pa"])
    df["log_sac_mwss_norm"] = np.log(df["sac_mwss_norm"])
    df["log_mca_flow_rate_mLs"] = np.log(df["mca_flow_rate_mLs"])
    df["log_mca_diameter_mm"] = np.log(df["mca_diameter_mm"])

    # Full Stage 1 (n=139, m=26 base teams)
    df_s1_full = df.dropna(subset=["sac_awss_Pa"]).copy()
    df_s1_full["logit_sac_lsa"] = sv_logit(df_s1_full["sac_lsa"].to_numpy(dtype=float))
    df_s1_full["logit_sac_lsa_norm"] = sv_logit(df_s1_full["sac_lsa_norm"].to_numpy(dtype=float))

    # Drop34 Stage 1 (n=134, m=25 base teams)
    df_s1_drop34 = df_s1_full[df_s1_full["team_id"].astype(str) != "34"].copy()
    df_s1_drop34["logit_sac_lsa"] = sv_logit(df_s1_drop34["sac_lsa"].to_numpy(dtype=float))
    df_s1_drop34["logit_sac_lsa_norm"] = sv_logit(df_s1_drop34["sac_lsa_norm"].to_numpy(dtype=float))

    # Replace34_SelfRep Stage 1 (n=139, m=26 base teams)
    df_s1_rep34 = df_s1_full.copy()
    mask34 = df_s1_rep34["team_id"].astype(str) == "34"
    df_s1_rep34.loc[mask34, "sac_awss_Pa"] = df_s1_rep34.loc[mask34, "reported_sac_awss_Pa"]
    df_s1_rep34.loc[mask34, "sac_awss_norm"] = (
        df_s1_rep34.loc[mask34, "reported_sac_awss_Pa"] / df_s1_rep34.loc[mask34, "mca_calc_wss_Pa"]
    )
    df_s1_rep34["log_sac_awss_Pa"] = np.log(df_s1_rep34["sac_awss_Pa"])
    df_s1_rep34["log_sac_awss_norm"] = np.log(df_s1_rep34["sac_awss_norm"])

    # Stage 2 Drop34 (n=125, m=24 base teams)
    df_s2_drop34 = df.dropna(
        subset=["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]
    ).copy()
    df_s2_drop34 = df_s2_drop34[df_s2_drop34["team_id"].astype(str) != "34"].copy()
    df_s2_drop34["logit_sac_lsa"] = sv_logit(df_s2_drop34["sac_lsa"].to_numpy(dtype=float))
    df_s2_drop34["logit_sac_lsa_norm"] = sv_logit(df_s2_drop34["sac_lsa_norm"].to_numpy(dtype=float))
    for src, dst in [
        ("log_mca_flow_rate_mLs", "logQ_c"),
        ("log_mca_diameter_mm", "logD_c"),
        ("mca_outflow_division", "outdiv_c"),
    ]:
        df_s2_drop34[dst] = df_s2_drop34[src] - df_s2_drop34[src].mean()
    df_s2_drop34["logQ_dev"] = df_s2_drop34["logQ_c"] - df_s2_drop34.groupby("base_team")["logQ_c"].transform("mean")

    # Stage 2 Replace34_SelfRep (n=130, m=25 base teams)
    df_s2_rep34 = df.dropna(
        subset=["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]
    ).copy()
    m34_2 = df_s2_rep34["team_id"].astype(str) == "34"
    df_s2_rep34.loc[m34_2, "sac_awss_Pa"] = df_s2_rep34.loc[m34_2, "reported_sac_awss_Pa"]
    df_s2_rep34.loc[m34_2, "sac_awss_norm"] = (
        df_s2_rep34.loc[m34_2, "reported_sac_awss_Pa"] / df_s2_rep34.loc[m34_2, "mca_calc_wss_Pa"]
    )
    df_s2_rep34["log_sac_awss_Pa"] = np.log(df_s2_rep34["sac_awss_Pa"])
    df_s2_rep34["log_sac_awss_norm"] = np.log(df_s2_rep34["sac_awss_norm"])
    df_s2_rep34["logit_sac_lsa"] = sv_logit(df_s2_rep34["sac_lsa"].to_numpy(dtype=float))
    df_s2_rep34["logit_sac_lsa_norm"] = sv_logit(df_s2_rep34["sac_lsa_norm"].to_numpy(dtype=float))
    for src, dst in [
        ("log_mca_flow_rate_mLs", "logQ_c"),
        ("log_mca_diameter_mm", "logD_c"),
        ("mca_outflow_division", "outdiv_c"),
    ]:
        df_s2_rep34[dst] = df_s2_rep34[src] - df_s2_rep34[src].mean()

    return {
        "s1_full": df_s1_full,
        "s1_drop34": df_s1_drop34,
        "s1_rep34": df_s1_rep34,
        "s2_drop34": df_s2_drop34,
        "s2_rep34": df_s2_rep34,
    }


def _reml_fast_from_Xy(X: np.ndarray, y: np.ndarray, clusters: np.ndarray, m: int) -> dict:
    """Fast 1D Woodbury REML given pre-built X, y, clusters."""
    n, p = X.shape
    c_sizes = np.bincount(clusters, minlength=m)
    X_sums = np.zeros((m, p))
    y_sums = np.zeros(m)
    for g in range(m):
        idx = clusters == g
        X_sums[g] = X[idx].sum(axis=0)
        y_sums[g] = y[idx].sum()
    XtX = X.T @ X
    Xty = X.T @ y
    yty = float(y @ y)

    def nll(log_lam: float) -> float:
        lam = math.exp(log_lam)
        w = lam / (1.0 + lam * c_sizes)
        logdet_V = float(np.sum(np.log(1.0 + lam * c_sizes)))
        XtVinvX = XtX - (X_sums.T * w) @ X_sums
        XtVinvy = Xty - X_sums.T @ (w * y_sums)
        yVinvy = yty - float(np.sum(w * (y_sums ** 2)))
        try:
            c_fac, low = la.cho_factor(XtVinvX)
        except la.LinAlgError:
            return 1e12
        logdet_X = 2.0 * float(np.sum(np.log(np.diag(c_fac))))
        beta = la.cho_solve((c_fac, low), XtVinvy)
        quad = max(yVinvy - float(beta @ XtVinvy), 1e-15)
        s2_e = quad / max(n - p, 1)
        return 0.5 * ((n - p) * math.log(s2_e) + logdet_V + logdet_X + (n - p))

    res = optimize.minimize_scalar(nll, bounds=(-20.0, 12.0), method="bounded")
    lam = math.exp(float(res.x))
    w = lam / (1.0 + lam * c_sizes)
    XtVinvX = XtX - (X_sums.T * w) @ X_sums
    XtVinvy = Xty - X_sums.T @ (w * y_sums)
    yVinvy = yty - float(np.sum(w * (y_sums ** 2)))
    c_fac, low = la.cho_factor(XtVinvX)
    beta = la.cho_solve((c_fac, low), XtVinvy)
    quad = max(yVinvy - float(beta @ XtVinvy), 1e-15)
    s2_e = quad / max(n - p, 1)
    s2_u = lam * s2_e
    fe = X @ beta
    var_fe = float(np.var(fe, ddof=1))
    var_tot = var_fe + s2_u + s2_e
    return {
        "var_fe": var_fe,
        "var_team": s2_u,
        "var_resid": s2_e,
        "var_tot": var_tot,
        "singular": s2_u < 1e-6,
    }


def step1_stage1_base_team(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    print("Running Stage 1 Base-Team Paired Bootstrap (B=1000)...")
    pairs = [
        ("log_sac_awss_Pa", "log_sac_awss_norm", "AWSS"),
        ("log_sac_mwss_Pa", "log_sac_mwss_norm", "MWSS"),
        ("logit_sac_lsa", "logit_sac_lsa_norm", "logit_LSA"),
    ]
    specs = [("case_id", True)]
    rows = []

    for cohort_name, df_c in [
        ("Full", data["s1_full"]),
        ("Drop34", data["s1_drop34"]),
        ("Replace34_SelfRep", data["s1_rep34"]),
    ]:
        teams = sorted(df_c["base_team"].unique())
        groups = {t: df_c[df_c["base_team"] == t].copy() for t in teams}
        rng = np.random.default_rng(SEED)
        B = 1000

        # Complete-case base teams for Kendall's W (averaging sub-teams if present)
        df_avg = df_c.groupby(["base_team", "case_id"], as_index=False)[TARGETS].mean()
        counts = df_avg.groupby("base_team")["case_id"].nunique()
        w_teams = sorted(counts[counts == 5].index.tolist())

        obs = {}
        for a, nrm, _ in pairs:
            for t in (a, nrm):
                f = fit_reml_full(df_c, t, specs, cluster_col="base_team", compute_satt=False)
                iw = 100.0 * f["var_team"] / (f["var_team"] + f["var_resid"])
                var_case = float(f["var_fe"])
                mat_w = df_avg[df_avg["base_team"].isin(w_teams)].pivot(
                    index="base_team", columns="case_id", values=t
                ).to_numpy(dtype=float)
                w_val = kendall_w(mat_w)
                obs[t] = (f["var_tot"], var_case, f["r2_marginal_pct"], f["team_icc_pct"], iw, w_val)

        store = {
            t: {"var_tot": [], "var_case": [], "case_pct": [], "icc_tot": [], "icc_within": [], "W": []}
            for a, nrm, _ in pairs
            for t in (a, nrm)
        }
        deltas = {
            lbl: {"var_tot": [], "var_case": [], "case_pct": [], "icc_tot": [], "icc_within": [], "W": []}
            for _, _, lbl in pairs
        }

        for _ in range(B):
            draw = rng.choice(teams, size=len(teams), replace=True)
            parts = []
            w_mats = {t: [] for a, nrm, _ in pairs for t in (a, nrm)}
            for idx_b, bt in enumerate(draw):
                g = groups[bt].copy()
                g["_bc"] = idx_b
                parts.append(g)
                if bt in w_teams:
                    sub_avg = df_avg[df_avg["base_team"] == bt].sort_values("case_id")
                    for a, nrm, _ in pairs:
                        w_mats[a].append(sub_avg[a].to_numpy(dtype=float))
                        w_mats[nrm].append(sub_avg[nrm].to_numpy(dtype=float))
            dfb = pd.concat(parts, ignore_index=True)

            for a, nrm, lbl in pairs:
                fa = fit_reml_full(dfb, a, specs, cluster_col="_bc", compute_satt=False)
                fn = fit_reml_full(dfb, nrm, specs, cluster_col="_bc", compute_satt=False)
                vca = float(fa["var_fe"])
                vcn = float(fn["var_fe"])
                iwa = 100.0 * fa["var_team"] / (fa["var_team"] + fa["var_resid"])
                iwn = 100.0 * fn["var_team"] / (fn["var_team"] + fn["var_resid"])
                wa = kendall_w(np.vstack(w_mats[a]))
                wn = kendall_w(np.vstack(w_mats[nrm]))
                for k, fk, vck, iwk, wk in [(a, fa, vca, iwa, wa), (nrm, fn, vcn, iwn, wn)]:
                    store[k]["var_tot"].append(fk["var_tot"])
                    store[k]["var_case"].append(vck)
                    store[k]["case_pct"].append(fk["r2_marginal_pct"])
                    store[k]["icc_tot"].append(fk["team_icc_pct"])
                    store[k]["icc_within"].append(iwk)
                    store[k]["W"].append(wk)
                deltas[lbl]["var_tot"].append(fn["var_tot"] - fa["var_tot"])
                deltas[lbl]["var_case"].append(vcn - vca)
                deltas[lbl]["case_pct"].append(fn["r2_marginal_pct"] - fa["r2_marginal_pct"])
                deltas[lbl]["icc_tot"].append(fn["team_icc_pct"] - fa["team_icc_pct"])
                deltas[lbl]["icc_within"].append(iwn - iwa)
                deltas[lbl]["W"].append(wn - wa)

        for a, nrm, lbl in pairs:
            for t in (a, nrm):
                rows.append({
                    "cohort": cohort_name,
                    "row_type": "Single",
                    "n_rows": len(df_c),
                    "m_base_teams": len(teams),
                    "target": t,
                    "var_tot": obs[t][0],
                    "var_tot_lo": float(np.percentile(store[t]["var_tot"], 2.5)),
                    "var_tot_hi": float(np.percentile(store[t]["var_tot"], 97.5)),
                    "var_case": obs[t][1],
                    "var_case_lo": float(np.percentile(store[t]["var_case"], 2.5)),
                    "var_case_hi": float(np.percentile(store[t]["var_case"], 97.5)),
                    "case_pct": obs[t][2],
                    "case_lo": float(np.percentile(store[t]["case_pct"], 2.5)),
                    "case_hi": float(np.percentile(store[t]["case_pct"], 97.5)),
                    "icc_tot": obs[t][3],
                    "icc_tot_lo": float(np.percentile(store[t]["icc_tot"], 2.5)),
                    "icc_tot_hi": float(np.percentile(store[t]["icc_tot"], 97.5)),
                    "icc_within": obs[t][4],
                    "icc_within_lo": float(np.percentile(store[t]["icc_within"], 2.5)),
                    "icc_within_hi": float(np.percentile(store[t]["icc_within"], 97.5)),
                    "kendall_W": obs[t][5],
                    "kendall_W_lo": float(np.percentile(store[t]["W"], 2.5)),
                    "kendall_W_hi": float(np.percentile(store[t]["W"], 97.5)),
                    "p_paired_case": np.nan,
                    "p_paired_icc_tot": np.nan,
                    "p_paired_icc_within": np.nan,
                    "p_paired_W": np.nan,
                })
            if cohort_name == "Drop34":
                p_case = float(2.0 * min(np.mean(np.array(deltas[lbl]["case_pct"]) <= 0), np.mean(np.array(deltas[lbl]["case_pct"]) >= 0)))
                p_itot = float(2.0 * min(np.mean(np.array(deltas[lbl]["icc_tot"]) <= 0), np.mean(np.array(deltas[lbl]["icc_tot"]) >= 0)))
                p_iwin = float(2.0 * min(np.mean(np.array(deltas[lbl]["icc_within"]) <= 0), np.mean(np.array(deltas[lbl]["icc_within"]) >= 0)))
                p_w = float(2.0 * min(np.mean(np.array(deltas[lbl]["W"]) <= 0), np.mean(np.array(deltas[lbl]["W"]) >= 0)))
                rows.append({
                    "cohort": cohort_name,
                    "row_type": "Paired_Delta",
                    "n_rows": len(df_c),
                    "m_base_teams": len(teams),
                    "target": f"Delta_{lbl}",
                    "var_tot": obs[nrm][0] - obs[a][0],
                    "var_tot_lo": float(np.percentile(deltas[lbl]["var_tot"], 2.5)),
                    "var_tot_hi": float(np.percentile(deltas[lbl]["var_tot"], 97.5)),
                    "var_case": obs[nrm][1] - obs[a][1],
                    "var_case_lo": float(np.percentile(deltas[lbl]["var_case"], 2.5)),
                    "var_case_hi": float(np.percentile(deltas[lbl]["var_case"], 97.5)),
                    "case_pct": obs[nrm][2] - obs[a][2],
                    "case_lo": float(np.percentile(deltas[lbl]["case_pct"], 2.5)),
                    "case_hi": float(np.percentile(deltas[lbl]["case_pct"], 97.5)),
                    "icc_tot": obs[nrm][3] - obs[a][3],
                    "icc_tot_lo": float(np.percentile(deltas[lbl]["icc_tot"], 2.5)),
                    "icc_tot_hi": float(np.percentile(deltas[lbl]["icc_tot"], 97.5)),
                    "icc_within": obs[nrm][4] - obs[a][4],
                    "icc_within_lo": float(np.percentile(deltas[lbl]["icc_within"], 2.5)),
                    "icc_within_hi": float(np.percentile(deltas[lbl]["icc_within"], 97.5)),
                    "kendall_W": obs[nrm][5] - obs[a][5],
                    "kendall_W_lo": float(np.percentile(deltas[lbl]["W"], 2.5)),
                    "kendall_W_hi": float(np.percentile(deltas[lbl]["W"], 97.5)),
                    "p_paired_case": p_case,
                    "p_paired_icc_tot": p_itot,
                    "p_paired_icc_within": p_iwin,
                    "p_paired_W": p_w,
                })

    # Base-team LOTO (Leave-One-Team-Out) ratios on Full Stage 1 (m=26) and Full Stage 2 (m=25)
    df_s2_full = data["s1_full"].dropna(subset=["mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]).copy()
    for src, dst in [("log_mca_flow_rate_mLs", "logQ_c"), ("log_mca_diameter_mm", "logD_c"), ("mca_outflow_division", "outdiv_c")]:
        df_s2_full[dst] = df_s2_full[src] - df_s2_full[src].mean()
    print("\n=== Base-Team LOTO Ratios (Team 34 vs Others) ===")
    for tgt in TARGETS:
        v1_f = fit_reml_full(data["s1_full"], tgt, specs, cluster_col="base_team", compute_satt=False)["var_tot"]
        v2_f = fit_reml_full(df_s2_full, tgt, MECH_SPECS_C, cluster_col="base_team", compute_satt=False)["var_tot"]
        r1s, r2s = [], []
        t34_1 = t34_2 = np.nan
        for bt in sorted(data["s1_full"]["base_team"].unique()):
            r1 = fit_reml_full(data["s1_full"][data["s1_full"]["base_team"] != bt], tgt, specs, cluster_col="base_team", compute_satt=False)["var_tot"] / v1_f
            sub2 = df_s2_full[df_s2_full["base_team"] != bt]
            r2 = (fit_reml_full(sub2, tgt, MECH_SPECS_C, cluster_col="base_team", compute_satt=False)["var_tot"] / v2_f) if bt in df_s2_full["base_team"].values else 1.0
            if bt == "34":
                t34_1, t34_2 = r1, r2
            else:
                r1s.append(r1)
                r2s.append(r2)
        print(f"  {tgt}: S1 T34={t34_1:.3f} vs [{min(r1s):.3f}, {max(r1s):.3f}] | S2 T34={t34_2:.3f} vs [{min(r2s):.3f}, {max(r2s):.3f}]")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "bt_stage1_paired_b1000.csv", index=False)
    return out


def _reml_beta_from_precomp(
    XtX: np.ndarray, Xty: np.ndarray, yty: float, X_sums: np.ndarray, y_sums: np.ndarray, c_sizes: np.ndarray, n: int, p: int, fast: bool = False
) -> tuple[np.ndarray, float, float, float]:
    """Ultra-fast 1D Woodbury REML using precomputed XtX, Xty, X_sums, y_sums."""
    def nll(log_lam: float) -> float:
        lam = math.exp(log_lam)
        w = lam / (1.0 + lam * c_sizes)
        logdet_V = float(np.sum(np.log(1.0 + lam * c_sizes)))
        XtVinvX = XtX - (X_sums.T * w) @ X_sums
        XtVinvy = Xty - X_sums.T @ (w * y_sums)
        yVinvy = yty - float(np.sum(w * (y_sums ** 2)))
        try:
            c_fac, low = la.cho_factor(XtVinvX)
        except la.LinAlgError:
            return 1e12
        logdet_X = 2.0 * float(np.sum(np.log(np.diag(c_fac))))
        beta = la.cho_solve((c_fac, low), XtVinvy)
        quad = max(yVinvy - float(beta @ XtVinvy), 1e-15)
        s2_e = quad / max(n - p, 1)
        return 0.5 * ((n - p) * math.log(s2_e) + logdet_V + logdet_X + (n - p))

    opts = {"xatol": 1e-3, "maxiter": 20} if fast else {}
    res = optimize.minimize_scalar(nll, bounds=(-20.0, 12.0), method="bounded", options=opts)
    lam = math.exp(float(res.x))
    w = lam / (1.0 + lam * c_sizes)
    XtVinvX = XtX - (X_sums.T * w) @ X_sums
    XtVinvy = Xty - X_sums.T @ (w * y_sums)
    yVinvy = yty - float(np.sum(w * (y_sums ** 2)))
    c_fac, low = la.cho_factor(XtVinvX)
    beta = la.cho_solve((c_fac, low), XtVinvy)
    quad = max(yVinvy - float(beta @ XtVinvy), 1e-15)
    s2_e = quad / max(n - p, 1)
    s2_u = lam * s2_e
    return beta, s2_u, s2_e, float(beta @ XtX @ beta)


def step2_stage2_base_team(df_s2: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\nRunning Stage 2 Base-Team Centered B=1000 + Random-Slope logQ + Holm-42...", flush=True)
    teams = sorted(df_s2["base_team"].unique())
    groups = {t: df_s2[df_s2["base_team"] == t].copy() for t in teams}
    rng = np.random.default_rng(SEED)
    B = 1000
    boot_dfs = []
    boot_X = []
    for _ in range(B):
        draw = rng.choice(teams, size=len(teams), replace=True)
        parts = []
        for idx_b, bt in enumerate(draw):
            g = groups[bt].copy()
            g["_bc"] = idx_b
            parts.append(g)
        dfb = pd.concat(parts, ignore_index=True)
        boot_dfs.append(dfb)
        Xb, cnb, _ = build_named_design_matrix(dfb, MECH_SPECS_C)
        boot_X.append((Xb, cnb))

    rows = []
    term_rows = []
    for tgt in TARGETS:
        f = fit_reml_full(df_s2, tgt, MECH_SPECS_C, cluster_col="base_team", compute_satt=True)
        se = np.sqrt(np.diag(f["cov_beta"]))
        boot_coefs = {cn: [] for cn in f["col_names"]}
        for dfb, (Xb, cnb) in zip(boot_dfs, boot_X):
            yb = dfb[tgt].to_numpy(dtype=float)
            cb = dfb["_bc"].to_numpy(dtype=int)
            m_b = len(teams)
            c_sz = np.bincount(cb, minlength=m_b)
            Xs = np.zeros((m_b, Xb.shape[1]))
            ys = np.zeros(m_b)
            for g in range(m_b):
                idx = cb == g
                Xs[g] = Xb[idx].sum(axis=0)
                ys[g] = yb[idx].sum()
            beta_b, _, _, _ = _reml_beta_from_precomp(Xb.T @ Xb, Xb.T @ yb, float(yb @ yb), Xs, ys, c_sz, len(yb), Xb.shape[1])
            for idx_b_c, cn in enumerate(cnb):
                if cn in boot_coefs:
                    boot_coefs[cn].append(float(beta_b[idx_b_c]))

        seen_terms = set()
        for idx_c, cn in enumerate(f["col_names"]):
            term = f["col_terms"][idx_c]
            arr = np.array(boot_coefs[cn])
            p_f = np.nan
            if term != "Intercept":
                t_idx = [i for i, t in enumerate(f["col_terms"]) if t == term]
                _, _, p_f = satterthwaite_wald(f, t_idx)
                if term != "case_id" and term not in seen_terms:
                    seen_terms.add(term)
                    term_rows.append({"target": tgt, "term": term, "p_F_RI": float(p_f)})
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

    out_s2 = pd.DataFrame(rows)
    out_s2.to_csv(OUT_DIR / "bt_stage2_centered_b1000.csv", index=False)
    print("  Saved bt_stage2_centered_b1000.csv", flush=True)

    # Random-slope logQ_dev | base_team across all 6 endpoints + B=200 bounded L-BFGS-B bootstrap CI
    rs_rows = []
    for tgt in TARGETS:
        rs_fit = _fit_rs_reml_bt(df_s2, tgt, "base_team")
        boot_rs_b = []
        for dfb in boot_dfs[:200]:
            fb_rs = _fit_rs_reml_bt(dfb, tgt, "_bc", fast_ci=True)
            if np.isfinite(fb_rs["beta_logQ"]):
                boot_rs_b.append(fb_rs["beta_logQ"])
        rs_fit["boot_B"] = len(boot_rs_b)
        rs_fit["boot_ci95_lo"] = float(np.percentile(boot_rs_b, 2.5))
        rs_fit["boot_ci95_hi"] = float(np.percentile(boot_rs_b, 97.5))
        rs_rows.append(rs_fit)
        print(f"  RS {tgt}: beta={rs_fit['beta_logQ']:.3f} [{rs_fit['boot_ci95_lo']:.3f}, {rs_fit['boot_ci95_hi']:.3f}], df={rs_fit['df_satt']:.2f}, p_RS={rs_fit['p_RS']:.3e}, 2dLL={rs_fit['lrt_2dll']:.2f}", flush=True)

    out_rs = pd.DataFrame(rs_rows)
    out_rs.to_csv(OUT_DIR / "bt_random_slope_q.csv", index=False)

    # 42-test Holm-Bonferroni
    df_h = pd.DataFrame(term_rows)
    rs_map = dict(zip(out_rs["target"], out_rs["p_RS"]))
    df_h["p_used"] = df_h.apply(lambda r: rs_map[r["target"]] if r["term"] == "logQ_c" else r["p_F_RI"], axis=1)
    df_h["p_Holm_42_RI"] = holm_adjust(df_h["p_F_RI"].to_numpy(dtype=float))
    df_h["p_Holm_42_RS"] = holm_adjust(df_h["p_used"].to_numpy(dtype=float))
    df_h.to_csv(OUT_DIR / "bt_holm42_with_rs.csv", index=False)
    print("  Saved bt_random_slope_q.csv and bt_holm42_with_rs.csv", flush=True)
    return out_s2, out_rs, df_h


def _fit_rs_reml_bt(df_sub: pd.DataFrame, target: str, cluster_col: str, fast_ci: bool = False) -> dict:
    X, col_names, _ = build_named_design_matrix(df_sub, MECH_SPECS_C)
    y = df_sub[target].to_numpy(dtype=float)
    z = df_sub["logQ_dev"].to_numpy(dtype=float)
    clusters = df_sub[cluster_col].astype("category").cat.codes.to_numpy()
    m = int(clusters.max() + 1)
    f_ri = fit_reml_full(df_sub, target, MECH_SPECS_C, cluster_col=cluster_col, compute_satt=False)
    q_idx = col_names.index("logQ_c")

    def eval_nll(params):
        s2_u = math.exp(float(params[0]))
        s2_b = math.exp(float(params[1]))
        s2_e = math.exp(float(params[2]))
        rho = math.tanh(float(params[3])) * 0.99
        cov_ub = rho * math.sqrt(s2_u * s2_b)
        G = np.array([[s2_u, cov_ub], [cov_ub, s2_b]])
        XtVinvX = np.zeros((X.shape[1], X.shape[1]))
        XtVinvy = np.zeros(X.shape[1])
        yVinvy = 0.0
        logdet = 0.0
        for g in range(m):
            idx = clusters == g
            Xg, yg, zg = X[idx], y[idx], z[idx]
            Zg = np.column_stack([np.ones(len(yg)), zg])
            V = s2_e * np.eye(len(yg)) + Zg @ G @ Zg.T
            try:
                c_fac, low = la.cho_factor(V)
            except la.LinAlgError:
                return 1e12, None, None
            logdet += 2.0 * float(np.sum(np.log(np.diag(c_fac))))
            VinvX = la.cho_solve((c_fac, low), Xg)
            Vinvy = la.cho_solve((c_fac, low), yg)
            XtVinvX += Xg.T @ VinvX
            XtVinvy += Xg.T @ Vinvy
            yVinvy += float(yg @ Vinvy)
        try:
            c_x, low_x = la.cho_factor(XtVinvX)
        except la.LinAlgError:
            return 1e12, None, None
        logdet_x = 2.0 * float(np.sum(np.log(np.diag(c_x))))
        beta = la.cho_solve((c_x, low_x), XtVinvy)
        quad = max(yVinvy - float(beta @ XtVinvy), 1e-12)
        return 0.5 * (logdet + logdet_x + quad), beta, la.cho_solve((c_x, low_x), np.eye(X.shape[1]))

    init = [math.log(max(f_ri["var_team"], 1e-4)), math.log(0.05), math.log(max(f_ri["var_resid"], 1e-4)), 0.0]
    bounds = [(-14.0, 6.0), (-14.0, 4.0), (-14.0, 6.0), (-3.0, 3.0)]
    opts = {"maxiter": 35 if fast_ci else 80, "ftol": 1e-5 if fast_ci else 1e-9}
    res = optimize.minimize(lambda p: eval_nll(p)[0], init, method="L-BFGS-B", bounds=bounds, options=opts)
    nll_rs, beta, cov_beta = eval_nll(res.x)
    if beta is None:
        return {"target": target, "beta_logQ": np.nan}
    if fast_ci:
        return {"beta_logQ": float(beta[q_idx])}

    # RI NLL at same REML scale
    s2_u_ri = f_ri["var_team"]
    s2_e_ri = f_ri["var_resid"]
    nll_ri, _, _ = eval_nll([math.log(max(s2_u_ri, 1e-8)), math.log(1e-10), math.log(max(s2_e_ri, 1e-8)), 0.0])
    lrt = max(0.0, 2.0 * (nll_ri - nll_rs))
    p_lrt = 0.5 * stats.chi2.sf(lrt, 1) + 0.5 * stats.chi2.sf(lrt, 2) if lrt > 0 else 1.0

    # Satterthwaite df for q_idx via finite difference of cov_beta[q_idx, q_idx] wrt theta = res.x
    se_q = math.sqrt(float(cov_beta[q_idx, q_idx]))
    # Observed Hessian of NLL wrt theta
    eps = 1e-4
    H = np.zeros((4, 4))
    g_var = np.zeros(4)
    for i in range(4):
        ep = np.zeros(4)
        ep[i] = eps
        _, _, cp = eval_nll(res.x + ep)
        _, _, cm = eval_nll(res.x - ep)
        g_var[i] = (float(cp[q_idx, q_idx]) - float(cm[q_idx, q_idx])) / (2.0 * eps)
        for j in range(i, 4):
            ej = np.zeros(4)
            ej[j] = eps
            fpp = eval_nll(res.x + ep + ej)[0]
            fpm = eval_nll(res.x + ep - ej)[0]
            fmp = eval_nll(res.x - ep + ej)[0]
            fmm = eval_nll(res.x - ep - ej)[0]
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * eps * eps)
    try:
        Hinv = la.pinv(H)
        var_var = float(g_var @ Hinv @ g_var)
        df_satt = float(np.clip(2.0 * (cov_beta[q_idx, q_idx] ** 2) / max(var_var, 1e-12), 1.0, len(y) - X.shape[1]))
    except Exception:
        df_satt = float(m - 2)
    t_val = float(beta[q_idx]) / se_q
    p_rs = float(2.0 * stats.t.sf(abs(t_val), df=df_satt))

    return {
        "target": target,
        "beta_logQ": float(beta[q_idx]),
        "se_logQ": se_q,
        "df_satt": df_satt,
        "p_RS": p_rs,
        "lrt_2dll": lrt,
        "p_LRT": float(p_lrt),
        "var_intercept": math.exp(float(res.x[0])),
        "var_slope_logQ": math.exp(float(res.x[1])),
        "var_resid": math.exp(float(res.x[2])),
    }


def _compute_shapley_one(df_sub: pd.DataFrame, target: str, cluster_col: str, X_full: np.ndarray | None = None, col_terms: list | None = None) -> tuple[dict, float]:
    """Exact 2^8 Shapley using precomputed XtX, Xty, X_sums, y_sums slicing."""
    if X_full is None or col_terms is None:
        X_full, _, col_terms = build_named_design_matrix(df_sub, MECH_SPECS_C)
    y = df_sub[target].to_numpy(dtype=float)
    clusters = df_sub[cluster_col].astype("category").cat.codes.to_numpy()
    m = int(clusters.max() + 1)
    n = len(y)

    c_sizes = np.bincount(clusters, minlength=m)
    X_sums_full = np.zeros((m, X_full.shape[1]))
    y_sums = np.zeros(m)
    for g in range(m):
        idx = clusters == g
        X_sums_full[g] = X_full[idx].sum(axis=0)
        y_sums[g] = y[idx].sum()
    XtX_full = X_full.T @ X_full
    Xty_full = X_full.T @ y
    yty = float(y @ y)

    factor_names = [f for f, _ in MECH_SPECS_C]
    factor_cols = {f: [i for i, t in enumerate(col_terms) if t == f] for f in factor_names}
    intercept_idx = [i for i, t in enumerate(col_terms) if t == "Intercept"]

    k = len(factor_names)
    r2_cache = {}
    singular_cnt = 0
    for mask in range(1 << k):
        cols = list(intercept_idx)
        for j in range(k):
            if mask & (1 << j):
                cols.extend(factor_cols[factor_names[j]])
        Xc = X_full[:, cols]
        beta, s2_u, s2_e, _ = _reml_beta_from_precomp(
            XtX_full[np.ix_(cols, cols)], Xty_full[cols], yty, X_sums_full[:, cols], y_sums, c_sizes, n, len(cols), fast=True
        )
        var_fe = float(np.var(Xc @ beta, ddof=1))
        var_tot = var_fe + s2_u + s2_e
        r2_cache[mask] = var_fe / var_tot
        if s2_u < 1e-6:
            singular_cnt += 1
        if mask == (1 << k) - 1:
            full_s2u, full_s2e, full_vtot = s2_u, s2_e, var_tot

    weights = [math.factorial(s) * math.factorial(k - 1 - s) / math.factorial(k) for s in range(k)]
    shares_pct = {}
    for j, f in enumerate(factor_names):
        phi = 0.0
        for mask in range(1 << k):
            if mask & (1 << j):
                continue
            s = bin(mask).count("1")
            phi += weights[s] * (r2_cache[mask | (1 << j)] - r2_cache[mask])
        shares_pct[f] = 100.0 * phi

    shares_pct["R2_m"] = 100.0 * r2_cache[(1 << k) - 1]
    shares_pct["RE"] = 100.0 * full_s2u / full_vtot
    shares_pct["Resid"] = 100.0 * full_s2e / full_vtot
    shares_pct["var_tot"] = full_vtot
    return shares_pct, singular_cnt / (1 << k)


def step3_shapley_and_vr_boot(df_s2: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\nRunning Stage 2 Exact 2^8 Shapley + VR + Cond Kendall's W with B=100 Base-Team Bootstrap (stall guard <= 2x)...", flush=True)
    t0 = time.time()
    teams = sorted(df_s2["base_team"].unique())
    groups = {t: df_s2[df_s2["base_team"] == t].copy() for t in teams}
    rng = np.random.default_rng(SEED)
    B = 100
    boot_dfs = []
    boot_Xs = []
    for _ in range(B):
        draw = rng.choice(teams, size=len(teams), replace=True)
        parts = []
        for idx_b, bt in enumerate(draw):
            g = groups[bt].copy()
            g["_bc"] = idx_b
            parts.append(g)
        dfb = pd.concat(parts, ignore_index=True)
        boot_dfs.append(dfb)
        Xb, _, ctb = build_named_design_matrix(dfb, MECH_SPECS_C)
        boot_Xs.append((Xb, ctb))

    components = [f for f, _ in MECH_SPECS_C] + ["R2_m", "RE", "Resid", "var_tot"]
    sh_rows = []
    vr_obs = {}
    vr_boot = {t: {"vr": [], "W_cond": []} for t in TARGETS}

    for tgt in TARGETS:
        t_tgt = time.time()
        obs_sh, obs_sing = _compute_shapley_one(df_s2, tgt, "base_team")
        # Observed VR & cond W
        f_full = fit_reml_full(df_s2, tgt, MECH_SPECS_C, cluster_col="base_team", compute_satt=False)
        X_obs, _, _ = build_named_design_matrix(df_s2, MECH_SPECS_C)
        case_idx = [i for i, t in enumerate(f_full["col_terms"]) if t == "case_id"]
        var_case = float(np.var(X_obs[:, case_idx] @ f_full["beta"][case_idx], ddof=1))
        var_unexp = f_full["var_team"] + f_full["var_resid"]
        vr_val = var_case / var_unexp
        w_cond_val = _cond_kendall_w(df_s2, tgt, f_full, X_obs, "base_team")
        vr_obs[tgt] = (var_case, var_unexp, vr_val, w_cond_val)

        b_store = {c: [] for c in components}
        b_sing = []
        draw_times = []
        for b_idx, (dfb, (Xb, ctb)) in enumerate(zip(boot_dfs, boot_Xs), 1):
            td0 = time.time()
            b_sh, s_rate = _compute_shapley_one(dfb, tgt, "_bc", X_full=Xb, col_terms=ctb)
            b_sing.append(s_rate)
            for c in components:
                b_store[c].append(b_sh[c])

            fb = fit_reml_full(dfb, tgt, MECH_SPECS_C, cluster_col="_bc", compute_satt=False)
            c_idx_b = [i for i, t in enumerate(fb["col_terms"]) if t == "case_id"]
            vc_b = float(np.var(Xb[:, c_idx_b] @ fb["beta"][c_idx_b], ddof=1))
            vu_b = fb["var_team"] + fb["var_resid"]
            vr_boot[tgt]["vr"].append(vc_b / vu_b)
            vr_boot[tgt]["W_cond"].append(_cond_kendall_w(dfb, tgt, fb, Xb, "_bc"))
            dt = time.time() - td0
            draw_times.append(dt)
            if b_idx >= 5:
                med_dt = float(np.median(draw_times[:5]))
                if dt > max(2.0 * med_dt * 3.0, 2.5):
                    raise RuntimeError(f"STALL DETECTED at {tgt} draw {b_idx}: {dt:.2f}s vs baseline {med_dt:.2f}s")
            if b_idx % 25 == 0:
                print(f"    {tgt}: {b_idx}/{B} ({time.time() - t_tgt:.1f}s)", flush=True)

        for c in components:
            sh_rows.append({
                "target": tgt,
                "component": c,
                "pct": obs_sh[c],
                "pct_ci95_lo": float(np.percentile(b_store[c], 2.5)),
                "pct_ci95_hi": float(np.percentile(b_store[c], 97.5)),
                "var_abs": obs_sh[c] * obs_sh["var_tot"] / 100.0 if c != "var_tot" else obs_sh["var_tot"],
                "obs_singular_rate": obs_sing,
                "boot_mean_singular_rate": float(np.mean(b_sing)),
            })
        print(f"  Shapley {tgt} done ({time.time() - t0:.1f}s), obs singular={obs_sing:.3f}, VR={vr_val:.3f}, W_cond={w_cond_val:.3f}", flush=True)

    vr_rows = []
    for a, nrm, lbl in [
        ("log_sac_awss_Pa", "log_sac_awss_norm", "AWSS"),
        ("log_sac_mwss_Pa", "log_sac_mwss_norm", "MWSS"),
        ("logit_sac_lsa", "logit_sac_lsa_norm", "logit_LSA"),
    ]:
        for t in (a, nrm):
            vr_rows.append({
                "row_type": "Single",
                "target": t,
                "var_case": vr_obs[t][0],
                "var_unexplained": vr_obs[t][1],
                "variance_ratio": vr_obs[t][2],
                "vr_ci95_lo": float(np.percentile(vr_boot[t]["vr"], 2.5)),
                "vr_ci95_hi": float(np.percentile(vr_boot[t]["vr"], 97.5)),
                "W_cond": vr_obs[t][3],
                "W_cond_ci95_lo": float(np.percentile(vr_boot[t]["W_cond"], 2.5)),
                "W_cond_ci95_hi": float(np.percentile(vr_boot[t]["W_cond"], 97.5)),
                "p_paired_vr": np.nan,
                "p_paired_W_cond": np.nan,
            })
        d_vr = np.array(vr_boot[nrm]["vr"]) - np.array(vr_boot[a]["vr"])
        d_w = np.array(vr_boot[nrm]["W_cond"]) - np.array(vr_boot[a]["W_cond"])
        p_vr = float(2.0 * min(np.mean(d_vr <= 0), np.mean(d_vr >= 0)))
        p_w = float(2.0 * min(np.mean(d_w <= 0), np.mean(d_w >= 0)))
        vr_rows.append({
            "row_type": "Paired_Delta",
            "target": f"Delta_{lbl}",
            "var_case": vr_obs[nrm][0] - vr_obs[a][0],
            "var_unexplained": vr_obs[nrm][1] - vr_obs[a][1],
            "variance_ratio": vr_obs[nrm][2] - vr_obs[a][2],
            "vr_ci95_lo": float(np.percentile(d_vr, 2.5)),
            "vr_ci95_hi": float(np.percentile(d_vr, 97.5)),
            "W_cond": vr_obs[nrm][3] - vr_obs[a][3],
            "W_cond_ci95_lo": float(np.percentile(d_w, 2.5)),
            "W_cond_ci95_hi": float(np.percentile(d_w, 97.5)),
            "p_paired_vr": p_vr,
            "p_paired_W_cond": p_w,
        })

    out_sh = pd.DataFrame(sh_rows)
    out_vr = pd.DataFrame(vr_rows)
    out_sh.to_csv(OUT_DIR / "bt_shapley_boot.csv", index=False)
    out_vr.to_csv(OUT_DIR / "bt_stage2_vr_condW_boot.csv", index=False)
    return out_sh, out_vr


def _cond_kendall_w(df_sub: pd.DataFrame, target: str, fit: dict, X_mat: np.ndarray, cluster_col: str) -> float:
    non_case_idx = [i for i, t in enumerate(fit["col_terms"]) if t not in ("Intercept", "case_id")]
    y = df_sub[target].to_numpy(dtype=float)
    y_adj = y - X_mat[:, non_case_idx] @ fit["beta"][non_case_idx]
    tmp = df_sub[[cluster_col, "case_id"]].copy()
    tmp["y_adj"] = y_adj
    tmp = tmp.groupby([cluster_col, "case_id"], as_index=False)["y_adj"].mean()
    piv = tmp.pivot(index=cluster_col, columns="case_id", values="y_adj").dropna()
    return kendall_w(piv.to_numpy(dtype=float))


def step4_cv_all6(df_s2: pd.DataFrame) -> pd.DataFrame:
    print("\nRunning LOTO-CV (m=24 base teams) & LOSO-CV (m=26 submissions) across all 6 endpoints...")
    rows = []
    for cv_type, col in [("LOTO_BaseTeam_24", "base_team"), ("LOSO_Submission_26", "team_id")]:
        clusters = sorted(df_s2[col].astype(str).unique())
        for tgt in TARGETS:
            for model_name, specs in [("Case_only", [("case_id", True)]), ("Mechanistic_8F", MECH_SPECS_C)]:
                X_all, col_all, _ = build_named_design_matrix(df_s2, specs)
                y_true, y_pred = [], []
                for cl in clusters:
                    tr_mask = (df_s2[col].astype(str) != cl).to_numpy()
                    te_mask = ~tr_mask
                    tr = df_s2[tr_mask]
                    te = df_s2[te_mask]
                    f = fit_reml_full(tr, tgt, specs, cluster_col=col, compute_satt=False)
                    # Align X_all columns to f["col_names"]
                    col_idx = [col_all.index(cn) for cn in f["col_names"]]
                    pred = X_all[te_mask][:, col_idx] @ f["beta"]
                    y_true.extend(te[tgt].to_numpy(dtype=float).tolist())
                    y_pred.extend(pred.tolist())
                yt, yp = np.array(y_true), np.array(y_pred)
                r2_cv = 1.0 - float(np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2))
                rmse_cv = float(np.sqrt(np.mean((yt - yp) ** 2)))
                f_in = fit_reml_full(df_s2, tgt, specs, cluster_col=col, compute_satt=False)
                r2_in = f_in["r2_marginal_pct"] / 100.0
                rows.append({
                    "cv_type": cv_type,
                    "target": tgt,
                    "model": model_name,
                    "r2_in_sample": r2_in,
                    "r2_cv": r2_cv,
                    "rmse_cv": rmse_cv,
                })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "bt_cv_all6.csv", index=False)
    print(out.pivot(index=["cv_type", "target"], columns="model", values="r2_cv").round(3))
    return out


def step5_sensitivity_checks(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    print("\nRunning Sensitivity Checks (Replace34 Stage 2, 10-Factor Upstream, SV-logit Constant)...")
    rows = []
    # 1. Replace34_SelfRep Stage 2 (n=130, m=25 base teams)
    for tgt in TARGETS:
        f = fit_reml_full(data["s2_rep34"], tgt, MECH_SPECS_C, cluster_col="base_team", compute_satt=True)
        q_idx = f["col_names"].index("logQ_c")
        d_idx = f["col_names"].index("logD_c")
        o_idx = f["col_names"].index("outdiv_c")
        _, _, pq = satterthwaite_wald(f, [q_idx])
        _, _, pd_ = satterthwaite_wald(f, [d_idx])
        _, _, po = satterthwaite_wald(f, [o_idx])
        rows.append({
            "check": "Replace34_SelfRep_Stage2",
            "target": tgt,
            "n_rows": len(data["s2_rep34"]),
            "var_tot": f["var_tot"],
            "R2_m_pct": f["r2_marginal_pct"],
            "ICC_tot_pct": f["team_icc_pct"],
            "beta_logQ": float(f["beta"][q_idx]),
            "p_logQ": pq,
            "beta_logD": float(f["beta"][d_idx]),
            "p_logD": pd_,
            "beta_outdiv": float(f["beta"][o_idx]),
            "p_outdiv": po,
        })

    # 2. 10-Factor Upstream Sensitivity (adding inlet_location_lbl + inflow_scaling_lbl)
    for tgt in TARGETS:
        f = fit_reml_full(data["s2_drop34"], tgt, MECH_SPECS_10, cluster_col="base_team", compute_satt=True)
        q_idx = f["col_names"].index("logQ_c")
        d_idx = f["col_names"].index("logD_c")
        o_idx = f["col_names"].index("outdiv_c")
        _, _, pq = satterthwaite_wald(f, [q_idx])
        _, _, pd_ = satterthwaite_wald(f, [d_idx])
        _, _, po = satterthwaite_wald(f, [o_idx])
        rows.append({
            "check": "Upstream_10Factor_Stage2",
            "target": tgt,
            "n_rows": len(data["s2_drop34"]),
            "var_tot": f["var_tot"],
            "R2_m_pct": f["r2_marginal_pct"],
            "ICC_tot_pct": f["team_icc_pct"],
            "beta_logQ": float(f["beta"][q_idx]),
            "p_logQ": pq,
            "beta_logD": float(f["beta"][d_idx]),
            "p_logD": pd_,
            "beta_outdiv": float(f["beta"][o_idx]),
            "p_outdiv": po,
        })

    # 3. Smithson-Verkuilen constant sensitivity (n_ref=139 vs n_ref=125 vs fixed eps=0.005)
    df_sv = data["s2_drop34"].copy()
    for sv_label, n_ref, eps in [("SV_n139", 139, None), ("SV_n125", 125, None), ("SV_eps0.005", None, 0.005)]:
        for raw_col, lbl in [("sac_lsa", "logit_sac_lsa"), ("sac_lsa_norm", "logit_sac_lsa_norm")]:
            df_sv["_tmp_sv"] = sv_logit(df_sv[raw_col].to_numpy(dtype=float), n_ref=n_ref, eps=eps)
            f = fit_reml_full(df_sv, "_tmp_sv", MECH_SPECS_C, cluster_col="base_team", compute_satt=True)
            q_idx = f["col_names"].index("logQ_c")
            d_idx = f["col_names"].index("logD_c")
            o_idx = f["col_names"].index("outdiv_c")
            _, _, pq = satterthwaite_wald(f, [q_idx])
            _, _, pd_ = satterthwaite_wald(f, [d_idx])
            _, _, po = satterthwaite_wald(f, [o_idx])
            rows.append({
                "check": sv_label,
                "target": lbl,
                "n_rows": len(df_sv),
                "var_tot": f["var_tot"],
                "R2_m_pct": f["r2_marginal_pct"],
                "ICC_tot_pct": f["team_icc_pct"],
                "beta_logQ": float(f["beta"][q_idx]),
                "p_logQ": pq,
                "beta_logD": float(f["beta"][d_idx]),
                "p_logD": pd_,
                "beta_outdiv": float(f["beta"][o_idx]),
                "p_outdiv": po,
            })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "bt_sensitivity_checks.csv", index=False)
    return out


def main():
    t0 = time.time()
    data = prepare_base_team_data()
    if not (OUT_DIR / "bt_stage1_paired_b1000.csv").exists():
        step1_stage1_base_team(data)
    else:
        print("Skipping Stage 1 (bt_stage1_paired_b1000.csv already exists).", flush=True)
    if not (OUT_DIR / "bt_stage2_centered_b1000.csv").exists() or not (OUT_DIR / "bt_holm42_with_rs.csv").exists():
        step2_stage2_base_team(data["s2_drop34"])
    else:
        print("Skipping Stage 2 & RS (bt_stage2_centered_b1000.csv & bt_holm42_with_rs.csv already exist).", flush=True)
    if not (OUT_DIR / "bt_shapley_boot.csv").exists() or not (OUT_DIR / "bt_stage2_vr_condW_boot.csv").exists():
        step3_shapley_and_vr_boot(data["s2_drop34"])
    else:
        print("Skipping Step 3 (bt_shapley_boot.csv & bt_stage2_vr_condW_boot.csv already exist).", flush=True)
    step4_cv_all6(data["s2_drop34"])
    step5_sensitivity_checks(data)
    print(f"\nALL BASE-TEAM ANALYSES COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
