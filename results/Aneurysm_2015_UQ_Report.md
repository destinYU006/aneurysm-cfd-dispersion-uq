# Quantitative Uncertainty Decomposition of the 2015 International Aneurysm CFD Challenge: Technical Verification Report

## 1. Executive Summary and Verification Scope

This technical report documents the complete, audited statistical re-analysis of the 2015 International Aneurysm CFD Challenge benchmark (`DOI: 10.6084/m9.figshare.6383516`) [1, 2]. Using the official organizer summary tables (`rawdata.xlsx`, 28 submissions across 5 MCA bifurcation aneurysm cases, total `n = 139` case-submission rows), we quantify how inter-submission variability in sac-averaged wall shear stress (`Sac AWSS`), sac-maximum WSS (`Sac MWSS`), low shear area (`Sac LSA`), and their parent-artery normalized counterparts (`Sac AWSS*`, `Sac MWSS*`, `Sac LSA*`) partitions into physical inflow/geometric drivers, CFD modeling protocol choices, latent between-submission variation, and within-submission residual scatter.

Key audited findings across all cohorts and endpoints:
1. **Missingness Matrix & Submission 34 Audit**: Direct inspection of `rawdata.xlsx` confirms that `MCA Calculated WSS` is the exact denominator of `Sac AWSS*` and `Sac MWSS*` and the reference threshold for `Sac LSA*`. Accounting for missing rows reconciles all sample sizes (`140` potential rows: `Submission 20` lacks `Case 5`, giving `n = 139`, `28` clusters in Stage 1; `Submission 21` lacks flow/outflow division on all `5` cases and `Submission 24` lacks them on `Case 2–5`, giving `n = 130`, `27` clusters in Stage 2 Full and `n = 125`, `26` clusters after excluding `Submission 34`). In `Submission 34`, `MCA Calculated WSS` (`3.34 to 4.60 Pa`, lower end of cohort) is paired with organizer-integrated `Sac AWSS` (`0.003 to 0.032 Pa`), `71.3x to 739.1x` (`1.85 to 2.87` orders) lower than self-reported `Sac AWSS` (`1.40 to 2.80 Pa`), yielding LOTO total log-variance ratios of `0.492` (Stage 1) and `0.360` (Stage 2) for `Sac AWSS`, and `0.378` and `0.312` for `Sac AWSS*`, versus `[0.937, 1.066]` across all other submissions.
2. **Stage 1 Unconditional Variance Partition & Paired Bootstrap (`B = 1000`)**: Excluding Submission 34, parent-artery normalization reduces 5-case mean semi-IQR dispersion from `±49.19%` (`Sac AWSS`) to `±21.71%` (`Sac AWSS*`). Paired cluster bootstrapping (`B = 1000`) confirms statistically significant `Case Anatomy` share gains in `Sac AWSS*` (`7.34%` to `25.23%`, `Δ = +17.89%`, `p < 0.001`; `Kendall's W = 0.325` to `0.594`, `p < 0.001`) and `logit(Sac LSA*)` (`19.67%` to `40.47%`, `Δ = +20.80%`, `p = 0.002`; `W = 0.423` to `0.664`, `p < 0.001`), whereas `Sac MWSS*` shows no significant `Case Anatomy` (`+2.12%`, `p = 0.462`) or `Kendall's W` (`p = 0.584`) gain. Across Stage 2 conditioned endpoints (`n = 125`), conditional `Kendall's W` increases from `0.635` (`AWSS`) to `0.673` (`AWSS*`) and `0.650` (`logit LSA`) to `0.741` (`logit LSA*`), while `Case`-to-unexplained SNR (`σ_case² / (σ_lab,cond² + σ_resid,cond²)`) rises in `AWSS*` (`0.476` to `0.646`) and `logit LSA*` (`0.750` to `1.294`) but falls in `MWSS*` (`0.293` to `0.165`).
3. **Stage 2 Mechanistic 8-Factor REML-Shapley Decomposition (`QC n = 125`, 26 submissions)**: Conditioning on 8 mechanistic and protocol predictors explains `R²_m = 81.65%` (`[78.57%, 90.93%]`) of total log-variance in `Sac AWSS`, `57.61%` (`[51.59%, 82.37%]`) in `Sac AWSS*`, `77.62%` in `Sac MWSS`, `40.58%` in `Sac MWSS*`, `72.57%` in `logit(Sac LSA)`, and `65.67%` in `logit(Sac LSA*)`. Under random-intercept REML-Shapley, inflow rate `log(Q)` accounts for `55.53%` (`σ² = 0.7383`) of total variance in `Sac AWSS` and `50.24%` (`0.4597`) in `Sac MWSS`, dropping to `16.01%` (`0.1159`) in `Sac AWSS*` and `7.18%` (`0.0281`) in `Sac MWSS*`. Under random-slope `log(Q)` REML-Shapley, `log(Q)` drops from `50.16%` (`AWSS`) to `10.89%` (`AWSS*`), while `Case Anatomy` rises from `10.67%` to `28.02%`.
4. **Fluid Mechanics, Dimensional Contrasts, & Student-`t` Robustness**: Adding `log(viscosity_cP)` (`3.5, 3.7, 4.0 cP`) raises `MCA Poiseuille WSS` `R²_m` to `99.999%` and `MCA Calculated WSS` `R²_m` to `85.01%` (`γ_logμ = 1.741 ± 0.712`, `p_F = 0.0244`), while `log(μ)` is non-significant across all six sac endpoints (`p_F = 0.174–0.921`). Dimensional contrast testing (`H0: β_logQ* + β_logD* = 0`) yields `+1.042 ± 0.534` (`p = 0.0538` in `AWSS*`) and `+1.131 ± 0.540` (`p = 0.0397` in `MWSS*`), indicating together with Mundlak (`β_within = 1.320` vs `β_between = 0.649`) that residual `log(Q)` sensitivity reflects submission-level confounding rather than pure `Re` physics. Heavy-tailed Student-`t` LMM (`ν_hat = 2.00–5.07`), random-slope LRTs (`AWSS* 2ΔLL = 20.88`, `p = 1.7e-5`), and `LSA` hurdle models confirm all core inferences.
5. **Holm-Bonferroni & Cluster-Bootstrap Calibration**: Across 42 non-case tests (`6 targets × 7 terms`), only `Inflow Rate Q`, `Parent Diameter D` (absolute metrics + `logit LSA` only), and `MCA Outflow Division` survive `p_Holm,42 < 0.05` with cluster-bootstrap 95% CIs excluding zero. `Temporal Scheme` on `MWSS`/`MWSS*` (`p_F = 0.0125`/`0.0305`; boot CIs `[-0.95, -0.08]` and `[-0.92, -0.07]`) does not survive `p_Holm,42` (`0.338`/`0.762`), and `Blood Rheology` and `Combined Experience` cross zero under `B = 500` submission-cluster bootstrap.

---

## 2. Dataset Audit and Predictor Structure

The public dataset (`rawdata.xlsx`) contains 28 submissions (`27` complete across all 5 cases; `Submission 33` omits Case 5, giving `n = 139`). Complete hemodynamic inflow/outflow predictors are available for 27 submissions (`n = 130`, `Full_n130`) and 26 submissions after excluding Submission 34 (`n = 125`, `QC_Drop34_n125`). Grouping by base team (`QC_BaseTeam_m24`, 24 clusters) evaluates robustness to related sub-teams.

### 2.1 Category Sample Sizes and Reynolds Number Distribution
- **Temporal Scheme**: Steady `16` vs Pulsatile `12` (All `n = 28`); Steady `15` vs Pulsatile `11` (`QC n = 26`).
- **Outflow BC**: Zero Pressure `18`, Murray's Cube Law `5`, Other `5` (All `n = 28`); `17`, `5`, `4` (`QC n = 26`).
- **Blood Rheology**: Newtonian `24`, Non-Newtonian `4` (All `n = 28`); `23`, `3` (`QC n = 26`).
- **Combined Experience**: `0 (None) = 1`, `1 (Low) = 8`, `2 (Medium) = 13`, `3 (High) = 6` (All `n = 28`); `0 = 1`, `1 = 6`, `2 = 13`, `3 = 6` (`QC n = 26`).
- **Upstream Protocol Choices**: Inlet Location (MCA `18` vs ICA `10`; QC `16` vs `10`); Inflow Scaling (`Same_Vel = 10`, `Same_Flow = 7`, `Other = 5`, `Same_WSS = 4`, `Same_Re = 2`; QC `9, 6, 5, 4, 2`).
- **Parent MCA Reynolds Number**: `QC n = 125`: mean `342.5 ± 139.8`, median `333.9`, IQR `235.4 to 429.6`, range `81.4 to 698.1` (`Full n = 130`: mean `354.1 ± 149.0`, median `339.2`, IQR `242.8 to 439.9`, range `81.4 to 707.8`).

### 2.2 Collinearity, Predictor Variance, and Upstream Mediation
Case-demeaned predictors in `QC n = 125` exhibit near-orthogonality: `VIF = 1.021` (`log Q`), `1.016` (`log D`), and `1.017` (`MCA Outflow Division`), with pairwise case-demeaned correlations `|r| <= 0.109` (`r = -0.103` between `log Q` and `log D`, `r = 0.109` between `log Q` and `outdiv`, `r = -0.081` between `log D` and `outdiv`). Unconditional REML variance decomposition of the predictors themselves shows:
- `log(Q)` (`var_tot = 0.1840`): `1.91%` Case Anatomy, `76.17%` Between-Submission ICC, `21.91%` Within-Submission.
- `log(D)` (`var_tot = 0.0099`): `33.45%` Case Anatomy, `16.35%` Between-Submission ICC, `50.20%` Within-Submission.
- `MCA Outflow Division` (`var_tot = 0.0116`): `36.26%` Case Anatomy, `3.74%` Between-Submission ICC, `60.00%` Within-Submission.
Adding upstream choices (`Inlet Location` + `Inflow Scaling`) to `log(Q)` explains `24.09%` (`R²_m`) of `log(Q)` variance, lowering remaining submission ICC in `log(Q)` from `76.17%` to `58.07%`.

---

## 3. Dispersion, Stage 1 REML, and Direct Parent WSS Audit

### 3.1 Five-Case Dispersion Summary
Across the five MCA cases:
- **Full cohort (`n = 27.8`)**: `Sac AWSS` mean IQR/median `104.79%` (semi-IQR `±52.39%`, range `±38.51%` to `±60.69%`, CV `81.83%`); `Sac AWSS*` `45.54%` (semi-IQR `±22.77%`, range `±15.38%` to `±29.94%`, all `< ±30%`, CV `49.85%`); `Sac MWSS` `117.97%` (semi-IQR `±58.98%`, CV `76.37%`); `Sac MWSS*` `56.53%` (semi-IQR `±28.26%`, range `±19.31%` to `±33.54%`, CV `48.05%`); `Sac LSA` mean raw IQR `0.135`; `Sac LSA*` `0.160`.
- **QC cohort (`n = 26.8`)**: `Sac AWSS` mean IQR/median `98.38%` (semi-IQR `±49.19%`, CV `78.03%`); `Sac AWSS*` `43.43%` (semi-IQR `±21.71%`, range `±13.83%` to `±30.09%`, CV `45.05%`); `Sac MWSS` `107.60%` (semi-IQR `±53.80%`, CV `73.02%`); `Sac MWSS*` `55.92%` (semi-IQR `±27.96%`, range `±18.76%` to `±34.53%`, CV `44.51%`); `Sac LSA` mean raw IQR `0.118`; `Sac LSA*` `0.153`.
- **QC predictors**: `MCA Diameter` semi-IQR `±4.96%` (CV `8.55%`), `MCA Flow Rate` `±25.52%` (CV `39.23%`), `MCA Outflow Division` `±8.33%` (CV `12.77%`).

### 3.2 Stage 1 Unconditional Variance Components (with 95% Cluster-Bootstrap CIs)
Stage 1 (`y ~ C(case_id) + (1 | submission_id)`) consumes zero submission-level degrees of freedom:
- `Sac AWSS`: Full (`n = 139`) `var_tot = 2.479 [0.727, 4.812]`, `Case = 3.43% [1.78%, 14.89%]`, `ICC = 80.05% [49.93%, 90.11%]`, `Resid = 16.52%`; QC (`n = 134`) `var_tot = 1.219 [0.627, 1.864]`, `Case = 7.34% [4.64%, 17.23%]`, `ICC = 61.43% [44.17%, 69.81%]`, `Resid = 31.23%`; `Replace34_SelfRep` (`n = 139`) `var_tot = 1.181`, `Case = 7.09%`, `ICC = 61.38%`.
- `Sac AWSS*`: Full `var_tot = 1.620 [0.372, 3.441]`, `Case = 8.85% [3.48%, 49.13%]`, `ICC = 74.86% [18.14%, 87.45%]`; QC `var_tot = 0.612 [0.338, 0.926]`, `Case = 25.23% [12.66%, 53.75%]`, `ICC = 38.98% [15.43%, 54.49%]`, `Resid = 35.79%`; `Replace34_SelfRep` `var_tot = 0.596`, `Case = 23.44%`, `ICC = 38.74%`.
- `Sac MWSS` (`QC`): `var_tot = 0.867 [0.555, 1.218]`, `Case = 11.88% [7.69%, 20.19%]`, `ICC = 53.15% [38.51%, 62.51%]`, `Resid = 34.97%`.
- `Sac MWSS*` (`QC`): `var_tot = 0.331 [0.208, 0.509]`, `Case = 13.99% [7.86%, 29.08%]`, `ICC = 27.43% [6.11%, 38.17%]`, `Resid = 58.57%`.
- `logit(Sac LSA)` (`QC`): `var_tot = 5.221 [3.175, 6.930]`, `Case = 19.65% [10.44%, 39.65%]`, `ICC = 47.59% [20.63%, 61.02%]`, `Resid = 32.76%`.
- `logit(Sac LSA*)` (`QC`): `var_tot = 4.439 [3.371, 5.550]`, `Case = 40.45% [24.09%, 63.50%]`, `ICC = 30.35% [9.73%, 46.36%]`, `Resid = 29.20%`.

### 3.3 Direct Parent WSS Audit
Fitting the Stage 2 LMM directly to `log(MCA Poiseuille WSS)`, `log(MCA Calculated WSS)`, and `log(MCA WSS Ratio)` (`QC n = 125`):
- `log(MCA Poiseuille WSS)`: `R²_m = 99.75%`, `ICC = 0.25%`, `γ(log Q) = 1.000 ± 0.0001`, `γ(log D) = -3.000 ± 0.0003`.
- `log(MCA Calculated WSS)`: `var_tot = 0.4065`, `var_lab = 0.0447`, `var_resid = 0.0279`, `R²_m = 82.14%`, `ICC = 10.99%`, `γ(log Q) = 1.111 ± 0.072` (`p_F = 2.47e-28`), `γ(log D) = -2.724 ± 0.235` (`p_F = 2.64e-20`), `γ(outdiv) = 0.214 ± 0.203` (`p_F = 0.2945`), `γ(Non-Newt) = -0.357 ± 0.170` (`p_F = 0.0480`).
- `log(MCA WSS Ratio)`: `var_tot = 0.0932`, `var_lab = 0.0337` (`ICC = 36.10%`), `var_resid = 0.0281`, `R²_m = 33.71%`, `γ(log Q) = 0.141 ± 0.070` (`p_F = 0.0459`), `γ(Non-Newt) = -0.297 ± 0.151` (`p_F = 0.0621`). This unmodeled parent-trunk ratio variance explains why Stage 2 conditional `var_lab|X` rises slightly from `0.129` (`AWSS`) to `0.172` (`AWSS*`) and `0.078` (`MWSS`) to `0.088` (`MWSS*`), while `var_resid|X` rises from `0.115` to `0.135` (`AWSS*`) and `0.127` to `0.144` (`MWSS*`, `36.89%` of total variance).

---

## 4. Stage 2 Mechanistic Mixed-Effects and 8-Factor Shapley Decomposition

All Stage 2 models (`QC n = 125`, `p = 13` fixed parameters across 26 submissions) were verified for Woodbury vs dense Cholesky REML equivalence (`< 1e-8`, observed max diff `< 3e-12`), Satterthwaite Wald F-tests, 42-test Holm-Bonferroni correction (`p_Holm,42`), and `B = 500` submission-cluster bootstrap (`B_valid = 500/500` for VC and continuous slopes; `479/500` for `Rheology`; `493/500` for `Outflow_BC[Other]`).

### 4.1 Exact 8-Factor REML-Shapley Decomposition (`QC n = 125`)
Each column sums exactly to `100.00%` (`var_tot_full` in `σ²` units):

| Component | `AWSS` (`σ²=1.329`) | `AWSS*` (`σ²=0.724`) | `MWSS` (`σ²=0.915`) | `MWSS*` (`σ²=0.391`) | `logit LSA` (`σ²=5.691`) | `logit LSA*` (`σ²=4.735`) |
|---|---|---|---|---|---|---|
| Case Anatomy | 8.73% (0.1161) | 27.40% (0.1984) | 6.55% (0.0600) | 9.81% (0.0384) | 20.57% (1.1704) | 44.43% (2.1036) |
| Inflow Rate `log(Q)` | 55.53% (0.7383) | 16.01% (0.1159) | 50.24% (0.4597) | 7.18% (0.0281) | 39.14% (2.2275) | 11.86% (0.5616) |
| Parent Diameter `log(D)` | 3.63% (0.0483) | 0.18% (0.0013) | 6.43% (0.0588) | 0.47% (0.0018) | 2.95% (0.1679) | 0.13% (0.0061) |
| MCA Outflow Division | 1.03% (0.0137) | 3.07% (0.0222) | 3.46% (0.0316) | 11.41% (0.0447) | 1.67% (0.0950) | 3.12% (0.1479) |
| Temporal Scheme | 0.82% (0.0109) | 1.28% (0.0092) | 1.71% (0.0156) | 5.57% (0.0218) | 0.71% (0.0405) | 0.54% (0.0258) |
| Outflow BC | 4.66% (0.0619) | 5.35% (0.0387) | 2.80% (0.0257) | 2.55% (0.0100) | 3.31% (0.1883) | 3.75% (0.1778) |
| Blood Rheology | 6.63% (0.0881) | 3.54% (0.0256) | 5.79% (0.0530) | 2.17% (0.0085) | 4.08% (0.2325) | 1.51% (0.0716) |
| Combined Experience | 0.61% (0.0081) | 0.80% (0.0058) | 0.65% (0.0059) | 1.41% (0.0055) | 0.14% (0.0082) | 0.32% (0.0151) |
| **Marginal `R²_m` (Fixed Total)** | **81.65% (1.0854)** | **57.61% (0.4173)** | **77.62% (0.7103)** | **40.58% (0.1588)** | **72.57% (4.1303)** | **65.67% (3.1096)** |
| Between-Sub. RE (`σ_lab,cond²`) | 9.67% (0.1285) | 23.71% (0.1717) | 8.49% (0.0777) | 22.53% (0.0882) | 14.06% (0.8000) | 15.05% (0.7127) |
| Within-Sub. Residual (`σ_resid,cond²`) | 8.68% (0.1154) | 18.68% (0.1353) | 13.89% (0.1271) | 36.89% (0.1444) | 13.37% (0.7608) | 19.27% (0.9125) |

### 4.2 GLS Fixed-Effect Slopes, Satterthwaite Wald F, Holm-42, and Sensitivity Checks
- **Inflow Rate `log(Q)`**: `AWSS` `2.175 ± 0.140` (boot `[1.72, 2.63]`, `p_Holm,42 = 1.04e-25`); `AWSS*` `1.064 ± 0.155` (`[0.56, 1.56]`, `p_Holm,42 = 2.38e-8`); `MWSS` `1.711 ± 0.134` (`[1.35, 2.05]`, `p_Holm,42 = 1.91e-18`); `MWSS*` `0.550 ± 0.142` (`[0.15, 0.92]`, `p_Holm,42 = 0.0078`); `logit(LSA)` `-3.915 ± 0.357` (`[-4.85, -2.72]`, `p_Holm,42 = 1.24e-16`); `logit(LSA*)` `-2.201 ± 0.373` (`[-3.19, -1.09]`, `p_Holm,42 = 3.20e-6`).
- **Parent Diameter `log(D)`**: `AWSS` `-2.780 ± 0.474` (`[-3.63, -1.99]`, `p_Holm,42 = 1.95e-6`); `AWSS*` `-0.022 ± 0.515` (`[-0.66, 0.61]`, `p_F = 0.9659`, TOST `|β| < 1.0`: `p = 0.0301`, min 90% equiv margin `0.876`); `MWSS` `-2.258 ± 0.486` (`[-3.39, -1.31]`, `p_Holm,42 = 0.0003`); `MWSS*` `+0.581 ± 0.518` (`[-0.47, 1.51]`, `p_F = 0.2646`, TOST `|β| < 1.0`: `p = 0.2101`); `logit(LSA)` `4.488 ± 1.213` (`[1.83, 6.78]`, `p_Holm,42 = 0.0104`); `logit(LSA*)` `1.409 ± 1.315` (`[-1.35, 3.40]`, `p_F = 0.2862`).
- **MCA Outflow Division**: `AWSS` `-1.532 ± 0.410` (`p_Holm,42 = 0.0098`); `AWSS*` `-1.750 ± 0.445` (`[-2.42, -1.00]`, `p_Holm,42 = 0.0052`); `MWSS` `-1.838 ± 0.427` (`p_Holm,42 = 0.0013`); `MWSS*` `-2.074 ± 0.455` (`[-3.11, -1.10]`, `p_Holm,42 = 0.0005`); `logit(LSA)` `3.811 ± 1.053` (`p_Holm,42 = 0.0131`); `logit(LSA*)` `4.247 ± 1.148` (`p_Holm,42 = 0.0104`).
- **Modeling Protocol Terms**:
  - `Temporal Scheme (Steady vs Pulsatile)`: `MWSS` `-0.474 ± 0.175` (boot `[-0.95, -0.08]`, `p_F = 0.0125`, `p_Holm,42 = 0.3381`); `MWSS*` `-0.430 ± 0.186` (`[-0.92, -0.07]`, `p_F = 0.0305`, `p_Holm,42 = 0.7619`); non-significant for `AWSS` (`p_F = 0.0976`), `AWSS*` (`0.1734`), `logit(LSA)` (`0.1981`), `logit(LSA*)` (`0.4025`).
  - `Blood Rheology (Non-Newt vs Newt, n=3 vs 23)`: `AWSS` `-0.793 ± 0.296` (boot `[-1.76, +0.58]`, `p_F = 0.0143`, `p_Holm,42 = 0.3731`); `MWSS` `-0.566 ± 0.247` (`[-1.24, +0.29]`, `p_F = 0.0326`, `p_Holm,42 = 0.7619`); attenuated under normalization (`AWSS* p_F = 0.2126`, `MWSS* p_F = 0.3931`).
  - `Outflow BC` (`p_F = 0.0686` on `AWSS`, `0.2901` on `AWSS*`, `0.3494` on `MWSS`, `0.7464` on `MWSS*`) and `Combined Experience` (ordinal `AWSS p_F = 0.0453`, boot `[-0.16, +0.48]`, `p_Holm,42 = 0.9972`; categorical 2-df `p_F = 0.059 to 0.279`).
- **LOSO-CV, Mundlak, Upstream-Only, and Base-Team Checks**: Leave-One-Submission-Out CV (`QC n = 125`) yields out-of-sample `R² = 0.639` (`AWSS`, in-sample `0.836`) and `0.186` (`AWSS*`, in-sample `0.590`) for our 8-factor mechanistic model (`p = 13`), versus severe overfitting (`cv R² = -4.825` for `AWSS`, `-3.562` for `AWSS*`) for a full questionnaire model (`p = 25`). Mundlak decomposition confirms `log(Q)` acts strongly within-submission (`2.348 ± 0.174` vs between `1.942 ± 0.277` in `AWSS`; `1.320 ± 0.188` vs `0.649 ± 0.260` in `AWSS*`). Replacing `log(Q)`/`log(D)`/`outdiv` with upstream protocol choices (`Inlet Location` + `Inflow Scaling`) captures `R²_m = 38.5%` (`ICC = 37.0%`) for `AWSS` and `47.7%` (`ICC = 19.3%`) for `AWSS*`. Grouping by base team (`m = 24`) reproduces `AWSS` (`R²_m = 81.53%`, `ICC = 9.92%`) and `AWSS*` (`R²_m = 56.96%`, `ICC = 25.20%`).

---

## 5. Additional Post-Review Verification Audits (`checklist_*.csv`)

1. **Stage 2 Conditional `Kendall's W` and `Case`-to-Unexplained SNR (`checklist_stage2_snr_condW.csv`)**:
   - `Sac AWSS` (`W_cond = 0.6347`, `SNR = 0.4760`) vs `Sac AWSS*` (`W_cond = 0.6729`, `SNR = 0.6463`).
   - `Sac MWSS` (`W_cond = 0.2479`, `SNR = 0.2927`) vs `Sac MWSS*` (`W_cond = 0.2594`, `SNR = 0.1651`).
   - `logit(Sac LSA)` (`W_cond = 0.6503`, `SNR = 0.7498`) vs `logit(Sac LSA*)` (`W_cond = 0.7406`, `SNR = 1.2943`).
   - While absolute conditional unexplained variance (`σ_lab,cond² + σ_resid,cond²`) increases under normalization (`0.244` to `0.307` in `AWSS*`, `+25.8%`; `0.205` to `0.233` in `MWSS*`, `+13.6%`), `AWSS*` and `logit(LSA*)` achieve higher anatomical SNR and conditional ranking concordance.
2. **42-Test Holm-Bonferroni Incorporating Random-Slope `log(Q)` (`checklist_holm42_with_rs.csv`)**:
   - Replacing fixed-slope `log(Q)` Wald `p_F` with Satterthwaite `df = 24` random-slope `p_RS` preserves significance for `AWSS` (`p_Holm,42 = 8.88e-11`), `AWSS*` (`0.00492`), `MWSS` (`2.15e-10`), `logit(LSA)` (`3.67e-8`), and `logit(LSA*)` (`0.00129`), whereas `MWSS*` becomes non-significant (`p_RS = 0.00393`, `p_Holm,42 = 0.1257`).
   - All `log(D)` (unnormalized: `AWSS 2.00e-6`, `MWSS 0.000362`, `logit LSA 0.01185`) and all six `MCA Outflow Division` tests (`0.000531–0.0151`) remain significant under `p_Holm,42 < 0.05`.
3. **Random-Slope `2^8` REML-Shapley (`checklist_rs_shapley_awss.csv`)**:
   - Under `log(Q)` random-slope REML (`AWSS var_tot = 1.1197`, `AWSS* var_tot = 0.5780`): `Case Anatomy` (`10.67%` to `28.02%`), `log(Q)` (`50.16%` to `10.89%`), `Between-Sub. RE` (`13.04%` to `30.00%`), and `Within-Sub. Residual` (`8.37%` to `18.90%`).
4. **Self-Reported vs Organizer `Sac AWSS` Audit (`rawdata.xlsx`)**:
   - Beyond `Submission 34` (`71.3x–739.1x`), `Submission 2` shows `rep/org` ratios of `0.077x–2.666x`, `Submission 37` shows `0.995x–1.841x`, and `Submission 38` has `NaN` for `reported_sac_awss_Pa`. All Stage 1–2 models analyze organizer-integrated values.

---

## 6. Base-Team Primary Re-Analysis, External Validation, and 24-Cluster Simulation (`bt_*.csv`)

1. **Base-Team Stage 1 & Stage 2 (`m = 25` Part 1, `m = 24` Part 2 in `Drop34`; `bt_stage1_paired_b1000.csv`, `bt_shapley_boot.csv`, `bt_stage2_vr_condW_boot.csv`)**:
   - Merging paired sub-teams (`19a/19b`, `35a/35b`) yields `AWSS -> AWSS*` Part 1 `Case` share `7.06% -> 24.67%` (`+17.61 pp [6.95, 36.44]`, `p < 0.002`), `Kendall's W = 0.349 -> 0.600` (`p < 0.002`); `MWSS*` `+2.25 pp` (`p = 0.438`), `W = 0.250 -> 0.286` (`p = 0.582`); `logit(LSA*)` `18.94% -> 39.60%` (`+20.67 pp`, `p < 0.002`), `W = 0.404 -> 0.642` (`p < 0.002`).
   - Part 2 `VR` (`σ_case² / (σ_team,cond² + σ_resid,cond²)`) increases significantly only for `logit(LSA*)` (`0.707 -> 1.184`, `p = 0.04`), not `AWSS*` (`0.532 -> 0.560`, `p = 0.88`) or `MWSS*` (`0.157 -> 0.108`, `p = 0.16`).
   - Observed `2^8` Shapley singular-fit rate is `0%` (`2.14%–17.62%` across `B = 100` bootstrap draws).
2. **All-6-Endpoint `LOTO-CV` (`m = 24`) & Sensitivity Checks (`bt_cv_all6.csv`, `bt_sensitivity_checks.csv`)**:
   - `LOTO-CV` `R²_CV` (8-factor vs. `Case-only`): `AWSS` (`0.421` vs. `-0.020`), `AWSS*` (`-0.269` vs. `0.194`), `MWSS` (`0.593` vs. `0.038`), `MWSS*` (`-0.086` vs. `0.062`), `logit(LSA)` (`0.176` vs. `0.109`), `logit(LSA*)` (`0.142` vs. `0.393`).
   - `Replace34_SelfRep` Part 2 (`n = 130, m = 25`), `10-Factor` (`+Inlet/Scaling`), and `SV-logit` constant checks (`n_ref=139`, `125`, `ε=0.005`) all preserve slope directions and significance patterns.
3. **External `statsmodels.MixedLM` & 24-Cluster Simulation (`external_validation_statsmodels.csv`, `simulation_24cluster_validation.csv`)**:
   - All 12 Part 1 & Part 2 models agree with `statsmodels.MixedLM` (`REML`) within `max|Δβ| <= 3.10e-5`, `|Δσ_team²| <= 9.22e-5`, and `|Δσ_resid²| <= 1.21e-5`.
   - 24-cluster Monte Carlo simulation (`100 × 100`, `seed = 42`): `σ_team²` bias `-0.0098`, `σ_resid²` bias `+0.0001`, `R²_m` optimism `+4.33 pp`, and 95% cluster-bootstrap coverage `95%` (`logQ`), `89%` (`logD`), `92%` (`outdiv`).
