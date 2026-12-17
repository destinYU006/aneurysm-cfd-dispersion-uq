# Supplementary Material: Statistical Methods, External Validation, and Sensitivity Diagnostics

## 1. Reproducibility & Random Seeds
All primary base-team analyses (`scripts/run_base_team_revision.py`) and external/simulation checks (`scripts/run_external_validation.py`) use fixed `numpy.random.default_rng(42)` (`SEED = 42`). Paired sub-teams `19a/19b` and `35a/35b` in `rawdata.xlsx` (`DOI: 10.6084/m9.figshare.6383516`) are merged into `base_team` clusters (`m = 26` in `Full`, `m = 25` in `Drop34` Part 1, `m = 24` in `Drop34` Part 2).

## 2. External Validation vs. `statsmodels.MixedLM` (REML)
Across all `12` Part 1 and Part 2 models (`Drop34`, `base_team`), our custom 1D Woodbury REML solver agreed closely with `statsmodels.regression.mixed_linear_model.MixedLM`:
- Part 1 (`n = 134, m = 25`): `max|Δβ| <= 1.01 × 10^-7`, `|Δσ_team²| <= 1.83 × 10^-5`, `|Δσ_resid²| <= 2.30 × 10^-6`.
- Part 2 (`n = 125, m = 24`): `max|Δβ| <= 3.10 × 10^-5`, `|Δσ_team²| <= 9.22 × 10^-5`, `|Δσ_resid²| <= 1.21 × 10^-5`.

## 3. Small-Sample (`m = 24`) Monte Carlo Simulation (`S = 100`, `B = 100`, `seed = 42`)
Calibrated to empirical `Sac AWSS*` Part 2 estimates (`σ_team² = 0.1879`, `σ_resid² = 0.1330`, `R²_m = 56.96%`):
- `σ_team²`: mean `0.1782` (bias `-0.0098`)
- `σ_resid²`: mean `0.1331` (bias `+0.0001`)
- In-sample `R²_m`: mean `61.30%` (optimism bias `+4.33 pp`)
- 95% base-team cluster-bootstrap empirical coverage: `log(Q)` `95%`, `log(D)` `89%`, `MCA Outflow Division` `92%`.

## 4. Exact `2^8` REML-Shapley Sub-Model Convergence (`bt_shapley_boot.csv`)
- Observed `256`-subset singular-fit rate (`σ_team² < 10^-6`): `0.000` (`0/256`) across all six endpoints.
- Mean `B = 100` bootstrap singular-fit rate: `2.14%` (`AWSS`), `4.50%` (`AWSS*`), `2.54%` (`MWSS`), `3.63%` (`MWSS*`), `3.91%` (`logit LSA`), `17.62%` (`logit LSA*`).

## 5. Leave-One-Team-Out (`LOTO-CV`, `m = 24`) & Leave-One-Submission-Out (`LOSO-CV`, `m = 26`)
Out-of-sample `R²_CV` (`8-Factor` vs. `Case-only` baseline):
- `Sac AWSS`: LOTO `0.421` vs. `-0.020` | LOSO `0.636` vs. `-0.013`
- `Sac AWSS*`: LOTO `-0.269` vs. `0.194` | LOSO `0.168` vs. `0.199`
- `Sac MWSS`: LOTO `0.593` vs. `0.038` | LOSO `0.663` vs. `0.044`
- `Sac MWSS*`: LOTO `-0.086` vs. `0.062` | LOSO `0.108` vs. `0.067`
- `logit(Sac LSA)`: LOTO `0.176` vs. `0.109` | LOSO `0.480` vs. `0.115`
- `logit(Sac LSA*)`: LOTO `0.142` vs. `0.393` | LOSO `0.417` vs. `0.398`

## 6. Additional Sensitivity Checks (`bt_sensitivity_checks.csv`, `bt_random_slope_q.csv`)
- `Replace34_SelfRep` Part 2 (`n = 130, m = 25`): `AWSS` `R²_m = 76.02%`, `AWSS*` `56.78%`, `log(Q)` `p_F < 0.001`, `outdiv` `p_F < 0.001`.
- `10-Factor` model (adding `Inlet Location` + `Inflow Scaling`): `AWSS` `R²_m = 83.00%`, `AWSS*` `57.18%`, `log(D)` showed no evidence of residual slope in `AWSS*` (`p_F = 0.970`).
- Smithson-Verkuilen constant (`n_ref = 139`, `n_ref = 125`, fixed `ε = 0.005`): `logit(LSA*)` `R²_m = 65.17%`, `65.03%`, `64.72%`.
- Separate `6`-test random-slope `logQ_dev | base_team` sensitivity family (`p_Holm,6,RS`): `AWSS`, `AWSS*`, `MWSS`, `logit(LSA)`, `logit(LSA*)` all `p_Holm,6,RS < 0.001`; `MWSS*` `p_Holm,6,RS = 0.0025`.
- Dimensional contrast (`H0: β_logQ* + β_logD* = 0`, testing `Re ∝ Q/(μD)` scaling): `AWSS*` `+1.055 ± 0.530` (`95% CI [0.003, 2.107]`, `df = 103.0`, `p = 0.0493`, analytic power `46.3%` at `|c| = 1.0`); `MWSS*` `+1.167 ± 0.536` (`[0.103, 2.230]`, `df = 107.6`, `p = 0.0318`, power `45.5%`); `logit(LSA*)` `-0.826 ± 1.345` (`[-3.492, 1.839]`, `df = 106.3`, `p = 0.5402`, power `11.4%`).
