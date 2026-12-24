[![DOI](https://zenodo.org/badge/github/1499996967.svg)](https://doi.org/10.5281/zenodo.25588325)
# 🧠 Metric-Specific Effects of Parent-Artery Normalization in Intracranial Aneurysm CFD

> **A Two-Part Mixed-Effects and Exact $2^8$ REML-Shapley Re-analysis of the 2015 International Aneurysm CFD Challenge**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Source Data](https://img.shields.io/badge/Data-Figshare%2010.6084%2Fm9.figshare.6383516-teal.svg)](https://doi.org/10.6084/m9.figshare.6383516)
[![Python](https://img.shields.io/badge/Python-3.13%20%7C%20SciPy%20%7C%20statsmodels-orange.svg)](#reproducing-the-analysis)

---

## 📖 Overview

In the landmark **2015 International Aneurysm CFD Challenge** ([Valen-Sendstad et al., *CVET*, 2018](https://doi.org/10.1007/s13239-018-00374-2)), **28 submissions from 26 independent research teams** simulated five middle cerebral artery (MCA) bifurcation aneurysms (`C1–C5`). Normalizing aneurysm sac wall shear stress (`Sac AWSS`, `Sac MWSS`, `Sac LSA`) by each team's parent MCA WSS (`Sac AWSS*`, `Sac MWSS*`, `Sac LSA*`) is widely used to reduce inter-team dispersion below $\pm 30\%$.

This open-source repository provides the complete statistical re-analysis, external validation (`statsmodels.MixedLM`), `24`-cluster Monte Carlo simulation, and publication figures investigating **when normalization helps, when it fails, and why multivariable hemodynamic models struggle to generalize out-of-sample**.

---

## 🔍 Key Findings (`base_team` Primary Inference: $m = 25$ Part 1, $m = 24$ Part 2)

### 1. Normalization Is Strongly Metric-Specific (`AWSS*` & `LSA*` Gain Concordance; `MWSS*` Does Not)
Excluding `Team 34` (whose organizer-integrated `Sac AWSS` differed by `71.3x–739.1x` from self-reported values; `Fig. 2`), paired `B = 1000` base-team cluster bootstrapping (`Drop34`, `n = 134, m = 25`) shows:
- **`Sac AWSS*`**: Case-associated variance share rose from `7.06%` to `24.67%` (`+17.61 pp`, `p < 0.002`), and cross-team `Kendall's W` rose from `0.349` to `0.600` (`p < 0.002`).
- **`logit(Sac LSA*)`**: Case share rose from `18.94%` to `39.60%` (`+20.67 pp`, `p < 0.002`), and `Kendall's W` rose from `0.404` to `0.642` (`p < 0.002`).
- **`Sac MWSS*`**: Showed **no statistically supported gain** in case share (`+2.25 pp`, `95% CI [-3.78, 12.91]`, `p = 0.438`) or `Kendall's W` (`0.250` to `0.286`, `p = 0.582`), compatible with peak focal WSS being governed by local impingement jetting and mesh/solver dissipation.

![Case-by-case inter-team dispersion](figures/Figure_1.png)

### 2. Outlier Audit (`Team 34`) & Base-Team Clustering (`19a/b`, `35a/b`)
Merging paired sub-teams (`19a/19b` and `35a/35b`) into `26` independent `base_team` clusters (`m = 25` in `Drop34` Part 1, `m = 24` in Part 2) prevents artificially narrow CIs. Base-team Leave-One-Team-Out screening isolates `Team 34` (`Sac AWSS` total variance ratio `0.486` in Part 1 and `0.347` in Part 2 vs. `[0.944, 1.077]` across all other teams).

![LOTO influence and Team 34 diagnostic](figures/Figure_2.png)

### 3. Normalization Attenuates Diameter Scaling (`log D`), But Adds Parent-Trunk Noise
Using an exact `2^8 = 256` REML-Shapley variance decomposition (`n = 125, m = 24`, with `B = 100` base-team bootstrap CIs) and Satterthwaite Wald F-tests (`42`-test Holm-Bonferroni correction):
- Normalization removed evidence of residual parent-diameter `log(D)` slope in `AWSS*` (`β = -0.017`, `95% CI [-0.731, 0.677]`, `p_F = 0.974`).
- Inflow rate `log(Q)` (`p_Holm,42 < 0.001` in `AWSS*`; `0.0056` in `MWSS*`) and MCA outflow division (`p_Holm,42 <= 0.014` across all six endpoints) remained associated with dispersion, with dimensional contrast (`H0: β_logQ* + β_logD* = 0`, `p = 0.049` in `AWSS*`, `p = 0.032` in `MWSS*`) and exploratory Mundlak checks compatible with team-level confounding.
- Because `MCA Calculated WSS` carries `36.10%` between-team scatter (`MCA WSS Ratio`), normalization increased conditional unexplained variance (`+27.7%` in `AWSS*`, `+15.6%` in `MWSS*`); conditional case-to-unexplained variance ratio (`VR`) improved significantly only for `logit(LSA*)` (`0.707` to `1.184`, `p = 0.04`), not `AWSS*` (`p = 0.88`) or `MWSS*` (`p = 0.16`).

![Stage 1 and Stage 2 REML-Shapley decomposition](figures/Figure_3.png)

![REML slopes and 42-test significance heatmap](figures/Figure_4.png)

### 4. Out-of-Sample Generalizability (`LOTO-CV` & `24`-Cluster Simulation)
- **Leave-One-Team-Out CV (`m = 24`)**: The 8-factor mechanistic model outperformed a simple `Case-only` baseline only for unnormalized `AWSS` (`R²_CV = 0.421` vs. `-0.020`) and `MWSS` (`0.593` vs. `0.038`), but **underperformed `Case-only`** for normalized `AWSS*` (`-0.269` vs. `0.194`), `MWSS*` (`-0.086` vs. `0.062`), and `logit(LSA*)` (`0.142` vs. `0.393`).
- **External Validation**: All `12` Part 1 & Part 2 models agreed with `statsmodels.MixedLM` (`REML`) within `max|Δβ| <= 3.10 × 10^-5` and `|Δσ²| <= 9.22 × 10^-5`.
- **24-Cluster Monte Carlo Simulation (`S = 100, B = 100`)**: REML variance bias was `-0.0098` (`σ_team²`) and `+0.0001` (`σ_resid²`), with `+4.33 pp` upward optimism in in-sample `R²_m` and `89%–95%` empirical 95% cluster-bootstrap coverage.

---

## 📁 Repository Structure

```text
aneurysm-cfd-dispersion-uq/
├── data/               # Official Figshare Challenge tables & instructions (CC-BY)
├── scripts/            # Base-team REML/Shapley, external validation, figures & docx builders
├── results/            # Audited CSV outputs, manuscript drafts (EN/CN) & technical report
├── figures/            # 600 DPI RGB PNGs and vector PDFs (Figure_1 to Figure_4)
├── docs/               # Supplementary diagnostics & Scientific Paper Writing Audit Checklist
├── REFERENCES.md       # Complete bibliography (21 references with verified DOIs)
└── LICENSE             # MIT License
```

---

## ⚙️ Reproducing the Analysis

```bash
# 1. Install dependencies
pip install numpy pandas scipy statsmodels openpyxl python-docx matplotlib pillow

# 2. Run primary base-team REML, bootstrap, Shapley, LOTO-CV & sensitivity checks
python scripts/run_base_team_revision.py

# 3. Run external statsmodels.MixedLM validation & 24-cluster Monte Carlo simulation
python scripts/run_external_validation.py

# 4. Generate 600 DPI RGB PNG & vector PDF figures
python scripts/generate_aneurysm_4_figures.py
```

---

## 📜 Citation & Data Attribution

- **Author**: Dengtao Yu (`ORCID: https://orcid.org/0009-0000-6647-8371`) — Independent Researcher, Shanghai, China
- **Source Benchmark Data**: Valen-Sendstad K, Bergersen AW, Kono K, Steinman DA (2018). *Data for "The 2015 International Aneurysm CFD Challenge"*. Figshare. https://doi.org/10.6084/m9.figshare.6383516
- **License**: Code and derived summary tables are released under the [MIT License](LICENSE).
