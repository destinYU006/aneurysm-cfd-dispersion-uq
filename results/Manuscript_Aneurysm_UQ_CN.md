# 颅内动脉瘤壁面切应力预测中母动脉归一化的指标特异性效应：基于 2015 年国际 CFD 挑战赛的两部分混合效应与 REML-Shapley 再分析

## 摘要

**目的：** 母动脉归一化常被用于抑制颅内动脉瘤计算流体动力学（CFD）预测中的团队间离散度，但其在扣除配对子团队聚集效应后的指标特异性有效性、方差驱动机制与样本外泛化能力尚未得到量化。

**方法：** 本研究基于 2015 年国际动脉瘤 CFD 挑战赛公开数据（挑战赛编号 `1–42` 共 `28` 份提交，含配对子团队 `19a/b` 与 `35a/b`，对应 `26` 个独立基础团队 `base_team`；`5` 例大脑中动脉瘤共 `n = 139` 行），构建两部分限制性极大似然（REML）混合效应与精确 `2^8` REML-Shapley 方差拆分框架。以 `base_team` 为主聚类单位（`Drop34` 队列 Part 1 `m = 25, n = 134`；Part 2 `m = 24, n = 125`），评估 `Sac AWSS` / `AWSS*`、`Sac MWSS` / `MWSS*` 及经 Smithson-Verkuilen 边界调整的 `logit(Sac LSA)` / `logit(Sac LSA*)`，并完成 `B = 1000`（Shapley 为 `B = 100`）基础团队聚类自助法置信区间（CI）、随机斜率 Satterthwaite 检验、`42` 重 Holm-Bonferroni 校正与留一团队交叉验证（LOTO-CV）。

**结果：** 剔除 `Team 34`（其组织者积分 `Sac AWSS` 与自报值相差 `71.3x–739.1x`）后，Part 1 归一化降低了 5 例平均半四分位距离散度（`AWSS*` 由 `±49.19%` 降至 `±21.71%`），并显著提高了 `Sac AWSS*`（`7.06%` 至 `24.67%`，`+17.61 pp`，`p < 0.002`；`Kendall's W = 0.349` 至 `0.600`，`p < 0.002`）与 `logit(Sac LSA*)`（`18.94%` 至 `39.60%`，`+20.67 pp`，`p < 0.002`；`W = 0.404` 至 `0.642`，`p < 0.002`）的病例相关方差占比与排序一致性；而 `Sac MWSS*` 无显著改善（`+2.25 pp`，`p = 0.438`；`W = 0.250` 至 `0.286`，`p = 0.582`）。在 Part 2 中，8 因子样本内边际 `R²_m` 在 `AWSS` 为 `81.53%`，`AWSS*` 为 `56.96%`。归一化显著削弱了母动脉直径 `log(D)` 斜率（`AWSS* p_F = 0.974`），而入流流量 `log(Q)`（`AWSS* p_Holm,42 = 0.0013`；`MWSS* p_Holm,42 = 0.071`，不显著）与 MCA 出口分流比（全部 6 个终点 `p_Holm,42 <= 0.015`）仍显著存在。控制协变量后，病例对未解释方差比（`VR`）仅在 `logit(LSA*)` 中显著提升（`0.707` 至 `1.184`，`p = 0.04`），在 `AWSS*`（`p = 0.88`）与 `MWSS*`（`p = 0.16`）中均未提升。LOTO-CV 显示，8 因子模型在 `AWSS*`（`R²_CV = -0.269` vs. `Case-only 0.194`）与 `MWSS*`（`-0.086` vs. `0.062`）上的样本外表现均逊于纯病例基线。

**结论：** 母动脉归一化对 `AWSS*` 与 `LSA*` 的跨团队病例排序一致性具有明显增益，但对 `MWSS*` 无统计学支持的改善，且多变量血液动力学模型在归一化终点上的样本外预测并不优于简单病例基线。

---

## 1. 引言

基于影像的计算流体动力学（CFD）被广泛用于定量评估颅内动脉瘤血流动力学特征，但多中心基准测试反复表明不同团队预测的壁面切应力（WSS）存在巨大离散度 [1, 3–9]。在 2015 年国际动脉瘤 CFD 挑战赛 [1, 2] 中，来自 `26` 个独立研究团队的 `28` 份提交对五例大脑中动脉（MCA）分叉部动脉瘤进行了模拟。绝对瘤囊平均壁面切应力（`Sac AWSS`）在各提交间差异悬殊，而以各自母动脉 MCA WSS 进行归一化后（`Sac AWSS*`、`Sac MWSS*`、`Sac LSA*`），半四分位距离散度可降至 `±30%` 以内 [1]。

尽管如此，现有研究仍遗留三项方法学空白：其一，既有分析未在合并配对子团队（`19a/b` 与 `35a/b`）的前提下，将总对数方差定量拆分为病例效应、物理边界条件（`Q`、`D`、出口分流比）、建模协议选择、潜在团队间差异及团队内残差散布；其二，尚不清楚归一化是否在 `AWSS*`、`MWSS*` 与 `LSA*` 之间带来一致的病例排序增益，或是否会因引入母动脉求解器噪声而削弱条件精度 [10–13]；其三，医学仿真可信度规范 [14–17] 强调需报告样本外泛化能力与参数不确定性区间，而非仅依赖样本内 `R²`。

为此，本研究以 `base_team` 为主聚类单位，对 2015 年挑战赛全部六个终点 [1, 2] 实施两部分 REML 混合效应与精确 `2^8` REML-Shapley 描述性方差拆分，并补充 `statsmodels` 外部验证、`24` 簇蒙特卡洛小样本模拟与留一团队交叉验证（LOTO-CV）。

---

## 2. 方法

### 2.1 数据结构、缺失值审计与队列定义
公开数据集（`rawdata.xlsx`，Figshare `DOI: 10.6084/m9.figshare.6383516`）[2] 包含挑战赛编号 `1–42` 的 `28` 份提交（含配对子团队 `19a/19b` 与 `35a/35b`），共对应 `26` 个独立 `base_team` 与 `5` 个 MCA 病例（`C1–C5`，潜在 `140` 行）。核对原始数据确认 `MCA Calculated WSS` 是 `Sac AWSS*` 与 `Sac MWSS*` 的精确分母及 `Sac LSA*` 的参考阈值。样本量链条完整对齐：`Submission 20` 缺失 `Case 5`（Part 1 `Full` `n = 139`，`26` 个基础团队）；`Submission 21` 缺失全部 5 例入流/分流参数、`Submission 24` 缺失 `Cases 2–5` 参数（Part 2 `Full` `n = 130`，`25` 个基础团队；剔除 `Team 34` 后 `Drop34` 为 `n = 125`，`24` 个基础团队）。

依据 Valen-Sendstad 等 [1] 对 `Submission 34` 系统性后处理偏差的标注，本研究评估三个队列：（1）`Full`（`n = 139, m = 26`）；（2）`Drop34`（剔除异常团队后的主队列：Part 1 `n = 134, m = 25`；Part 2 `n = 125, m = 24`）；（3）`Replace34_SelfRep`（Part 1 `n = 139, m = 26`；Part 2 `n = 130, m = 25`），以 `Team 34` 自报 `Sac AWSS`（`1.40–2.80 Pa`）替换组织者积分值。因 `Drop34` 仅按已知异常排除 `Team 34` 而未设独立多维质控门槛，本文统一称其为 `Drop34` 队列。

分析涵盖自然对数 `Sac AWSS`、`Sac AWSS*`、`Sac MWSS`、`Sac MWSS*` 及经 Smithson-Verkuilen 调整（`y_adj = [y(n - 1) + 0.5] / n`）[18] 的 `logit(Sac LSA)` 与 `logit(Sac LSA*)`，并对 `n_ref = 139`、`n_ref = 125` 与固定常数 `ε = 0.005` 进行敏感性对照。

### 2.2 两部分混合效应框架与一致性指标
为缓解（但无法完全消除）`24` 个基础团队（`n = 125`）在小样本条件下的过拟合风险，我们将无条件与条件建模分为两部分：
- **Part 1（无条件模型，不含提交层面固定协变量）：** `y_ij = μ + α_case(j) + u_i + ε_ij`（`Case 1` 为参照水平）。总方差 `σ_tot² = σ_case² + σ_team² + σ_resid²`，据此计算病例相关方差占比（`σ_case² / σ_tot²`）、团队间方差占比（`σ_team² / σ_tot²`）与团队内组内相关系数 `ICC_within = σ_team² / (σ_team² + σ_resid²)`。通过配对 `B = 1000` 基础团队聚类自助法（`seed = 42`；`0/1000` 对应双侧最小分辨率 `p < 0.002`）计算 95% CI 与百分点差值（`pp`），并在完整 5 例基础团队（`m = 24`，对 `19a/b` 与 `35a/b` 取均值）上计算 `Kendall's W`。
- **Part 2（8 因子条件模型）：** 在 `Drop34`（`n = 125`）上加入中心化连续协变量 `logQ_c`、`logD_c`、`outdiv_c` 与协议变量 `Temporal Scheme`（`Steady` vs. 参照 `Pulsatile`）、`Outflow BC`（`Zero Pressure`、`Other` vs. 参照 `Murray's Cube Law`）、`Blood Rheology`（`Non-Newtonian` vs. 参照 `Newtonian`）及 `Combined Experience`（`0–3` 有序评分）。基于 Nakagawa-Schielzeth 边际 `R²_m` [19]，计算条件病例对未解释方差比 `VR = σ_case² / (σ_team,cond² + σ_resid,cond²)` 与条件排序一致性 `W_cond`，并附 `B = 100` 基础团队自助法 95% CI。

### 2.3 精确 REML-Shapley 拆分、随机斜率与外部验证
为获得不依赖于变量进入顺序的描述性方差拆分 [20, 21]，我们在 `Drop34`（`n = 125, m = 24`）上对全部 `2^8 = 256` 个子模型计算精确 REML-Shapley 份额及 `B = 100` 基础团队自助法 95% CI，同时记录子模型奇异拟合率（`σ_team² < 10^-6`）。固定效应采用 Satterthwaite Wald F 检验（`p_F`），并对 `log(Q)` 补充团队内偏差 `logQ_dev = logQ_c - mean_team(logQ_c)` 的随机斜率 REML 模型（`p_RS` 与 `B = 200` `L-BFGS-B` 聚类自助法 CI）。全部 `42` 项非病例检验采用 Holm-Bonferroni 校正（`p_Holm,42`）。

敏感性分析（区别于主验证检验）包括：（1）母动脉 WSS 回归及 `log(viscosity_cP)` 检验；（2）补充纳入 `Inlet Location` 与 `Inflow Scaling` 的 `10 因子` 模型；（3）Part 2 `Replace34_SelfRep`（`n = 130, m = 25`）；（4）探索性 Mundlak 分解、Student-`t`（`ν = 4.0`）与 `LSA` hurdle 模型；（5）全部 6 个终点的 `LOTO-CV`（`m = 24`）与 `LOSO-CV`（`m = 26`）对比纯病例基线。自定义 Woodbury REML 求解器与 `statsmodels.MixedLM` 进行了外部交叉验证，并在 `m = 24` 簇设定下完成了 `100 × 100` 蒙特卡洛小样本偏差与覆盖率模拟。

---

## 3. 结果

### 3.1 离散度、基础团队 LOTO 审计与外部验证
在 `Drop34` 队列（`Fig. 1`）中，母动脉归一化使 5 例平均半四分位距离散度从 `±49.19%` 降至 `±21.71%`（`AWSS*`）及从 `±53.80%` 降至 `±27.96%`（`MWSS*`），而 `Sac LSA` 原始 IQR 由 `0.118` 微增至 `0.153`。

基础团队留一团队（LOTO）审计（Part 1 `m = 26`，Part 2 `m = 25`；`Fig. 2a`）将 `Team 34` 与其余团队明显隔离：剔除 `Team 34` 使 `Sac AWSS` 总对数方差比降至 `0.486`（Part 1）与 `0.347`（Part 2）（其余团队为 `[0.944, 1.041]` 与 `[0.945, 1.077]`），`Sac AWSS*` 降至 `0.368` 与 `0.301`（其余 `[0.966, 1.039]` 与 `[0.958, 1.084]`）。`Team 34` 自报 `Sac AWSS`（`1.40–2.80 Pa`）较组织者积分值（`0.003–0.032 Pa`）高出 `71.3x–739.1x`（`Fig. 2b`），而其母动脉 WSS（`3.34–4.60 Pa`）处于队列偏低端（`Fig. 2c`）。其余团队中，`Submission 2` 自报/积分比为 `0.077x–2.666x`，`Submission 37` 为 `0.995x–1.841x`，`Submission 38` 缺失自报 `Sac AWSS`。

与 `statsmodels.MixedLM` 的 12 个模型外部比对显示 `max|Δβ| <= 3.10 × 10^-5`、`max|Δσ_team²| <= 9.22 × 10^-5`、`max|Δσ_resid²| <= 1.21 × 10^-5`。`24` 簇蒙特卡洛模拟显示 REML 方差估计偏差极小（`σ_team²` `-0.0098`、`σ_resid²` `+0.0001`），但样本内 `R²_m` 存在 `+4.33 pp` 乐观偏倚（`61.30%` vs. `56.96%`），95% 聚类自助法覆盖率为 `95%`（`logQ`）、`89%`（`logD`）与 `92%`（`outdiv`）。

### 3.2 Part 1 方差拆分与病例排序一致性
在 `Drop34`（`n = 134, m = 25`；`Table 1`，`Fig. 3a`）中，归一化降低了 `Sac AWSS*`（`1.268` 至 `0.626`，`Δ = -0.642 [-1.005, -0.266]`）与 `Sac MWSS*`（`0.894` 至 `0.336`，`Δ = -0.558 [-0.787, -0.318]`）的总方差，而 `logit(Sac LSA*)` 降幅不显著（`5.328` 至 `4.483`，`Δ = -0.845 [-2.037, 0.440]`）。绝对病例方差 `σ_case²` 在 `AWSS*`（`0.089` 至 `0.154`）与 `logit(LSA*)`（`1.009` 至 `1.775`）中上升，推动病例占比分别提升 `+17.61 pp [6.95, 36.44]`（`p < 0.002`）与 `+20.67 pp [8.49, 32.90]`（`p < 0.002`），`Kendall's W` 同步升至 `0.600` 与 `0.642`（均 `p < 0.002`）。相反，`Sac MWSS*` 的绝对病例方差下降（`0.103` 至 `0.046`），病例占比（`+2.25 pp [-3.78, 12.91]`，`p = 0.438`）与 `Kendall's W`（`0.250` 至 `0.286`，`p = 0.582`）均无显著改善。

### 3.3 母动脉回归与混杂分析
直接对 `log(MCA Calculated WSS)` 回归（`R²_m = 82.14%`；加入粘度后 `85.01%`）得到 `γ(log Q) = 1.111 ± 0.072`（`p_F = 2.47 × 10^-28`）与 `γ(log D) = -2.724 ± 0.235`（`p_F = 2.64 × 10^-20`），而 `log(MCA WSS Ratio)` 仍保留 `36.10%` 团队间散布（`R²_m = 33.71%`）。相应地，归一化削弱了 `log(D)` 斜率（`AWSS* β_logD = -0.017 [-0.731, 0.677]`，`p_F = 0.974`；`Fig. 4a`, `Table 2`），但较宽 CI 仍不能完全排除适度残余直径效应。相比之下，`log(Q)` 与 `MCA Outflow Division` 斜率在归一化后依然显著偏离零，探索性 Mundlak 分解提示残余 `log(Q)` 关联存在团队层面混杂。

### 3.4 Part 2 方差预算、多重检验与样本外泛化
在 `Drop34`（`n = 125, m = 24`；`Table 3`，`Fig. 3b`）中，8 因子样本内 `R²_m` 在 `AWSS` 为 `81.53% [77.85%, 92.12%]`，`AWSS*` 为 `56.96% [50.07%, 82.97%]`，`MWSS*` 为 `40.06% [31.60%, 63.22%]`，观察奇异拟合率为 `0%`（自助法均值为 `2.14%–17.62%`）。归一化使 `AWSS*` 的 `log(Q)` 份额由 `54.54%` 降至 `15.72%`，但条件团队间份额由 `9.92%` 升至 `25.20%`、残差由 `0.116` 升至 `0.133`。因此，Part 2 `VR` 仅在 `logit(LSA*)` 中显著提升（`0.707` 至 `1.184`，`ΔVR = +0.477 [0.083, 1.486]`，`p = 0.04`），`AWSS*`（`0.532` 至 `0.560`，`p = 0.88`）与 `MWSS*`（`0.157` 至 `0.108`，`p = 0.16`）均不显著。

在 `Drop34`（`n = 125, m = 24`）中，同一随机截距 `42` 重 Holm-Bonferroni 校正显示 `log(Q)` 在全部 6 个终点均保持显著（`p_Holm,42 < 0.001`；`MWSS*` 为 `0.0056`），`MCA Outflow Division` 亦全部显著（`p_Holm,42 <= 0.014`）；在独立的 6 重随机斜率 `logQ_dev` 敏感性检验中，`log(Q)` 均保持 `p_Holm,6,RS <= 0.0025`。量纲对比检验（`H0: β_logQ* + β_logD* = 0`，检验功效 `45.5%–46.3%`）在 `AWSS*`（`1.055 ± 0.530`, `p = 0.0493`）与 `MWSS*`（`1.167 ± 0.536`, `p = 0.0318`）中均偏离零，与团队层面混杂假设相容。`Poiseuille WSS` 回归作为数值 sanity check（`R²_m = 99.75%`）。`Replace34_SelfRep` Part 2、`10 因子` 上游协议与 `SV-logit` 常数敏感性检查均保持方向一致。`LOTO-CV`（`m = 24`）表明，8 因子模型仅在未归一化 `AWSS`（`0.421` vs. `-0.020`）与 `MWSS`（`0.593` vs. `0.038`）上优于 `Case-only` 基线，而在 `AWSS*`（`-0.269` vs. `0.194`）、`MWSS*`（`-0.086` vs. `0.062`）与 `logit(LSA*)`（`0.142` vs. `0.393`）上均劣于纯病例基线。

---

## 4. 讨论

### 4.1 归一化的指标特异性效应与实践建议
基于 `base_team` 的再分析表明，母动脉归一化具有显著的指标特异性：它能有效提升 `AWSS*` 与 `LSA*` 的跨团队病例排序一致性，但对受局部射流冲击与网格/求解器耗散主导的 `MWSS*` 无统计改善 [12, 13]。同时，由于以噪声较大的 `MCA Calculated WSS` 为分母，归一化增加了 `AWSS*`（`+27.7%`）与 `MWSS*`（`+15.6%`）的条件未解释绝对方差。因此，若目标是降低绝对数值离散度，应优先统一入流流量 `Q`、管径 `D` 与出口分流比；当边界条件无法统一时，归一化仅推荐用于 `AWSS*` 与 `LSA*` 的跨病例相对排序。

### 4.2 局限性
第一，`Case Effect` 并非纯解剖真值，各团队独立进行的血管分割与截断范围差异 [1, 10, 11] 仍与病例身份混杂。第二，归一化后 `Kendall's W` 与病例占比上升部分可能源于共享团队分母导致的数学耦合。第三，部分协议亚组样本极少（`Non-Newtonian n = 3`、`Other Outflow BC n = 4`），导致 Shapley 置信区间较宽及 `logit(LSA*)` 自助法奇异率达 `17.6%`。第四，`24` 簇模拟提示样本内 `R²_m` 存在 `+4.33 pp` 乐观偏倚，且 `LOTO-CV` 证实多变量模型在归一化指标上并不具备样本外预测优势。

---

## 5. 结论

在扣除配对子团队聚集效应（`m = 25/24`）的本队列 5 个病例中，母动脉归一化与 `Sac AWSS*` 及 `logit(Sac LSA*)` 的跨团队病例排序一致性提升相关，但对 `Sac MWSS*` 无统计学支持增益，并伴随母动脉求解器噪声引起的条件未解释方差增大；入流流量 `Q` 与出口分流比是团队间离散度的最强相关因子，而 8 因子模型在归一化指标上的样本外表现不及纯病例基线。

---

## 附表（Tables 1–3）

### Table 1. 离散度、Part 1 无条件 REML 方差分量与 `B = 1000` 基础团队配对自助法差值
| 队列与终点（`m` 基础团队） | 半四分位距 / 原始 IQR | `σ_tot²` [95% CI] | `σ_case²` [95% CI] | 病例占比 (`%`) [95% CI] | 团队间占比 (`%`) | `ICC_within` (`%`) | `Kendall's W` [95% CI] |
|---|---|---|---|---|---|---|---|
| `Full` (`n=139, m=26`): `Sac AWSS` | `±52.39%` | `2.611 [0.797, 5.194]` | `0.085` | `3.26%` | `81.15%` | `83.89%` | `0.328` |
| `Full` (`n=139, m=26`): `Sac AWSS*` | `±22.77%` | `1.700 [0.413, 3.660]` | `0.143` | `8.43%` | `76.32%` | `83.35%` | `0.542` |
| `Replace34` (`n=139, m=26`): `Sac AWSS` | `±47.82%` | `1.225 [0.652, 1.810]` | `0.084` | `6.83%` | `62.93%` | `67.54%` | `0.311` |
| `Replace34` (`n=139, m=26`): `Sac AWSS*` | `±21.84%` | `0.609 [0.332, 0.926]` | `0.140` | `22.93%` | `40.69%` | `52.80%` | `0.515` |
| `Drop34` (`n=134, m=25`): `Sac AWSS` | `±49.19%` | `1.268 [0.664, 1.870]` | `0.089 [0.069, 0.154]` | `7.06% [4.46, 17.30]` | `63.07%` | `67.86%` | `0.349 [0.228, 0.562]` |
| `Drop34` (`n=134, m=25`): `Sac AWSS*` | `±21.71%` | `0.626 [0.352, 0.939]` | `0.154 [0.113, 0.228]` | `24.67% [12.69, 52.68]` | `40.96%` | `54.38%` | `0.600 [0.440, 0.785]` |
| **配对差值 (`AWSS* - AWSS`)** | — | **`-0.642 [-1.005, -0.266]`** | **`+0.065 [-0.003, 0.112]`** | **`+17.61 pp [6.95, 36.44]` (`p<0.002`)** | **`-22.11 pp`** | **`-13.48 pp`** | **`+0.250` (`p<0.002`)** |
| `Drop34` (`n=134, m=25`): `Sac MWSS` | `±53.80%` | `0.894 [0.560, 1.270]` | `0.103 [0.056, 0.196]` | `11.52% [7.36, 19.81]` | `54.29%` | `61.36%` | `0.250 [0.163, 0.427]` |
| `Drop34` (`n=134, m=25`): `Sac MWSS*` | `±27.96%` | `0.336 [0.209, 0.504]` | `0.046 [0.026, 0.091]` | `13.77% [7.10, 29.25]` | `29.50%` | `34.22%` | `0.286 [0.162, 0.483]` |
| **配对差值 (`MWSS* - MWSS`)** | — | **`-0.558 [-0.787, -0.318]`** | **`-0.057 [-0.118, -0.015]`** | **`+2.25 pp [-3.78, 12.91]` (`p=0.438`)** | **`-24.78 pp`** | **`-27.14 pp`** | **`+0.037` (`p=0.582`)** |
| `Drop34` (`n=134, m=25`): `logit LSA` | `0.118` | `5.328 [3.388, 7.139]` | `1.009 [0.642, 1.524]` | `18.94% [9.51, 39.79]` | `49.68%` | `61.29%` | `0.404 [0.233, 0.619]` |
| `Drop34` (`n=134, m=25`): `logit LSA*` | `0.153` | `4.483 [3.409, 5.598]` | `1.775 [1.249, 2.398]` | `39.60% [23.31, 62.39]` | `32.16%` | `53.24%` | `0.642 [0.485, 0.780]` |
| **配对差值 (`LSA* - LSA`)** | — | **`-0.845 [-2.037, 0.440]`** | **`+0.767 [0.308, 1.215]`** | **`+20.67 pp [8.49, 32.90]` (`p<0.002`)** | **`-17.53 pp`** | **`-8.05 pp`** | **`+0.238` (`p<0.002`)** |

### Table 2. 中心化 Part 2 REML 斜率（`β ± SE`）、`B = 1000` 基础团队聚类自助法 95% CI（`n = 125, m = 24`）及 `p_Holm,42`
| 预测变量 | `log(AWSS)` | `log(AWSS*)` | `log(MWSS)` | `log(MWSS*)` | `logit(LSA)` | `logit(LSA*)` |
|---|---|---|---|---|---|---|
| `logQ_c` (RI `β±SE`) | `2.178±0.141` (`[1.70, 2.57]`) | `1.072±0.155` (`[0.57, 1.52]`) | `1.716±0.135` (`[1.36, 2.05]`) | `0.574±0.145` (`[0.16, 0.95]`) | `-3.871±0.354` (`[-4.67, -2.83]`) | `-2.202±0.372` (`[-3.05, -1.15]`) |
| `logQ_dev` RS (`B=200` CI) | `1.984 [1.68, 2.27]` (`p_H=4.2e-14`) | `0.737 [0.48, 1.07]` (`p_H=0.0013`) | `1.706 [1.34, 2.02]` (`p_H=2.7e-12`) | `0.501 [0.07, 0.87]` (`p_H=0.071`) | `-3.748 [-4.36, -2.79]` (`p_H=6.2e-10`) | `-1.969 [-2.69, -1.06]` (`p_H=0.00023`) |
| `logD_c` (`β±SE`, CI) | `-2.769±0.476` (`[-3.85, -1.92]`, `p_H=2.5e-6`) | `-0.017±0.512` (`[-0.73, 0.68]`, `p_F=0.974`) | `-2.253±0.492` (`[-3.36, -1.47]`, `p_H=0.00046`) | `0.593±0.516` (`[-0.50, 1.50]`, `p_F=0.253`) | `4.336±1.193` (`[1.80, 7.06]`, `p_H=0.013`) | `1.376±1.294` (`[-1.60, 3.75]`, `p_F=0.290`) |
| `outdiv_c` (`β±SE`, CI) | `-1.535±0.412` (`[-2.16, -0.87]`, `p_H=0.010`) | `-1.730±0.441` (`[-2.53, -1.06]`, `p_H=0.0054`) | `-1.850±0.432` (`[-2.83, -0.95]`, `p_H=0.0014`) | `-2.064±0.450` (`[-3.22, -1.11]`, `p_H=0.00047`) | `3.708±1.032` (`[1.37, 5.38]`, `p_H=0.015`) | `4.168±1.126` (`[1.88, 6.03]`, `p_H=0.011`) |
| `Temporal [Stdy]` (`β±SE`, CI) | `-0.358±0.211` (`[-0.78, 0.06]`, `p_F=0.106`) | `-0.334±0.244` (`[-0.82, 0.07]`, `p_F=0.187`) | `-0.475±0.178` (`[-0.91, -0.09]`, `p_F=0.015`) | `-0.438±0.196` (`[-0.86, -0.10]`, `p_F=0.037`) | `0.681±0.528` (`[-0.45, 1.71]`, `p_F=0.212`) | `0.427±0.523` (`[-0.65, 1.45]`, `p_F=0.424`) |
| `Outflow [ZeroP]` (`β±SE`, CI) | `-0.505±0.247` (`[-1.19, 0.27]`, `p_F=0.148`) | `-0.357±0.288` (`[-1.02, 0.42]`, `p_F=0.457`) | `-0.230±0.205` (`[-0.78, 0.35]`, `p_F=0.477`) | `-0.086±0.227` (`[-0.50, 0.40]`, `p_F=0.842`) | `0.616±0.618` (`[-1.47, 2.09]`, `p_F=0.611`) | `0.842±0.608` (`[-0.97, 2.34]`, `p_F=0.397`) |
| `Rheology [Non-N]` (`β±SE`, CI) | `-0.899±0.324` (`[-2.04, 0.54]`, `p_F=0.013`) | `-0.542±0.377` (`[-1.64, 0.90]`, `p_F=0.168`) | `-0.612±0.268` (`[-1.39, 0.23]`, `p_F=0.035`) | `-0.268±0.296` (`[-0.97, 0.47]`, `p_F=0.379`) | `1.407±0.811` (`[-2.01, 4.01]`, `p_F=0.100`) | `1.063±0.796` (`[-2.24, 3.33]`, `p_F=0.199`) |
| `Experience` (`β±SE`, CI) | `0.201±0.116` (`[-0.23, 0.43]`, `p_F=0.102`) | `0.155±0.135` (`[-0.23, 0.38]`, `p_F=0.267`) | `0.195±0.096` (`[-0.15, 0.44]`, `p_F=0.059`) | `0.148±0.107` (`[-0.14, 0.32]`, `p_F=0.183`) | `-0.260±0.291` (`[-0.81, 0.73]`, `p_F=0.382`) | `-0.233±0.286` (`[-0.74, 0.74]`, `p_F=0.427`) |

### Table 3. 精确 `2^8` REML-Shapley 方差拆分（`%` [95% 基础团队自助法 CI, `B = 100`]，基于 `Drop34`, `n = 125, m = 24`）
| 方差成分 | `AWSS` (`σ²=1.361`) | `AWSS*` (`σ²=0.746`) | `MWSS` (`σ²=0.933`) | `MWSS*` (`σ²=0.407`) | `logit LSA` (`σ²=5.696`) | `logit LSA*` (`σ²=4.720`) |
|---|---|---|---|---|---|---|
| `Case Effect` | `8.50% [4.67, 15.50]` | `26.82% [13.51, 50.75]` | `6.30% [3.89, 11.10]` | `9.52% [4.90, 21.62]` | `19.81% [10.28, 34.30]` | `43.68% [25.91, 63.73]` |
| `Inflow Rate log(Q)` | `54.54% [35.30, 69.05]` | `15.72% [3.06, 27.76]` | `49.67% [32.30, 63.30]` | `7.40% [0.40, 17.41]` | `38.63% [21.29, 47.83]` | `11.94% [2.75, 21.44]` |
| `Parent Diameter log(D)` | `3.68% [1.42, 6.44]` | `0.15% [-0.03, 2.17]` | `6.43% [3.20, 9.85]` | `0.44% [0.14, 2.45]` | `2.95% [0.47, 6.27]` | `0.14% [-0.04, 1.97]` |
| `MCA Outflow Division` | `0.94% [0.18, 2.54]` | `2.85% [0.65, 6.91]` | `3.31% [0.95, 7.10]` | `10.97% [4.38, 20.04]` | `1.53% [0.10, 4.95]` | `3.00% [0.60, 5.78]` |
| `Temporal Scheme` | `0.81% [0.46, 7.65]` | `1.32% [-0.02, 5.89]` | `1.64% [0.50, 8.06]` | `5.66% [0.88, 11.80]` | `0.67% [0.21, 6.23]` | `0.55% [-0.06, 4.68]` |
| `Outflow BC` | `3.60% [0.42, 9.34]` | `4.00% [0.33, 10.23]` | `2.27% [0.24, 7.64]` | `1.95% [0.09, 8.31]` | `2.66% [0.05, 8.93]` | `3.22% [0.50, 8.39]` |
| `Blood Rheology` | `9.25% [-0.16, 28.16]` | `5.92% [0.00, 30.93]` | `7.45% [0.00, 17.82]` | `3.36% [0.00, 16.72]` | `6.33% [-0.12, 26.11]` | `2.47% [0.00, 19.77]` |
| `Combined Experience` | `0.20% [-0.08, 9.87]` | `0.20% [-0.13, 9.58]` | `0.28% [-0.05, 7.54]` | `0.75% [-0.14, 8.38]` | `-0.19% [-0.21, 5.92]` | `0.02% [-0.08, 5.41]` |
| **样本内边际 `R²_m`** | **`81.53% [77.85, 92.12]`** | **`56.96% [50.07, 82.97]`** | **`77.37% [71.51, 87.16]`** | **`40.06% [31.60, 63.22]`** | **`72.39% [66.79, 87.75]`** | **`65.03% [62.08, 81.74]`** |
| **条件团队间占比 (`RE`)** | `9.92% [0.00, 11.48]` | `25.20% [1.03, 28.46]` | `8.67% [0.00, 14.59]` | `25.34% [0.00, 40.01]` | `14.78% [0.55, 18.54]` | `16.43% [0.00, 18.17]` |
| **团队内残差 (`Resid`)** | `8.56% [5.56, 12.90]` | `17.84% [12.87, 23.69]` | `13.96% [10.07, 21.67]` | `34.60% [23.87, 47.18]` | `12.84% [9.91, 18.10]` | `18.54% [15.38, 22.79]` |
| **Part 2 `VR` [95% CI]** | `0.532 [0.33, 1.81]` | `0.560 [0.32, 1.65]` (`p=0.88`) | `0.157 [0.10, 0.39]` | `0.108 [0.05, 0.35]` (`p=0.16`) | `0.707 [0.61, 1.94]` | `1.184 [0.82, 3.21]` (`p=0.04`) |
| **Part 2 `W_cond` [95% CI]** | `0.629 [0.41, 0.89]` | `0.680 [0.44, 0.87]` (`p=0.90`) | `0.230 [0.14, 0.36]` | `0.251 [0.12, 0.44]` (`p=0.84`) | `0.625 [0.43, 0.79]` | `0.726 [0.54, 0.83]` (`p=0.30`) |

---

## 参考文献（References）
1. Valen-Sendstad K, Bergersen AW, Shimogonya Y, et al. Real-world variability in the prediction of intracranial aneurysm wall shear stress: The 2015 International Aneurysm CFD Challenge. *Cardiovasc Eng Technol*. 2018;9(4):544–564. https://doi.org/10.1007/s13239-018-00374-2
2. Valen-Sendstad K, Bergersen AW, Kono K, Steinman DA. Data for "The 2015 International Aneurysm CFD Challenge". *Figshare*. 2018. https://doi.org/10.6084/m9.figshare.6383516
3. Cebral JR, Castro MA, Burgess JE, Pergolizzi RS, Sheridan MJ, Putman CM. Characterization of cerebral aneurysms for assessing risk of rupture by using patient-specific computational hemodynamics models. *AJNR Am J Neuroradiol*. 2005;26(10):2550–2559.
4. Xiang J, Natarajan SK, Tremmel M, et al. Hemodynamic-morphologic discriminants for intracranial aneurysm rupture. *Stroke*. 2011;42(1):144–152. https://doi.org/10.1161/strokeaha.110.592923
5. Kallmes DF. Point: CFD: computational fluid dynamics or confounding factor dissemination. *AJNR Am J Neuroradiol*. 2012;33(3):395–396. https://doi.org/10.3174/ajnr.a2993
6. Cebral JR, Meng H. Counterpoint: Realizing the clinical utility of computational fluid dynamics: closing the gap. *AJNR Am J Neuroradiol*. 2012;33(3):396–398. https://doi.org/10.3174/ajnr.a2994
7. Steinman DA, Hoi Y, Fahy P, et al. Variability of computational fluid dynamics solutions for pressure and flow in a giant aneurysm: The ASME 2012 Summer Bioengineering Conference CFD Challenge. *J Biomech Eng*. 2013;135(2):021016. https://doi.org/10.1115/1.4023382
8. Janiga G, Berg P, Sugiyama S, Kono K, Steinman DA. The Computational Fluid Dynamics Rupture Challenge 2013, Phase I: Prediction of rupture status in intracranial aneurysms. *AJNR Am J Neuroradiol*. 2015;36(3):530–536. https://doi.org/10.3174/ajnr.a4157
9. Berg P, Roloff C, Beuing O, et al. The Computational Fluid Dynamics Rupture Challenge 2013, Phase II: Variability of hemodynamic simulations in two intracranial aneurysms. *J Biomech Eng*. 2015;137(12):121008.
10. Berg P, Voß S, Saalfeld S, et al. Multiple Aneurysms AnaTomy CHallenge 2018 (MATCH): Phase I: Segmentation. *Cardiovasc Eng Technol*. 2018;9(4):565–581. https://doi.org/10.1007/s13239-018-00376-0
11. Voß S, Beuing O, Janiga G, Berg P. Multiple Aneurysms AnaTomy CHallenge 2018 (MATCH), Phase Ib: Effect of morphology on hemodynamics. *PLoS One*. 2019;14(5):e0216813. https://doi.org/10.1371/journal.pone.0216813
12. Khan MO, Valen-Sendstad K, Steinman DA. Narrowing the expertise gap for predicting intracranial aneurysm hemodynamics: Impact of solver numerics versus mesh and time-step resolution. *AJNR Am J Neuroradiol*. 2015;36(7):1310–1316. https://doi.org/10.3174/ajnr.a4263
13. Poelma C, Watton PN, Ventikos Y. Transitional flow in aneurysms and the computation of haemodynamic parameters. *J R Soc Interface*. 2015;12(105):20141394. https://doi.org/10.1098/rsif.2014.1394
14. Stewart SFC, Paterson EG, Burgreen GW, et al. Assessment of CFD performance in simulations of an idealized medical device: Results of FDA's first computational interlaboratory study. *Cardiovasc Eng Technol*. 2012;3(2):139–160. https://doi.org/10.1007/s13239-012-0087-5
15. Ponnaluri SV, Hariharan P, Herbertson LH, Manning KB, Malinauskas RA, Craven BA. Results of the interlaboratory computational fluid dynamics study of the FDA benchmark blood pump. *Ann Biomed Eng*. 2023;51(1):253–269. https://doi.org/10.1007/s10439-022-03105-w
16. American Society of Mechanical Engineers. *V&V 40-2018: Assessing Credibility of Computational Modeling through Verification and Validation: Application to Medical Devices*. New York, NY: ASME; 2018.
17. U.S. Food and Drug Administration. *Assessing the Credibility of Computational Modeling and Simulation in Medical Device Submissions: Guidance for Industry and Food and Drug Administration Staff*. Silver Spring, MD: U.S. FDA; 2023.
18. Smithson M, Verkuilen J. A better lemon squeezer? Maximum-likelihood regression with beta-distributed dependent variables. *Psychol Methods*. 2006;11(1):54–71. https://doi.org/10.1037/1082-989x.11.1.54
19. Nakagawa S, Schielzeth H. A general and simple method for obtaining $R^2$ from generalized linear mixed-effects models. *Methods Ecol Evol*. 2013;4(2):133–142. https://doi.org/10.1111/j.2041-210x.2012.00261.x
20. Lipovetsky S, Conklin M. Analysis of regression in game theory approach. *Appl Stoch Models Bus Ind*. 2001;17(4):319–330. https://doi.org/10.1002/asmb.446
21. Grömping U. Relative importance for linear regression in R: The package relaimpo. *J Stat Softw*. 2006;17(1):1–27. https://doi.org/10.18637/jss.v017.i01
