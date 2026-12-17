# 科研论文写作与投稿前审查检查列表（CFD / 生物医学建模与统计再分析适用）

> **核心原则**：让每一句话的措辞强度与证据强度完全匹配，而不是让论文听起来更有说服力。

---

## Gate 1：研究设计与推断单位（Study Design & Clustering Unit）
- [ ] **识别真实独立聚类单位**：检查是否存在子团队、配对提交、同实验室多组参数或重复测量（如 `19a/19b`、`35a/35b` 合并为 `base_team`），主分析、Bootstrap、多重检验与留一交叉验证均须以独立聚类为单位。
- [ ] **完整可追溯的样本量链条**：明确列出从潜在观测到最终分析集的每一步剔除原因、行数 `n`、簇数 `m` 与缺失机制（如 `140 → 139 → 134 → 130 → 125`）。
- [ ] **如实命名筛选队列**：若仅剔除已知离群/错误提交而未设多维独立质控标准，使用 `Drop34` / `Outlier-excluded` 等中性标签，避免使用暗示全面质量控制的 `QC` 标签。
- [ ] **区分预设检验与事后/敏感性分析**：无时间戳预注册或事前分析方案时，不得将事后调整（如 `Student-t` 自由度选择、异常值替换等）称为 `pre-specified`，须统一标为 `sensitivity analysis` 或 `post-hoc diagnostic`。

---

## Gate 2：统计模型、多重校正与不确定性（Modeling, Multiplicity & Uncertainty）
- [ ] **多重检验家族纯洁性**：明确家族范围与校正方法（如 Holm-Bonferroni）；**严禁将不同协方差模型的 p 值（如随机截距 `p_F` 与随机斜率 `p_RS`）混入同一校正家族**，不同模型须各自独立校正。
- [ ] **小样本极小 p 值封顶**：当独立簇数 `m < 30` 时，正文与图表中不报 `1e-20` 以下的极小 p 值，统一写 `p < 0.001` 并同步给出效应量与 95% CI。
- [ ] **Bootstrap 分辨率与有效抽样数**：说明随机种子（如 `seed = 42`）与重抽样次数 `B`；`B = 1000` 时双侧最小分辨率为 `p < 0.002`（不得写 `p = 0.000`）；报告稀有类别在重抽样中的实际有效次数 `B_valid`。
- [ ] **方差拆分必须带不确定性与收敛诊断**：Shapley / 方差分量（`σ²`、百分比、条件方差比 `VR`）不能只给点估计，须附聚类 Bootstrap 95% CI 及子模型奇异拟合率（singular-fit rate）。
- [ ] **无差异 vs. 等效的严格区分**：`p > 0.05` 只能写“没有证据表明存在差异”，不得写“无差异”或“等效”；若宣称等效，必须事先给出有工程/物理依据的 TOST 窄边界（如 `±0.2`），而非过宽的 `±1.0`。
- [ ] **外部基准与小样本模拟验证**：自定义求解器（如 Woodbury REML）须与成熟外部包（如 `statsmodels.MixedLM` / `lme4`）交叉验证；小簇数（如 `m = 24`）下的方拆分与置信区间覆盖率建议辅以蒙特卡洛模拟量化偏差。

---

## Gate 3：样本外泛化与核心卖点（Generalizability & Framing）
- [ ] **区分样本内拟合与样本外预测**：报告 `R²_m` 时须明确标注 `in-sample marginal R²`，不得暗示模型可直接外推预测。
- [ ] **全终点留一团队交叉验证（LOTO-CV）**：对全部主要终点运行 LOTO-CV，并与简单基线（如 `Case-only`）对比；若复杂模型样本外逊于基线，须如实作为核心发现报告。
- [ ] **如实突出指标特异性与负结果**：若归一化/干预仅对部分指标有效、对另一些指标无效或增大条件残差，须在标题、摘要和结论中正面呈现，避免选择性报喜。

---

## Gate 4：物理量纲、力学解释与混杂（Physics, Dimensionality & Confounding）
- [ ] **无真值时禁用“不确定度/准确度/信号”**：缺少实验测量或真值基准时，方差分解只能称 **离散度（dispersion）** 与 **方差比（variance ratio）**，不得称 `uncertainty`、`accuracy` 或 `anatomical SNR`。
- [ ] **标度律与恒等式检验**：流态/量纲标度律（如 `Re ∝ Q/(μD)`）须做参数对比检验（如 `H0: β_logQ* + β_logD* = 0`）并报告检验功效；对理论公式（如 Poiseuille WSS）的回归只能称 `sanity check`。
- [ ] **区分直接效应与中介变量**：模型中若同时包含上游入流与下游分流比等中间变量，须标明其作为协变量/潜在中介变量的角色，将回归系数解释为条件直接关联。
- [ ] **充分披露未测混杂与数学耦合**：明确讨论独立血管分割、模型截断范围、网格/时间步耗散等未入模混杂；若归一化引入共享分母，须说明排序一致性与组间份额上升可能包含数学耦合。

---

## Gate 5：科学语言与结论强度分级（Evidence-Calibrated Language）
- [ ] **按证据等级选动词**：
  - **L1（仅有关联/回归）**：`associated with` / `is related to` / `is compatible with`
  - **L2（有统计检验支持）**：`suggests` / `supports` / `is consistent with`（`significant` 须紧跟检验名称与 p 值/CI）
  - **L3（有独立验证或真值）**：`demonstrates` / `confirms` / `verifies`（须注明验证依据）
- [ ] **清查违禁词汇**：全文扫描并删除 `proves`、`eliminates`、`eradicates`、`conclusively shows`、`completely removes`、`novel`、`first`（无检索范围时用 `to our knowledge`）、`landmark`、`groundbreaking`、`remarkable`、`dramatic`、`striking`、`revolutionizes`、`highly significant`、`trend toward significance`、`p = 0.000`。
- [ ] **严禁无实验操纵的因果词**：观察性/回归再分析中禁用 `causes`、`leads to`、`drives`；物理解释无直接验证时写 `is compatible with the hypothesis that...`。
- [ ] **限定结论外推范围**：所有发现均须明确限定于当前样本/病例类型（如 `within these five MCA cases`）。

---

## Gate 6：图表与全稿数据一致性（Figures, Tables & Consistency）
- [ ] **尺度一致**：对数模型对应的箱线图须在对数尺度上计算 `1.5 × IQR` 须线；同一张图混放不同量纲（如 Pa 与无量纲比值）须设双纵轴或分栏明确区分。
- [ ] **表/图/文/信四方对齐**：核对摘要、正文、Tables 1–3、Figures 1–4（含图注）与 Cover Letter 中的每一个 `n`、`m`、百分点（`pp`）、CI、p 值与参考文献数量完全一致。
- [ ] **百分比差值单位规范**：两个百分比之差使用 `pp`（percentage points），避免与相对变化率 `%` 混淆。

---

## Gate 7：可复现性与脚本工程规范（Reproducibility & Script Hygiene）
- [ ] **代码、种子与诊断归档**：固定随机种子，提供匿名只读代码与处理后汇总表仓库链接，并在补充材料记录外部比对、模拟结果与子模型收敛日志。
- [ ] **脚本防卡顿与分步落盘**：长耗时统计/自助法脚本按步骤即时落盘中间 CSV，并内嵌耗时检测（单步超正常基线 2 倍即熔断排查优化）。

---

## Gate 8：目标期刊投稿合规（Journal Submission Compliance）
- [ ] **摘要与关键词**：核对目标期刊要求（如 *CVET* 要求 `Purpose / Methods / Results / Conclusions` 结构化摘要、4–6 个关键词、正文总字数上限）。
- [ ] **评审模式**：核对期刊是 `single-blind` 还是 `double-blind`，确保 Cover Letter 与 Title Page 表述不冲突。
- [ ] **图件与版面**：按期刊标准导出高分辨率图件（如 `600 DPI RGB` PNG + 矢量 PDF）、规范子图编号（如小写 `a, b, c`、去图内标题、`Fig. 1` 结尾无句号）、正文嵌图并加自动页码。
- [ ] **参考文献与占位符**：补全可检索文献的官方 DOI；正式提交前清除 Title Page、Cover Letter 与数据声明中的所有个人与链接占位符。
