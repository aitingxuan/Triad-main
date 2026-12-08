# 语义仲裁稠密融合（SAF）——LLM 决策 + 稠密渲染的 LoRA 两阶段（SFT + GRPO）方案

> **版本说明（取代旧版 SMFA）**
> 本文**取代**旧版《语义调制融合适配器（SMFA）》的框架。旧版把 VLM 定位成"输出低维调制 (h,Z) 的特征源"，真正的决策落在解码器里——这会被质疑"VLM 只是昂贵特征，小头可替代"。本版把**决策权上移到 LLM**：LLM 同时做①**调度决策**（路由/弃权/升级/工具编排/语义归因）与②**语义调制**（驱动稠密融合）；一个**稠密渲染器**降级为"被 LLM 调度的工具"。训练主线改为你的构想——**LoRA 两阶段：Stage 1 SFT → Stage 2 GRPO**；渲染器只做一次**Stage 0 预热**后被冻结。
>
> **保留旧版有效的部分**：①专家校准（类别级百分位）、②保峰复合（防定位塌陷）、③B2/B2b/B3 oracle 上界当止损门、④算力解耦（7B 前向缓存 vs 训练主体）、⑤可证伪关卡（SQ）。
> **新增/升级**：①LLM 作**仲裁者**（统计证据 vs 语义证据的最终裁决）；②**调度决策空间**（路由/弃权/升级/工具序列）；③**语义冲突子集**作为"LLM 不可替代"的证明场；④**SFT 蒸馏 + GRPO（可验证奖励）**两阶段 LoRA；⑤分层消融矩阵（规则路由 / 小头路由 / 冻结LLM / 随机工具序）。

---

## 0. 设计原则：LLM 必须是"决策者"，而不是"特征"

先立一条硬判据，后面所有设计都服从它：

> **只有当决策依赖"语义内容"（图里是什么、缺陷长在哪、和什么混淆），而不是几个统计标量时，LLM 才不可替代。**

如果决策是 `f(conflict_score, entropy, #disagree)` 的函数，任何小头都能替代 → LLM 被质疑（AnomalyAgent 的 Table X 已踩过：确定性规则复现了约一半增益）。因此本方案把 LLM 的价值锚定在**三类只有大模型能做的调度决策**上：

1. **语义冲突归因**：K 个专家图打架时，LLM 读原图判断"为什么打架"——"A 检测到的是印刷 logo（语义误报），B 检测到的是真划痕"。这需要看图定位 + 常识，统计阈值永远分不清"印刷图案上的热点"和"真缺陷"。
2. **开放式工具编排**：LLM 决定**看哪块裁剪、放大到多少、对比哪两个专家、在裁剪/高分辨率上重跑哪个专家、用什么假设去验证、按什么顺序**——这是一组带参数的结构化调用序列，小头做不出"生成一个裁剪框 + 一个待验证假设"。
3. **升级/提问/综合/反思**：LLM 决定"向人问什么"（不是"是不是缺陷"，而是"这是规范定义的划痕还是反光"）、把人类答案综合成决策与解释、并把经验写成可复用条目。

**仲裁原则**：统计工具（校准后的单专家、融合器、风险校准器）只提供**证据与建议**，**最终决定由 LLM 下**。LLM 可以"推翻"校准器的统计建议（例如统计说"接受"，但 LLM 看到规范级细微缺陷 → 覆盖为"升级"）。这就是"调度决策"的实质，也是相对旧版最本质的升级。

---

## 1. 动机、证据与问题形态

### 1.1 为什么不是"再做一个动作选择器"
AnomalyAgent 式做法让 VLM 在**预设融合算子库**里选一个（consensus/median/weighting/…），只能"点菜"、不能改配方、更写不出新图，且增益很小（action-bank 消融里几何/一致性动作几乎从不被选中）。本方案让 LLM **既决定策略又供给连续语义**，由渲染器生成稠密图，表达力不封顶，同时把"决策"牢牢放在 LLM。

### 1.2 oracle 上界给出的硬约束（沿用旧版实测）
对 MuSc + AnomalyCLIP 在 MVTec 上做"作弊上界"评测：

|（bestIoU，越高越好）| bottle | cable | 含义|
|---|---|---|---|
| best_single | 0.680 | 0.435 | 部署可用基线 |
| **B2 逐图 oracle** | 0.709 (+0.03) | 0.449 (+0.01) | **整图级路由几乎没用** |
| **B2b 区域 oracle** | 介于 B2 与 B3 | 同左 | **区域级融合的现实上界** |
| **B3 逐像素 oracle** | 0.934 (+0.25) | 0.796 (+0.36) | **像素级存在大量真实互补性** |

两个硬事实：
1. **`B2 ≈ best_single`** → 整图级"选一个专家"空间很小。**但这恰恰说明 `ROUTE(k)` 是一个真实但有界的决策**——LLM 需要学会"在结构族就路由到最优专家、别硬融"，在逻辑族才上稠密融合。
2. **`B3 ≫ best_single`** → 稠密、选择、**保峰**的融合才是主战场。

### 1.3 定位塌陷（必须保峰）
历史实验：校准后**平均**把 pixel AUROC 0.799→0.873（排序变好），但 IoU 0.127→0.076（定位塌）。**定位不能靠平均**，必须保峰复合。

### 1.4 新增证据维度：LLM 的"用武之地"= 语义冲突
把测试集按"冲突能否被统计解释"拆成两层：
- **统计可分子集**（易）：专家分歧可由 conflict score / 区域重叠率解释 → 小头即可。
- **语义冲突子集**（难）：分歧源于**语义混淆**——印刷/logo/反光/背景纹理/规范级微缺陷。这里统计量几乎无法区分"该信谁"，**只有看图理解才能裁决**。

**论文的关键论证就落在"语义冲突子集"上：在这里 LLM 必须显著赢过规则路由/小头路由；在易子集上两者持平（说明 LLM 不是靠统计蒙对）。**

---

## 2. 架构

```
 专家图 M̃_1..M̃_K（类别级校准, §2.1）
 RGB ──► 轻量特征编码器 E(x)
        │
        ▼
 ┌──────────────── LLM 决策策略 π_θ（LoRA，§2.2）────────────────┐
 │  输入：RGB + 专家map-token + 冲突摘要 + 检索到的先例           │
 │  输出：① plan（语义冲突归因，一句话）                          │
 │        ② action ∈ {ROUTE/FUSE/LOOK/COMPARE/RERUN/RETRIEVE/    │
 │                     ABSTAIN(ESCALATE)/ACCEPT}                 │
 │        ③ fusion-code（regime + anchor 集 + 区域意图）          │
 │        ④ modulation (h, Z)（由隐藏态经小发射头, §2.2/2.3）      │
 └───────────────┬──────────────────────────────────────────────┘
                 │ 选出 FUSE/ROUTE + 调制
                 ▼
 ┌────────── 稠密渲染器 R_ψ（Stage 0 预热后冻结, §2.3）──────────┐
 │  U=Dec([M̃_1..M̃_K]⊕E(x))  ← FiLM/cross-attn 由 (h,Z)+code 调制  │
 │  w(x)=softmax(g(U')/τ)  →  F=Σ w_k M̃_k + 有界残差（保峰）      │
 └───────────────┬──────────────────────────────────────────────┘
                 ▼
        稠密 anomaly map F  →  图像分数 s=top-kmean(F)  →  ACCEPT / ESCALATE
```

### 2.1 专家校准（异构量纲，必须先做）
AnomalyCLIP 图量程约 `[0, ~4]`、MuSc 约 `[0,1]`，直接融合会互相否决。采用**类别级 1–99 百分位归一化**（只用无标签数据）：

\[
\tilde M_k(x)=\mathrm{clip}\!\left(\frac{M_k(x)-\mathrm P_1(M_k)}{\mathrm P_{99}(M_k)-\mathrm P_1(M_k)+\epsilon},0,1\right)
\]

> ⚠️ 图像级分数与融合必须用**跨图可比**的类别级归一化；逐图归一化会把每张图 top 值拉到 ≈1，使图像级 AUROC 退化到 0.5（已在评测脚本踩过）。

### 2.2 LLM 决策策略（策略头，负责"决策 + 语义"）
- **模型**：LLaVA-OneVision / LLaVA-NeXT 7B + **LoRA**（注意力 + MLP），可 4-bit。
- **输入**：RGB、各专家 map 的 token（共享 map-adapter + 专家身份嵌入）、冲突摘要（`R_i, T_q, 候选区域`）、（可选）规格文本、检索到的历史先例。
- **输出（受限文法/JSON schema）**：

```text
DECISION := {
  plan:   "印刷 logo 上的热点→忽略专家A；真实划痕→信专家B"   # 语义冲突归因
  action: "FUSE" | "ROUTE(k)" | "LOOK(box,scale)" | "COMPARE(i,j,region)"
        | "RERUN(k,box,res)" | "RETRIEVE(q)" | "ABSTAIN(question)" | "ACCEPT(label)"
  fusion_code: {regime:"peak"|"soft"|"single", anchors:[k...], region_intent:"..."}
  rationale: "..."                                 # 可解释/可审计
}
```

- **modulation 发射头**：LLM 末层隐藏态 → 小线性头输出 `(h ∈ R^d, Z ∈ R^{M×d})`（M≈16–64，区域查询）。**这不是 LLM 的"唯一输出"，而是它决策的一部分**：当 `action=FUSE` 时，`(h,Z)+fusion_code` 一起去调制渲染器。这样 LLM **既决策又供给语义**，彻底避开"VLM 只是特征"的质疑。

### 2.3 稠密渲染器（被 LLM 调度的工具，负责稠密部分）
把 K 张校准图与 RGB 轻量特征拼接，得到 `U(x)∈R^{C×H×W}`；`fusion_code` 决定 regime 与 anchor 先验（如对 anchor 专家的通道加权、对非 anchor 的抑制强度），`(h,Z)` 经 cross-attn 给出逐位置 FiLM：

\[
a(x)=\mathrm{CrossAttn}(Q=U(x),K{=}V{=}Z),\quad
\gamma=1+\tanh(W_\gamma[h;a]),\ \ \beta=W_\beta[h;a],\ \ U'=\gamma\odot U+\beta
\]
\[
g_k(x)=f_k(U'),\qquad w(x)=\mathrm{softmax}_k\big(g(x)/\tau\big)
\]
\[
F(x)=\underbrace{\sum_k w_k(x)\tilde M_k(x)}_{\text{保峰加权}}+\ \beta_r\,\mathrm{clip}(r(x),0,1)
\]

- `regime="single"`（即 `ROUTE(k)`）时，渲染器退化为恒等返回 `M̃_k`——**融合器天然支持"不融合就退回单专家"**，对上 §1.2 的 B2 事实。
- `τ` 可退火：`τ→0` 近似逐像素 one-hot（保峰最强），`τ` 适中为软融合。
- **渲染器在 Stage 0 预热后冻结**，GRPO 阶段它是"环境"的一部分（贵在 LLM，不贵在这里）。

### 2.4 多轮 + 反思 + 升级（标注 copilot 闭环，轻量版）
- **多轮**：`LOOK/COMPARE/RERUN/RETRIEVE` 可循环，直到 `ACCEPT` 或 `ABSTAIN`。多轮是动作空间的一部分（SFT 里给轨迹样本，GRPO 里多轮 rollout）。
- **升级（ABSTAIN）**：给人类的"最小信息包" = `{倾向决策 + 置信度, 最关键的裁剪/map 区域, 我在纠结什么(一句话), 相似历史先例}`；人类回 `标签(+可选理由)`。
- **反思写记忆**：人类裁决后进入 REFLECT，LLM 对比"我 vs 人"→ 生成 `{签名, 决策, 置信, provenance}` 写入**案例记忆库**（检索工具 `RETRIEVE` 读它）。
- **记忆是环境的一部分**：训练用**流式**协议（先见先入库、评分在未来样本上）。冷启动用少量已标注校准集/源域标签种库；随后每次升级=一条免费带标签样本 → 自动覆盖率↑、升级率↓（"预热曲线"是论文主图）。

### 2.5 关键：决策与渲染的"权责划分"
| 谁| 负责| 是否中心 |
|---|---|---|
| **LLM** | 语义归因、路由/弃权/升级、工具序列、fusion-code、语义调制、解释、反思写库 | **是（决策者）** |
| 渲染器 R_ψ | 把 fusion-code+调制 落成稠密保峰权重场 | 否（工具） |
| 校准器 / 单专家 | 提供统计证据与建议 | 否（资源） |

> 这张表就是"主线是大模型、它在做调度决策、其它都是工具"的可书面化表述，用来顶住"本末倒置"的质疑。

---

## 3. 训练：LoRA 两阶段（Stage 1 SFT → Stage 2 GRPO）+ 渲染器预热

总览：**Stage 0 预热渲染器（非 LoRA，监督）→ Stage 1 LoRA-SFT（学决策+出调制）→ Stage 2 LoRA-GRPO（用可验证+下游奖励精调决策）**。渲染器在 SFT 阶段冻结，GRPO 阶段也冻结；**唯一被 RL 训练的参数是 LLM（LoRA + 调制发射头）**。这与"主线是大模型"完全一致。

### 3.0 前置：可验证环境（verifiable tool environment）
把动作空间做成一个可回放、奖励可计算的 gym 式环境：
- **工具确定性**：`LOOK/COMPARE/RERUN/RETRIEVE` 返回确定性结果（裁剪、重跑、检索都是确定映射）。
- **人类仿真**：`ABSTAIN` 在训练流返回**真实标注**（GT），仅用于①模拟人类应答、②终局打分；**GT 绝不进入输入特征/检索键**（防泄漏）。
- **终局可验证**：`ACCEPT` 的奖励用 GT 判定对错；`FUSE/ROUTE` 的定位奖励用 GT 算下游指标。

> 这个环境是"能对 LLM 做 RL"的关键——它让 reward 稠密、可计算、可归因，避免旧版"奖励稀疏 + GRPO 损失写错"的双重坑。

### 3.1 Stage 0：渲染器预热（非 LoRA，稠密蒸馏冷启动）
目标：先把渲染器 `R_ψ` 训成"**会融合、且保峰**"的稠密模块（此时调制用恒等 `γ≡1,β≡0`）。这是旧版 Stage 1 的可微部分，原样保留。

**(a) 软 oracle 融合场 `y(x)`**（只在 source 训练集用 GT）：
\[
c_k(x)=1-|\tilde M_k(x)-g(x)|,\qquad
y_k(x)=\frac{\exp(c_k(x)/\rho)}{\sum_j\exp(c_j(x)/\rho)}
\]
（可在空间邻域平滑 `c_k`，使老师更稳。）

**(b) 损失**：
\[
\mathcal L_0=\underbrace{\mathcal L_{\text{dice}}+\mathcal L_{\text{bce}}}_{\text{融合图}\to GT}
+\lambda_d\mathcal L_{\text{distill}}(w;y)
+\lambda_p\mathcal L_{\text{peak}}
+\lambda_c\mathcal L_{\text{calib}}
\]
\[
\mathcal L_{\text{peak}}=\frac1{|\Omega|}\sum_x\mathrm{ReLU}\big(\max_k\tilde M_k(x)-F(x)\big)\quad(\text{直接对上定位塌陷})
\]

**(c) 训练**：只训 `ψ`（解码器 + map-adapter），冻结/不接 LLM。产出 `R_ψ*`，之后全程冻结。**这是旧版 M1（无 VLM 的 Tier-B 地基），必须先过 SQ1。**

### 3.2 Stage 1：LoRA-SFT（学"决策 + 调制"，可微、稳定）
目标：让 LLM 学会①输出合法决策（plan/action/fusion_code）、②输出**有用的调制**。两条监督信号叠加。

**(a) 训练数据三源（全部来自 source 域，不进 target GT）**
1. **强模型蒸馏**：用 GPT-4o 级模型在 evidence 上生成 `DECISION`（含 plan），并**用 §3.0 环境回放过滤**——只保留"决策正确（对错/定位增益达标）+ 格式合法 + 过程简洁"的轨迹。得到高质量 `(state → DECISION)` 监督。
2. **合成语义冲突集**：注入已知混淆源（印刷文字/反光/背景纹理/规范级微缺陷），**原因标签已知** → 教师写"为什么冲突、该信谁"的 `plan`，专门监督"语义归因"。
3. **oracle 决策样本**：用 GT 选最优 `ROUTE(k)/FUSE(regime,anchors)`（对上 B2/B2b），配模板化 rationale，保证"正确决策"信号充足。

**(b) 两个损失**
- **决策 token 损失**（标准 SFT，作用于 DECISION 的 plan/action/code/rationale token）：
\[
\mathcal L_{\text{sft}}=-\sum_t \log\pi_\theta(d_t\mid d_{<t},c)
\]
- **辅助渲染损失**（让 LLM 的调制真的有用；只用 source GT）：
\[
\mathcal L_{\text{render}}=\mathcal L_{\text{dice}}(F_{\hat a},g)+\lambda_p\mathcal L_{\text{peak}}(F_{\hat a},\{\tilde M_k\}),\quad F_{\hat a}=R_{\psi^*}\big(\tilde M, E(x), \mathrm{code}_\theta, (h,Z)_\theta\big)
\]
\[
\mathcal L_{\text{Stage1}}=\mathcal L_{\text{sft}}+\lambda_r\mathcal L_{\text{render}}
\]
> `L_render` 把 LLM 的 `(h,Z)+code` 经**冻结渲染器**回传到 LoRA——这就是"VLM 语义先验真正参与融合"的可微实现，但**决策仍由 LLM 的 token 输出主导**。

**(c) 训练**：LoRA + 调制发射头可训练；渲染器冻结；bf16 + grad-ckpt，bs 1–4（详见 §6）。

### 3.3 Stage 2：LoRA-GRPO（用可验证 + 下游奖励精调决策）
**为什么还要 RL**：SFT 学的是"像老师"，但我们要优化的是**排序/阈值型、不可微**的下游指标（pixel AP、image AUROC、best-IoU）+ **成本**（人类查询、工具数）。用 GRPO 在**离散决策序列**上直接优化。

**(a) 策略与动作**：状态 `c` = (evidence, 先例, 多轮历史)；动作 = 一段决策序列（token）。渲染器冻结，`F=` 渲染 `(code,mod)`；奖励对该 F 计算。

**(b) 奖励分解（关键：让"语义归因"有可学信号）**
\[
r = w_1\,r_{\text{task}} + w_2\,r_{\text{attr}} + w_3\,r_{\text{loc}} + w_4\,r_{\text{eff}} - \text{penalty(非法/格式)}
\]
- `r_task`：`ACCEPT` 与 GT/人类一致（labeling 正确性）。
- **`r_attr`：语义冲突归因正确**——只在合成冲突子集给（原因已知）。这是"LLM 不可替代"的**唯一可学、可验证信号**，小头拿不到。
- `r_loc`：所选 `FUSE/ROUTE` 经冻结渲染器后的 `pixelAP / AUPRO / bestIoU`（对数或相对 best_single 的增益，避免量纲问题）。
- `r_eff`：`−#tools −λ_h·#ABSTAIN`（省人省算力）。

**(c) 组相对优势 + 正确 GRPO 目标（务必修正旧 bug）**
参考策略 `π_ref` = **Stage-1 SFT 模型**（防语义漂移）。
\[
\hat A_i=\frac{r_i-\mathrm{mean}(r_{1:G})}{\mathrm{std}(r_{1:G})+\varepsilon},\qquad
\rho_i=\frac{\pi_\theta(a_i\mid c)}{\pi_{\theta_{\text{old}}}(a_i\mid c)}
\]
\[
\mathcal L_{\text{GRPO}}(\theta)=-\frac1G\sum_i\min\!\big(\rho_i\hat A_i,\ \mathrm{clip}(\rho_i,1{-}\epsilon,1{+}\epsilon)\hat A_i\big)+\beta\,\mathrm{KL}\big(\pi_\theta\|\pi_{\text{ref}}\big)
\]
> **⚠️ 旧 `IAD_decision_agent` 的 Stage2 实现 bug**：那里 `ratio=ones_like(logp)`，`surr=min(ratio*adv,...)=adv`（常数无梯度），`logp` 从未乘进 loss，真正有梯度的只剩 `β·KL`（把扰动拉向 0）。**这里必须让 `logp` 真正进入损失**：标准实现是 `-(logp * adv).mean()` 并正确计算 `ρ`（对 old policy）。只有 KL 的"GRPO"不是 RL。

**(d) 多轮 rollout + RLOO**：每条轨迹可能多步（工具序列），advantage 用**leave-one-out 基线**（RLOO），sequence-level 或 token-level 分配；`G=4–8`。渲染器在前向中调用、不回传梯度。

### 3.4 伪代码（Stage 0 / 1 / 2）
```python
# ---------- Stage 0: 渲染器预热（非 LoRA） ----------
for x, g in source_train:
    Mt = [calibrate(mk) for mk in expert_maps[x]]
    w, F = renderer(Mt, feat(x), mod=None)          # 恒等调制
    y = soft_oracle_field(Mt, g)
    loss = dice(F,g)+bce(F,g)+ld*distill(w,y)+lp*peak(F,Mt)+lc*calib(F,g)
    step(loss); renderer.trainable = True
renderer.freeze()                                    # 之后全程冻结

# ---------- Stage 1: LoRA-SFT ----------
for state, decision in sft_data:                     # 三源数据(蒸馏/合成冲突/oracle)
    d = decision  # plan/action/fusion_code/rationale (token)
    plan_tokens = d["plan_tokens"]
    logp_dec = policy.logprob(plan_tokens, cond=state)
    loss_sft = -logp_dec.mean()
    h, Z = policy.emit_mod(state)                    # 调制发射头
    F = renderer(Mt, feat(x), code=d["fusion_code"], mod=(h,Z))  # 渲染器冻结
    loss_render = dice(F,g)+lp*peak(F,Mt)
    step(2*loss_sft + lr*loss_render)                # 只更 LoRA + 发射头

# ---------- Stage 2: LoRA-GRPO（多轮，可验证奖励） ----------
pi_ref = snapshot(policy)                             # Stage-1 模型
for c in rollout_states:
    trajs = [rollout(policy, c, env, turns<=Tmax) for _ in range(G)]
    rewards = [reward(traj, env) for traj in trajs]  # r_task+r_attr+r_loc+r_eff
    A = leave_one_out(rewards)                        # RLOO
    for a, adv in zip(trajs, A):
        rho = exp(policy.logprob(a) - old_logprob(a))  # 正确 ratio(对 old）
        surr = min(rho*adv, clamp(rho,1-e,1+e)*adv)
        loss = -surr.mean() + beta*kl(policy, pi_ref)  # logp真正参与
    step(loss)                                         # 只更 LoRA + 发射头
```

---

## 4. 为什么这个方案"可行"（把重活和训练主体解耦）

1. **稠密输出不落在 LLM 上**：`K×H×W` 的生成由渲染器完成（5–20M 参数，256–518 分辨率单卡），绕开"7B 做 dense 预测"的算力/稳定性问题；LLM 只出决策 token + 低维调制。
2. **LLM 前向可离线缓存**：把 `(map-token 嵌入, h, Z, 冲突摘要)` 对全训练集跑**一次** VLM 前向缓存成 npz（大卡/4-bit 做），渲染器训练与多数 GRPO 前向**不需要 7B 在场**；只有 GRPO 采样需要 LLM 前向，可放到大卡或分批。
3. **RL 只在 LLM 的离散决策上、渲染器冻结**：奖励需要的渲染与指标都便宜；组相对优势（RLOO/GRPO）+ 参考策略 KL 压方差，避免"在稠密像素上做 RL 方差爆炸"。
4. **冷启动降方差**：Stage 0 先把渲染器训好，Stage 1 SFT 先把 LLM 训成"会像老师决策"，Stage 2 只做小幅策略精调。
5. **已有资源**：`calibration.py`（校准）、`evaluator.py`（oracle/指标）、LLaVA-NeXT LoRA 栈、已 dump 的逐专家 float32 map（作渲染器输入与 map-token）。旧 `IAD_decision_agent` 的 GRPO trainer 可复用，**但必须先修 §3.3(c) 的 logp bug**。

---

## 5. 科学问题与消融（每条都要能证伪；重点是"LLM 不可替代"）

所有对照用**同一动作空间、同一预算**，并**分层报指标**（语义冲突子集 vs 易子集）。

| # | 问题 | 实验 | 判据 |
|---|---|---|---|
| **SQ0 上界门** | 这对专家池有没有融合空间？ | `B2b−best_single`（区域 oracle）在结构族是否明显 >0 | ≈0 → 止损，改补专家 |
| **SQ1 渲染器会不会融合** | Stage0 是否打败 best_single / mean·median | Stage0 vs best_single / 均值 / 动作库 | bestIoU、pixel AP ≥ best_single |
| **SQ2 VLM 调制是否必要** | 把 `(h,Z)` 归零 / 换随机 Z | FiLM 归零探针 | 归零后显著下降 → 调制必要 |
| **SQ3① LLM 决策是否必要（核心）** | **规则路由 / 小头路由（同动作集，只能看统计）** vs 训练后 LLM | 分层：语义冲突子集 vs 易子集 | **语义冲突子集上 LLM 必须显著赢、小头必须崩；易子集持平** |
| **SQ3② 是不是"训练后的决策"** | 冻结 LLM / 随机 LLM vs 训练后 | 同预算对比 | 训练后显著更优 |
| **SQ3③ 多轮/工具是否必要** | 打乱工具序 / 去掉 LOOK·COMPARE | 消融 | 多轮显著更好，否则砍掉 |
| **SQ4 RL 是否值得** | Stage2 vs 纯 Stage1 | image AUROC / AUPRO / best-IoU / 成本 | 有提升 → RL 成立；无 → 只用 SFT |
| **SQ5 保峰是否关键** | 软融合 vs `τ→0` 硬路由 vs 全图平均 | 定位指标 | 硬路由保峰、平均最差（对应 0.127→0.076） |
| **SQ6 路由/弃权是否有用** | 强制"永远融合" vs 允许 ROUTE/ABSTAIN | 结构族 bestIoU + 成本/风险 | 允许路由更优（对上 B2≈best_single 但有区域差异） |
| **SQ7 记忆/反思是否必要** | no-memory / no-reflect vs 完整 | 预热曲线、复用率 | 预热曲线显著更陡、负迁移更低 |

**三道防"退化成昂贵 attention / 摆设"的防线（各写成消融）**：
1. **保峰复合 + SQ5**：证明增益来自**选择/覆盖**而非平滑；
2. **FiLM 归零探针（SQ2）**：证明结果**因果依赖**调制；
3. **SQ3 分层消融**：证明 LLM 决策在**语义冲突**上有**独立于统计量**的贡献（这是全文最硬的证据）。

---

## 6. 算力 / 数据预算 + 设备矩阵

| 组件 | 参数量 | 训练阶段 | 8GB 单卡 |
|---|---|---|---|
| LLM（LLaVA-7B） | 冻结主干 + **LoRA(~10–40M)** + 调制发射头 | Stage1 SFT / Stage2 GRPO | 训练需 ≥24GB；8GB 仅 4-bit 推理缓存 |
| 稠密渲染器 `R_ψ` | 5–20M | **Stage0 全训**，之后冻结 | ✅ 256–518 单卡 |
| map-token adapter | ~几 M | 随渲染器 | ✅ |
| 专家图 | — | **已预 dump，离线复用** | 训练不跑专家 |

**设备解耦（关键）**：
1. `extract_vlm_features.py`：对全训练图跑**一次** VLM 前向，缓存 `(map-token 嵌入, h, Z, 冲突摘要)` 到 npz（大卡/4-bit 做，限制分辨率/块数以控显存）。
2. `train_stage0_renderer.py` / `train_stage1_sft.py`：只读缓存 + 已 dump 专家图，**7B 不必须在场**，8GB 可跑 Stage0 与 SFT 的数据侧。
3. `grpo_stage2.py`：需要 LLM 采样前向 → 大卡；或用"离线轨迹重放 + 小步 on-policy"折中。

**数据**：MVTec AD（15 类）+ VisA；像素级 GT 已有；**推理时无标签**（校准用无标签百分位，弃权/触发用置信）。合成语义冲突集在 source 域构造，target 严格零训练。

---

## 7. 与相关工作的区别（论文站位）

- **vs AnomalyAgent（有限动作选择）**：离散算子选择 → **LLM 决策 + 渲染器出逐像素保峰权重场**；只推理 → **SFT+GRPO 两阶段训练 LoRA**；不动定位塌陷 → **保峰 + oracle 蒸馏**；且用**语义冲突子集**证明 LLM 决策不可替代（AnomalyAgent 没做）。
- **vs 无条件稠密融合（mean/product/median/max）**：它"到处融合"导致定位塌陷；本方案是**选择性、保峰、语义仲裁**，并把 `best_single` 作为可回退特例（`ROUTE`）。
- **vs 旧版 SMFA（VLM 仅调制）**：把决策从解码器上移到 LLM（见 §2.5 权责表），LLM 同时决策 + 出调制；训练从"密集蒸馏"升级为"**SFT 学决策 + GRPO 优化下游**"，并新增 LLM 不可替代性证据。
- **vs AnomalyLVM / GRPO-Anomaly / HyCo-IAD**：它们或单模型伪标签、或让 LVLM 直接出决策；本方案 RL 只训 LLM 的**调度决策 + 低维调制**、渲染器冻结、奖励含**语义归因**与**定位指标**，并有稠密监督冷启动。
- **vs DGF（IAD_decision_agent 区域路由）**：那里是"选主专家+有界精修"；本方案升级为"LLM 仲裁 + 稠密渲染"，用 `B2b` 上界直接量距天花板还有多远。

---

## 8. 里程碑（映射到现有代码）

| 里程碑 | 内容 | 落到代码 | 通过条件 |
|---|---|---|---|
| **M0 上界门** | 三档 oracle（best_single/B2/**B2b**/B3）+ 缺陷族 headroom | `_work/dumps/eval_expert_maps.py` | 结构族 `B2b−best_single>0` |
| **M1 Tier-B 地基（先做）** | 不接 VLM：渲染器 + GT 蒸馏 + 保峰 | 新 `fusion_adapter`（复用 calibration/evaluator） | bestIoU、pixelAP ≥ best_single，且优于 mean/动作库（**SQ1**） |
| **M2 接 LLM 决策** | map-token adapter + 决策 schema + 调制发射头；SFT 先跑通 | 复用 `vlm_arbiter.py` 的 LLaVA 加载，加受限文法 | **SQ2** 归零探针 + SFT 合法率达标 |
| **M3 LoRA-SFT 成型** | 三源数据蒸馏 + 辅助渲染损失 | 新 `train_stage1_sft.py` | 语义冲突子集上 `plan` 归因正确率达标 |
| **M4 GRPO 策略微调** | 可验证环境 + 分层奖励 + 正确 GRPO | 新 `grpo_stage2.py`（**修 logp bug**） | **SQ3①/②、SQ4** 通过 |
| **M5 泛化 + 补专家** | 文本/跨类条件；`annotate/models` 补部件/逻辑专家 | 扩逻辑族 | 逻辑族不再"两专家都≈0" |
| **M6 产出** | 同一张融合图既供**标注射出(IoU)**又供**决策(图像分数)** | 接回 labeling copilot | 两个 KPI 都不降 |

---

## 9. 风险与止损

1. **B3 很乐观（GT 逐像素作弊），别当目标**：真实增益以 **`B2b−best_single`** 为准；M0 若不 >0 → 立刻止损，改"补互补专家"而非更好的融合/决策器。
2. **LLM 可能只等于规则/统计**：靠 **SQ3 分层消融**卡死——语义冲突子集必须显著赢、易子集可持平。若赢不了 → 诚实降级为"统计条件场"，或承认该子集统计可分。
3. **"一个 CNN 也能做"的质疑**：必须靠"语义冲突子集上小头路由崩、LLM 赢"来立住，而不是靠 in-distribution AUROC。
4. **定位塌陷**：`L_peak` + 退火 `τ` + 连通域正则；`regime=single` 作兜底。
5. **GRPO 不稳/奖励稀疏**：先 SFT 冷启动；RLOO + 参考策略 KL；若 RL 不稳就退回 **SFT + 强 prompting + 记忆**，用"语义冲突子集 + 成本/复用曲线"卖点，论文仍成立。
6. **逻辑缺陷无解**：`missing_*`/`cable_swap` 两专家 IoU≈0 → 融合/决策变不出东西，M5 必须补部件/逻辑专家，结论上明确"逻辑族靠专家覆盖"。
7. **合成冲突"太假"**：用真实缺陷 + 真实干扰源（印刷/反光/规范微缺陷），并留真实冲突集评测，防过拟合合成分布。
8. **记忆负迁移/污染**：低相似拒用 + provenance + 置信门控 + 去重投票 + episodic→semantic 巩固/遗忘。

---

## 10. 一句话结论

**把"融合"重构成"LLM 仲裁 + 稠密渲染"**：LLM 作为**决策者**（语义冲突归因 / 路由·弃权·升级 / 工具编排 / 融合策略 / 语义调制 / 反思写记忆），渲染器作为它调度的**保峰稠密工具**；用**Stage 0 渲染器预热 → Stage 1 LoRA-SFT（学决策+出调制）→ Stage 2 LoRA-GRPO（可验证+下游+效率奖励，修好 logp 损失）**两阶段训练 LLM；用 **B2b 上界当止损门**、用**语义冲突子集 vs 易子集的分层消融**证明"LLM 在做真正不可替代的调度决策"。这样既满足"主线必须是大模型、必须发挥调度决策作用"，又保住了 SMFA 里可行的部分（校准/保峰/解耦/可证伪），并给出可落地的 SFT→GRPO 训练路径。

---

### 附：待办（与现有评测衔接）
- [ ] `eval_expert_maps.py` 跑 `B2/B2b/B3`，定 SQ0（Go/No-Go）。
- [ ] 构造**合成语义冲突集 + 原因标签**（印刷/反光/规范微缺陷），这是 SQ3① 与 `r_attr` 的前提。
- [ ] M1：无 VLM 的"保峰渲染器 + GT 蒸馏"基线（SQ1）。
- [ ] M2–M3：决策 schema + 受限文法 + 三源 SFT 数据 → `train_stage1_sft.py`。
- [ ] M4：可验证环境 + 分层奖励 + **修正版 GRPO**（`-(logp·adv)+βKL`）→ `grpo_stage2.py`。
- [ ] 分层评测脚本：语义冲突子集 / 易子集 / 结构族 / 逻辑族，分别报 AUROC、pixelAP、bestIoU、人类查询数、工具数。
