# 语义调制融合适配器（SMFA）：VLM 语义先验 + 轻量像素级适配器的两阶段训练方案

> **一句话**：VLM（冻结 / LoRA）**不直接生成逐像素场**，而是输出"全局语义向量 + 区域查询"这种**低维调制**；一个从头训练的**轻量融合解码器**在该调制下**逐像素地生成保峰的融合权重与 anomaly map**。
> 路线一（RL 生成连续融合参数）与路线二（轻量像素级适配器 + VLM 语义先验）在本方案里被合并成一条流水线：**路线一 = 策略头，路线二 = 渲染器**。
> 训练分两阶段：**Stage 1 = 稠密监督蒸馏（可微、冷启动）**，**Stage 2 = GRPO 策略微调（优化不可微的下游指标）**。

---

## 0. 动机与实测依据

### 0.1 为什么不是"再做一个动作选择器"

AnomalyAgent 这类做法让 VLM 在**有限的、人工预设的融合算子库**里选一个（consensus / median / weighting / disagreement-correction…），VLM 只能"点菜"，不能改配方，更不能写出一张新的图。它带来的增益很小（其 action-bank 消融里几何/一致性动作几乎从不被选中），也回答不了"某个空间区域该信谁"。

### 0.2 实测给出的硬约束

我们对 MuSc + AnomalyCLIP 在 MVTec 上做了"作弊上界"评测，结论直接决定了方案形态：

| 量（bestIoU, 越高越好） | bottle | cable | 含义 |
|---|---|---|---|
| 最好单模型（best_single） | 0.680 | 0.435 | 部署可用的基线 |
| **B2 逐图 oracle**（每张图作弊选最好的专家） | 0.709 (+0.03) | 0.449 (+0.01) | **整图级路由几乎没用** |
| **B2b 区域 oracle**（每块网格作弊选专家） | 介于 B2 与 B3 之间 | 同左 | **区域级融合的现实上界** |
| **B3 逐像素 oracle**（每像素作弊选专家） | 0.934 (+0.25) | 0.796 (+0.36) | **像素级存在大量真实互补性** |

两个硬事实：

1. **`B2 ≈ best_single`**：在"整图"层面两专家几乎不互补 → **整图路由/决策没有空间**，做它没有意义。
2. **`B3 ≫ best_single`**：在"像素/区域"层面互补性很强 → **只有稠密、选择性、保峰的融合才有空间**。

同时，历史实验还表明：**校准均值把 pixel AUROC 从 0.799 抬到 0.873（排序变好），却把 IoU 从 0.127 压到 0.076**（`MULTI_IAD_EVIDENCE_ROUTING.md`）。也就是说**定位不能靠平均**：融合必须"保峰"，不能到处加权平均。

### 0.3 可行性约束（为什么做这个分解）

- **让 VLM 直接输出 `K×H×W` 的逐像素场：策略与算力都不可行**（VLM 空间分辨率不够、dense 预测训练不稳、7B 模型算力太大）。
- 但"VLM 只选离散动作"又太弱（见 0.1）。
- **折中且可行的分解**：**VLM 出低维/区域调制（连续、语义），小解码器出稠密逐像素权重（可微、可训）**。稠密部分由几百万~两千万参数的 CNN/Transformer 完成，VLM 只做前向出调制（前向可离线缓存，训练主体单卡即可，见 §5 设备矩阵）

---

## 1. 架构

```
  专家图 M̃_1..M̃_K ────────────────┐   (已逐图/逐类校准,  见 §1.1)
  RGB ──► 轻量特征编码器 E(x) ─────┤
                                    ▼
              ┌────────── 融合解码器（从头训练，小网络）──────────┐
              │   U(x) = Dec_φ([M̃_1..M̃_K] ⊕ E(x))              │
              │   ← FiLM/cross-attn 调制来自 VLM 的 (h, Z)       │
              └──────────────────────┬───────────────────────────┘
                                     │ 被调制
RGB + 专家map token + 冲突摘要(＋规格文本)                U'(x)
        │
        ▼
  VLM（冻结或 LoRA）─────────► h ∈ R^d   （全局语义向量）
        │                       Z={z_m}_{m=1..M} ⊂ R^d （区域查询）
        │  (可选) 文本 t：缺陷类型 / 规格
        │
        ▼  (连续、低维 —— 这是"VLM 真正参与融合"的地方)
                                     ▼
        g_k(x)=f_k(U'(x)) → w(x)=softmax(g(x)/τ) → F(x)=Σ_k w_k M̃_k + 残差
                                     ▼
                       融合 anomaly map → 区域置信 / 缺陷类型 → MeBin/评分
```

### 1.1 专家校准（异构量纲，必须先做）

AnomalyCLIP 的图量程约 `[0, ~4]`、MuSc 约 `[0,1]`，直接融合会互相否决。采用**类别级（跨图可比）的 1–99 百分位归一化**（或 rank 归一化），只用无标签数据：

\[
\tilde M_k(x)=\mathrm{clip}\!\left(\frac{M_k(x)-\mathrm{P}_{1}(M_k)}{\mathrm{P}_{99}(M_k)-\mathrm{P}_{1}(M_k)+\epsilon},\,0,\,1\right)
\]

> 注意：**图像级分数**与**融合**必须用"跨图可比"的归一化（类别级），**不能**用逐图归一化——逐图归一化会把每张图的 top 值都拉到 ≈1，导致图像级 AUROC 变成 0.5（我们在评测脚本里已经踩过这个坑）。

### 1.2 融合解码器（渲染器，负责稠密部分）

把 `K` 张校准图与 RGB 轻量特征拼接，经一个轻量主干得到特征图 \(U(x)\in\mathbb R^{C\times H\times W}\)：

\[
U(x)=\mathrm{Dec}_\phi\big([\tilde M_1(x),\dots,\tilde M_K(x)]\oplus E(x)\big)
\]

### 1.3 VLM 语义调制（策略头，负责连续语义部分）

VLM 同时看到 RGB、各专家 map 的 token（共享权重的 map-adapter 编码 + 专家身份嵌入）、冲突摘要，以及（可选）自然语言规格/缺陷词表，输出：

- 全局语义向量 \(h\in\mathbb R^{d}\)
- \(M\) 个区域查询 \(Z=\{z_m\}_{m=1}^{M}\subset\mathbb R^{d}\)（\(M\sim16\!-\!64\)，Perceiver/Mask2Former 式）

**为什么必须是"区域查询"而不是单个全局向量**：一个全局标量向量只能做全局重加权，表达不了"在哪些空间区域该抑制"，会退化成一个昂贵的 attention。用区域查询做**空间可变**的调制，既保留空间表达力，输出维度又只有 \(M\times d\)（几百~几千维），完全可行。

**FiLM 调制注入**（由区域查询对 \(U\) 做 cross-attention，得到逐位置的 \(\gamma,\beta\)）：

\[
a(x)=\mathrm{CrossAttn}\big(Q=U(x),\,K=V=Z\big)
\]
\[
\gamma(x)=1+\tanh\!\big(W_\gamma\,[\,h;a(x)\,]\big),\qquad
\beta(x)=W_\beta\,[\,h;a(x)\,]
\]
\[
U'(x)=\gamma(x)\odot U(x)+\beta(x)
\]

### 1.4 逐像素权重与保峰复合（这才是"真正融合"）

\[
g_k(x)=f_k\big(U'(x)\big),\qquad
w(x)=\mathrm{softmax}_k\!\Big(\frac{g(x)}{\tau}\Big)
\]

**保峰复合**（像素主干始终来自被选中的单专家，避免平均稀释峰值）：

\[
F(x)=\sum_{k=1}^{K} w_k(x)\,\tilde M_k(x)\;+\;\beta_r\,\mathrm{clip}\big(r(x),0,1\big)
\]

其中 \(\tau\) 是可退火的温度：\(\tau\) 趋小则 \(w\) 近似 one-hot（逐像素路由，保峰最强）；\(\tau\) 适中则为软加权融合。`\beta_r` 为有界残差（默认 0，作为消融）。

> **这里"融合"与"选动作"的根本区别**：输出的是**连续逐像素权重场 \(w(x)\)**，不是从算子库里挑一个 ID；权重由语义和证据共同决定，且按像素/区域变化。**图像级分数** \(s=\text{top-k mean}(F)\)（用同一张 \(F\)，保证图—像一致）。

---

## 2. 两阶段训练

### 2.1 Stage 1：稠密监督蒸馏（可微、冷启动）

目标：先把解码器训成"**能融合、且保峰**"的稠密模块，用 GT 构造一个**软 oracle 融合场**作为老师，比动态伪标签更干净。

**(a) 构造软 oracle 场 \(y(x)\)**（只在 train 集用 GT，推理时不用）：

\[
c_k(x)=1-\big|\tilde M_k(x)-g(x)\big|,\qquad
y_k(x)=\frac{\exp\!\big(c_k(x)/\rho\big)}{\sum_{j}\exp\!\big(c_j(x)/\rho\big)}
\]

（可在 \(x\) 的邻域内对 \(c_k\) 做平滑，使老师信号更稳定。）

**(b) 损失**：

\[
\mathcal L_1=\underbrace{\mathcal L_{\text{dice}}+\mathcal L_{\text{bce}}}_{\text{融合图}\to GT}
+\lambda_d\underbrace{\mathcal L_{\text{distill}}}_{\text{学 oracle 分配场}}
+\lambda_p\underbrace{\mathcal L_{\text{peak}}}_{\text{保峰}}
+\lambda_c\underbrace{\mathcal L_{\text{calib}}}_{\text{置信校准}}
\]

\[
\mathcal L_{\text{dice}}=1-\frac{2\sum_x F(x)g(x)+\epsilon}{\sum_x F(x)+\sum_x g(x)+\epsilon}
\]

\[
\mathcal L_{\text{bce}}=-\frac{1}{|\Omega|}\sum_x\Big[g(x)\log F(x)+(1-g(x))\log\big(1-F(x)\big)\Big]
\]

\[
\mathcal L_{\text{distill}}=-\frac{1}{|\Omega|}\sum_x\sum_{k=1}^{K} y_k(x)\log w_k(x)
\]

\[
\mathcal L_{\text{peak}}=\frac{1}{|\Omega|}\sum_x \mathrm{ReLU}\Big(\max_k \tilde M_k(x)-F(x)\Big)
\quad\text{（惩罚"融合结果低于最强专家"，直接对上定位塌陷问题）}
\]

\[
\mathcal L_{\text{calib}}=\mathrm{BCE}\big(\text{top-k}(F),\,y_{\text{img}}\big)
\]

**(c) 训练方式**：**VLM 冻结或仅 LoRA**；解码器 \(\phi\) 全量训练。全部可微，稳定收敛，作为冷启动。

> 推理时的"先验"来自 VLM：\(h,Z=\mathrm{VLM}(\text{RGB},\text{map tokens},\text{冲突摘要})\)。Stage 1 可先用**恒等调制**（\(\gamma\equiv1,\beta\equiv0\)）把解码器单独训稳，再加入 VLM 调制微调；这样"解码器会不会融合"与"VLM 调制有没有用"可以分开验证。

### 2.2 Stage 2：GRPO 策略微调（优化不可微的下游指标）

**为什么必须有 RL 这一段**：Dice/BCE 是**代理损失**，与我们真正关心的指标——**pixel AP、image AUROC、AUPRO、best-IoU**（排序型 / 阈值型）——并不完全一致，而这些指标**不可微**。GRPO 在低维策略上用这些真实指标当奖励，直接优化它们（GRPO-Anomaly / HyCo-IAD 已在异常检测上验证过 RL 微调 LVLM 的可行性）。

**(a) 策略**：把"VLM 调制头 + 区域查询投影"参数化为连续策略 \(\pi_\theta(a\mid c)\)，其中上下文 \(c\) = (RGB, 专家图 token, 冲突摘要, 规格文本)，动作 \(a\) = 连续调制参数（\(h,Z\) 的重参数化），用高斯采样 \(a_i\sim\pi_\theta\)（温度控制方差）。

**(b) 奖励**（用 train/val 的 GT 离线算，属训练信号，不违反推理无标签）：

\[
r(F)=\alpha_1\,\mathrm{pixelAP}(F,g)+\alpha_2\,\mathrm{AUPRO}(F,g)+\alpha_3\,\mathrm{imgAUROC}(s,g_{\text{img}})+\alpha_4\,\mathrm{bestIoU}(F,g)
\]

**关键是**：每采一个 \(a_i\)，用**冻结**的解码器 \(\phi\) 渲染 \(F_{a_i}\) 再算 \(r_i\)。所以 RL 只在**低维策略**上做，稠密部分被固定住 → 方差可控、算力可控。

**(c) 组内相对优势 + GRPO 目标**（带 KL 到参考策略 \(\pi_{\text{ref}}=\) Stage-1 策略，防止语义漂移）：

\[
\hat A_i=\frac{r_i-\mathrm{mean}(r_{1:G})}{\mathrm{std}(r_{1:G})+\varepsilon},
\qquad
\rho_i=\frac{\pi_\theta(a_i\mid c)}{\pi_{\theta_{\text{old}}}(a_i\mid c)}
\]

\[
\boxed{\;
\mathcal L_{\text{GRPO}}(\theta)=-\frac{1}{G}\sum_{i=1}^{G}\min\Big(\rho_i\hat A_i,\;\mathrm{clip}(\rho_i,1-\epsilon,1+\epsilon)\hat A_i\Big)\;+\;\beta\,\mathrm{KL}\big(\pi_\theta\,\|\,\pi_{\text{ref}}\big)\;}
\]

**(d) 训练方式**：解码器 \(\phi\) **冻结**（或极低学习率）；只更新调制头（含可选 LoRA）。每样本采 \(G\sim4\!-\!8\) 个动作 → 各自渲染 + 算奖励。

### 2.3 伪代码

```python
# ---- Stage 1: 稠密监督蒸馏（可微，冷启动）----
for x, g in train:                     # g: GT mask
    M_tilde = [calibrate(mk) for mk in expert_maps]      # §1.1
    h, Z = vlm(x, map_tokens, conflict_text)             # 冻结或 LoRA
    w, F    = decoder(M_tilde, feat(x), h, Z)             # §1.2-1.4
    y       = soft_oracle_field(M_tilde, g)               # §2.1(a)
    loss    = dice(F,g) + bce(F,g) + ld*distill(w,y) + lp*peak(F, M_tilde) + lc*calib(F,g)
    backprop(loss)                                        # 更新解码器 φ（+ 可选 LoRA）

# ---- Stage 2: GRPO 策略微调（优化不可微指标）----
for c, (x, M_tilde, g) in train_batch:
    G_acts = [sample(pi_theta, c) for _ in range(G)]
    rewards = []
    for a in G_acts:
        F = decoder(M_tilde, feat(x), h(a), Z(a))         # φ 冻结
        rewards.append(R(F, g))                           # §2.2(b)
    A = (rewards - mean) / (std + eps)                     # 组内相对优势
    loss = -mean( min(rho*A, clip(rho,1-eps,1+eps)*A) ) + beta*KL(pi_theta || pi_ref)
    backprop(loss)                                        # 只更新策略头（+ 可选 LoRA）
```

---

## 3. 为什么这个分解是"可行"的（论证）

1. **稠密输出不落在 VLM 上**：\(K\times H\times W\) 的生成由小解码器完成（5–20M 参数，256–518 分辨率单卡可训），绕开了"7B 做 dense 预测"的算力与训练稳定性问题。
2. **VLM 只做前向出低维调制**：冻结或 LoRA，不参与稠密反传，解码器训练 / RL 在 8GB 可跑；但 7B 本体前向需 4-bit(有风险)或放到大卡/离线缓存。
3. **RL 只在低维策略上**：奖励需要的渲染（解码器前向）与指标（numpy/torch）都很便宜；组相对优势（GRPO）+ 参考策略 KL 把方差压住，避免"在稠密像素上做 RL 方差爆炸"。
4. **冷启动降方差**：Stage 1 先把解码器训成能用的融合器，Stage 2 只做小幅策略精调，避免从零 RL。
5. **已有资源**：现成的 `calibration.py`（校准）、`evaluator.py`（oracle 上界/评测）、`annotate`（补部件/逻辑专家）、LLaVA-NeXT LoRA 训练栈、以及**已经 dump 好的逐专家 float32 map**（`_work/dumps/expert_maps/<cat>/*.npz`，正好可作解码器输入与 VLM 的 map token）。

---

## 4. 关键科学问题与消融（每条都要能证伪）

| # | 问题 | 实验 | 判据 |
|---|---|---|---|
| **SQ0 上界门** | 这对专家池到底有没有融合空间？ | 看 `B2b_regionOracle − best_single`（区域 oracle）在**结构族**上是否明显 >0 | ≈0 → 止损，改补专家；>0 → 继续 |
| **SQ1 解码器会不会融合** | Stage1 是否打败 best_single / 动作库 / mean·median | Stage1 vs best_single / AnomalyAgent式动作库 / mean·median / DGF 路由 | bestIoU、pixel AP 均须 ≥ best_single |
| **SQ2 VLM 调制是否必要** | 把 \(\gamma,\beta\) 归零 / 换随机 Z | FiLM 归零探针 | 归零后性能显著下降 → VLM 必要；否则 VLM 是摆设 |
| **SQ3 VLM 不可替代性** | VLM 条件 vs **同输入 CNN 无条件**；文本条件 on/off；跨类/弱样本 | 只有当 VLM 在"跨类/文本/弱样本"上赢，才能顶住"一个 CNN 也能做"的质疑 | in-distribution 打平没关系，关键看泛化增益 |
| **SQ4 RL 是否值** | Stage2 vs 纯 Stage1 | 在 image AUROC / AUPRO / best-IoU 上比较 | 有提升 → 路线一成立；无 → 只用监督 |
| **SQ5 保峰是否关键** | 软场 vs 硬路由(\(τ\to0\)) vs 全图平均 | 定位指标 | 期望：硬路由保峰、平均最差（对应 0.127→0.076 的事实） |

**防止"退化成昂贵 attention"的三道防线**（每条都写成消融）：
1. 输出是**VLM 调制下的解码器生成场**，不是外挂的加权平均；且"保峰复合 + SQ5"能证明增益来自**选择/覆盖**而非平滑；
2. **FiLM 归零探针（SQ2）**：证明最终结果**因果依赖** map token / 调制；
3. **语义消融（SQ3）**：证明语义条件（图像/文本）有**独立**于统计量的贡献。

---

## 5. 算力 / 数据预算

| 组件 | 参数量 | 训练阶段 | 单卡（RTX 3070 8GB） |
|---|---|---|---|
| VLM 主干（LLaVA-OneVision-7B / LLaVA-NeXT） | 冻结或 LoRA(~10M) | 前向仅用于离线缓存调制；LoRA 可选 | fp16 前向需 ~16GB+；8GB 仅 4-bit 推理(低分辨率单 tile，有风险)；LoRA 训练需 ≥24GB；建议大卡设备或离线缓存 |
| 融合解码器 \(\phi\) | 5–20M | **Stage 1 全训**，Stage 2 冻结 | 256–518 分辨率单卡 |
| map-token adapter（共享） | ~几M | 与解码器一起 | 单卡 |
| 调制头/策略头 \(\theta\) | 几千~几万 | Stage 2 训练（+ 可选 LoRA） | 几乎不占显存 |
| 专家图 | — | **已预 dump，离线复用** | 训练时不跑专家模型 |

**数据**：MVTec AD（15 类）+ VisA；像素级 GT 已有。推理时无标签（校准用无标签百分位；触发/弃权用置信）。

---

### 5.1 设备矩阵（关键：把 7B 前向与训练主体解耦）

| 阶段 / 组件 | RTX 3070 8GB（Windows） | 大显存卡（≥24GB，Linux） |
|---|---|---|
| VLM（LLaVA-OneVision-7B）fp16 前向 | ❌ 放不下（~16GB+） | ✅ |
| VLM 4-bit 前向（低分辨率单 tile，用于缓存） | ⚠️ 勉强/有风险（Windows 上 bitsandbytes 4-bit 不稳） | ✅ 推荐 |
| VLM LoRA 微调（SQ3 才需要） | ❌ | ✅ |
| 融合解码器 φ 训练（Stage 1，256–518） | ✅ | ✅ |
| GRPO 策略微调（Stage 2，**吃缓存特征**） | ✅（7B 不在训练循环里） | ✅ |
| 专家图 dump（MuSc / AnomalyCLIP） | ✅ 已跑过 | ✅ |

**落地做法——把代码拆成两个可分离的 job：**

1. `extract_vlm_modulation.py`：对全部训练图跑**一次** VLM 前向，把 \((h,Z)\)（乃至 pooled map tokens）**缓存成 npz**。这一步在"能装下 7B"的设备上做（4-bit 或大卡）。用 `llava-hf/llava-onevision-qwen2-7b-ov-hf`，注意它用 SigLIP + anyres 分块，**要限制分辨率/块数**（例如单块 384 → ~729 tokens）以控显存与 KV。
2. `train_decoder.py` / `grpo_rl.py`：只读缓存 + 已 dump 的专家图，**完全不需要 7B 在场**，8GB 这台即可跑 Stage 1 与 Stage 2。

这样"复制到其它设备跑"就很自然：**重活（7B 前向/缓存、或 LoRA）放大卡；8GB 这台跑解码器训练 + RL**。只有做 SQ3（微调 VLM 参数、证明不可替代）时才必须上大卡。

## 6. 与相关工作的区别（写论文用的站位）

- **vs AnomalyAgent（有限动作选择）**：离散算子选择 → **连续调制驱动解码器出逐像素权重场**；只推理 → **两阶段训练（监督+RL）**；不动定位塌陷 → **保峰复合 + oracle 蒸馏**。
- **vs 无条件稠密融合（mean/product/median/max）**：它是"到处融合"导致定位塌陷；本方案是**选择性、保峰、语义条件**，并把 `best_single` 作为可回退的特例（能学会"不该融合就退回单专家"）。
- **vs AnomalyLVM（路径二参考，动态伪标签）**：它用冻结 SAM2/DINO-X + 伪标签做单模型定位；本方案用**GT 软 oracle 场蒸馏**（更干净）+ **多检测器融合** + **VLM 语义调制**。
- **vs GRPO-Anomaly / HyCo-IAD（路线一参考）**：它们让 LVLM 直接出决策；本方案把 RL 用在**低维融合策略**上、奖励是**融合后的定位指标**，并配稠密监督冷启动。
- **vs 我们的 DGF（IAD_decision_agent 区域路由）**：那里是"选主专家 + 有界精修"（区域级）；本方案升级成"**VLM 调制 + 解码器生成逐像素权重场**"，做真正 dense 融合，并且可以用 `B2b` 上界直接衡量我们距离"区域/像素级天花板"还差多少。

---

## 7. 里程碑（映射到现有代码）

| 里程碑 | 内容 | 落到代码 | 通过条件 |
|---|---|---|---|
| **M0 上界门** | 三档 oracle（best_single / B2 / **B2b** / B3）+ 逐缺陷族 headroom | `_work/dumps/eval_expert_maps.py` | 结构族 `B2b−best_single>0` |
| **M1 Tier-B 地基（先做）** | **不接 VLM**：小解码器 + GT 蒸馏 + 保峰，输入=已 dump 的多专家图 | 新 `fusion_adapter`（复用 `calibration.py` 的校准、`evaluator.py` 的 oracle/指标） | bestIoU、pixel AP ≥ best_single，且明显优于 mean/动作库 |
| **M2 接入 VLM 调制** | map-token adapter + FiLM 调制（复用 `vlm_arbiter.py` 的 LLaVA 加载，改成输出低维调制） | 新增调制头 | **SQ2 归零探针**通过 |
| **M3 GRPO 策略微调** | Stage 2：奖励=不可微指标 | 新 GRPO trainer | **SQ4** 有增益 |
| **M4 泛化与补专家** | 文本/跨类条件；`annotate/models` 的 `detic/owl_vit/grounding_dino/SEEM` 补部件/逻辑专家 | 扩逻辑族，覆盖 `missing_*`/`cable_swap` | 逻辑族不再"两专家都≈0" |
| **M5 产出** | 同一张融合图既供**标注射出（IoU）**也供**决策（图像分数）** | 接回 labelingcopilot | 两个 KPI 都不降 |

---

## 8. 风险与止损

1. **B3 很乐观（GT 逐像素作弊），别当真实目标**：真实可拿增益以 **`B2b − best_single`** 为准；若 M0 显示结构族 `B2b` 也≈0，**立刻止损**，改"补互补专家"而非更好融合器。
2. **VLM 可能只是装饰**：靠 **SQ2 归零探针 + SQ3 跨类/文本消融**卡死；若归零探针显示无差异，则诚实降级为"统计条件场"（发得出去但叙事弱）。
3. **"一个 CNN 也能做"的质疑**：必须靠 **SQ3 的跨类/文本/弱样本增益**立住 VLM 的不可替代性，否则 VLM 是摆设。
4. **定位塌陷**：保峰项 \(\mathcal L_{\text{peak}}\) + 退火温度 \(τ\) + 连通域正则，防止退化成碎片化 argmax 或被平均稀释。
5. **逻辑缺陷无解**：`missing_*`/`cable_swap` 两专家 IoU≈0，融合变不出东西 → **M4 必须补部件/逻辑专家**，且结论上要明确"逻辑族靠专家覆盖，不是靠融合"。
6. **RL 方差/过拟合**：GRPO 组采样 + 参考策略 KL + 稠密冷启动；奖励在 train 上算、held-out 上验证，避免"过拟合 100 张异常图"。

---

## 9. 一句话结论

**把"融合"拆成"语义策略头 + 稠密渲染器"，用两阶段（可微蒸馏冷启动 → GRPO 优化不可微指标）训练，VLM 以连续的全局+区域调制真正参与逐像素融合，保峰复合保证定位不塌陷；用 `B2b` 上界当止损门、用归零探针与跨类/文本消融当"VLM 不可替代"的证据。** 这样既避开了"VLM 直接出稠密场"的算力/策略不可行，又避开了"VLM 只选离散动作"的表达力不足，并且每一步都有可证伪的关卡。

---

### 附：待办（与正在跑的评测衔接）
- [ ] 用 `_work/dumps/eval_expert_maps.py` 跑出 `B2b` 与 `B2`/`B3`，拿到结构族/逻辑族 headroom → 定 SQ0（Go/No-Go）。
- [ ] M1 不接 VLM 的"保峰解码器 + GT 蒸馏"基线，先证明能超过 best_single。
- [ ] 在 M1 通过后再接 VLM 调制（M2）与 GRPO（M3）。
