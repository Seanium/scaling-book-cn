---
title: "实战：在 TPU 上训练 LLaMA 3（Training LLaMA 3 on TPUs）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 拆解 config.json（70.4B）</div>
    <p>从 7 个超参数手算总参数量：SwiGLU MLP 独占 <strong>56.3B（80%）</strong>，GQA 注意力占 12B，词表占 2.1B。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② 算力账本（6.3 YFLOPs）</div>
    <p>15T tokens × 6P 需 6.3×10²⁴ FLOPs。单颗 TPU v5p 要跑 <strong>435 年</strong>，完整 Pod（8960 卡 @ 40% MFU）仅需 <strong>44 天</strong>。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ 显存真相（11.2 TB）</div>
    <p>用大集群是<strong>为了算力，不是为了显存</strong>：4M batch 下 117 颗芯片就能装下，但耗时近 10 年；8960 卡下每卡仅占 <strong>1.3 GB</strong>。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">④ 并行裁决（FSDP+SP+TP）</div>
    <p>单卡 468 tokens 低于纯 FSDP 下限（850），必卡 ICI 通信；必须组合 <strong>1024 DP × 2 SP × 4 TP</strong> 才能回到计算受限区。</p>
  </div>
</div>

前面五章我们建立了屋顶线模型、TPU 硬件指标、分片矩阵通信代价、Transformer 数学以及分布式训练并行框架。本章不引入任何新理论，而是**跟着系统工程师从头到尾算一遍真账**：把这些公式直接套到开源旗舰模型 **LLaMA 3-70B** 在 **TPU v5p 完整 Pod（8,960 颗芯片）** 上的大规模预训练任务中。

<div markdown=1 class="intuition-box">
<p class="box-label">实战练习方法</p>
本章保留了 8 道核心工程推导题，所有答案都默认折叠。强烈建议你在展开每一道解答之前，先用纸笔或心算完成数量级估算（back-of-the-envelope estimate）——能不查资料在 5 分钟内把一个 70B 模型的参数量、总 FLOPs、显存占用和最优并行度全部算准，才算真正掌握了大模型扩展系统。
</div>

---

## <span class="step-badge">01</span> 从 `config.json` 拆解 LLaMA 3-70B 架构与参数账本

LLaMA 3 家族<d-cite key="llama3"></d-cite>包含 **8B、70B 和 405B** 三个主力规格，均在约 **15T tokens** 的语料上完成预训练。本章主线聚焦 **LLaMA 3-70B**，并在文末练习题中延伸至 405B 规模。

直接打开 LLaMA 3-70B 在 HuggingFace 上的 [`config.json`](https://huggingface.co/NousResearch/Meta-Llama-3-70B/blob/main/config.json)，就能提取出决定模型全部计算与存储开销的 7 个核心超参数：

| **超参数（Hyperparam）** | **符号** | **LLaMA 3-70B 数值** | **架构工程含义** |
| :--- | :---: | :---: | :--- |
| $n_\text{layers}$ | $L$ | **80** | Transformer Decoder 堆叠层数 |
| $d_\text{model}$ | $D$ | **8,192** | 隐藏层维度（残差流宽度） |
| $d_\text{ff}$ | $F$ | **28,672** | SwiGLU MLP 中间维度，恰好为 $3.5 \times D$ |
| $n_\text{heads}$ | $N$ | **64** | Query 注意力头数（$N \times H = D$） |
| $n_\text{kv\_heads}$ | $K$ | **8** | Key/Value 头数，8:1 分组查询注意力（GQA） |
| $d_\text{qkv}$ | $H$ | **128** | 单个注意力头维度 |
| $n_\text{embeddings}$ | $V$ | **128,256** | 词表大小（LLaMA 3 相比 LLaMA 2 的 32K 扩大 4 倍） |

下面这张对照图展示了原始 `config.json` 字段与本书符号之间的一一映射关系：

{% include figure.liquid path="assets/img/llama-json.png" class="img-fluid" caption="LLaMA 3-70B 的 HuggingFace config.json 原文件与本书超参数符号的对应关系。拿到任意开源模型的 config.json，只需 30 秒就能提取出全套扩展分析所需的输入。" %}

*工程习惯建议：为业界主流开源模型（如 LLaMA 3 8B/70B/405B、DeepSeek、Qwen 等）维护一张超参数速查表，能让你一眼看出各家在 GQA 分组比、MLP 扩展倍率和词表大小上的取舍。*

### 手算 70B 参数量：到底哪一层吃掉了最多权重？

**问题：** 仅凭上面 7 个超参数，运用[第 4 部分](../transformers)的公式，我们能精确反推出 LLaMA 3-70B 的总参数量吗？

| **参数模块** | **计算公式** | **数值代入与结果** | **占比** |
| :--- | :--- | :--- | :---: |
| **FFW（前馈网络）** | $3 \cdot d_\text{model} \cdot d_\text{ff} \cdot n_\text{layers}$（SwiGLU 含 `gate`、`up`、`down` 三个矩阵） | $8,192 \times (8,192 \times 3.5) \times 3 \times 80 = \mathbf{56.3\text{B}}$ | **80.0%** |
| **Attention（注意力）** | $n_\text{layers} \cdot [2 \cdot d_\text{model} \cdot n_\text{heads} \cdot d_\text{qkv} + 2 \cdot d_\text{model} \cdot n_\text{kv\_heads} \cdot d_\text{qkv}]$（Q/O 投影 + GQA 的 K/V 投影） | $80 \times (2 \times 8,192 \times 64 \times 128 + 2 \times 8,192 \times 8 \times 128) = \mathbf{12.0\text{B}}$ | **17.0%** |
| **Vocab（词表嵌入）** | $2 \cdot n_\text{embeddings} \cdot d_\text{model}$（输入 Embedding 与输出 LM Head 不共享权重） | $2 \times 128,256 \times 8,192 = \mathbf{2.1\text{B}}$ | **3.0%** |
| **总计（Total）** | 忽略 RMSNorm 等 $O(L \cdot D)$ 一维缩放向量（仅约 $1.3\text{M}$） | $56.3\text{B} + 12.0\text{B} + 2.1\text{B} = \mathbf{70.4\text{B}}$ | **100%** |

计算结果与标称的 70B 完美吻合！顺便注意两个真实的工程细节：
- **GQA 的参数减负效应**：如果使用标准 MHA（$K=N=64$），注意力层参数会从 12B 暴涨到 21.5B；采用 8:1 GQA 后，每层 K/V 投影仅占注意力权重的 $1/9$，同时在推理阶段把 KV Cache 直接压缩了 8 倍（第 7、8 部分会反复用到）。
- **为什么估算时常“只看 MLP”**：SwiGLU 的 3 个大矩阵独占了 80% 的权重与矩阵乘算力，决定了绝大多数 Roofline 临界点。

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>MLP 模块中的 3 个大型权重矩阵比 Transformer 中所有其他张量都要庞大得多。在粗算模型显存或 FLOPs 时，几乎可以先盯着这 3 个矩阵看——以 LLaMA 3-70B 为例，它们就占了 70.4B 总参数量中的 <strong>56.3B</strong>。</p>

---

## <span class="step-badge">02</span> 算力账本：从单 Token 到 15T Tokens 的集群工期

接下来我们把参数量转化为**浮点运算量（FLOPs）**和**真实集群训练天数**。先把本节的硬件基线与核心公式钉在黑板上：

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · 训练算力与端到端工期</p>
设模型参数量为 $P$、训练总 token 数为 $D_\text{tokens}$、集群芯片数为 $N_\text{chips}$、单芯片 bfloat16 峰值算力为 $C_\text{chip}$、实际模型算力利用率为 $\text{MFU}$：

$$\text{FLOPs/token} \approx 6 P, \qquad C_\text{total} \approx 6 P D_\text{tokens}$$

$$T_\text{train} = \frac{6 P D_\text{tokens}}{N_\text{chips} \cdot C_\text{chip} \cdot \text{MFU}}$$

- **TPU v5p 单芯基准**：bf16 峰值算力 $C_\text{chip} = 4.59 \times 10^{14}\text{ FLOPs/s}$（459 TFLOPs/s），HBM 容量 $96\text{ GB}$。
- **完整 TPU v5p Pod 拓扑**：3D Torus $16 \times 20 \times 28 = \mathbf{8,960}$ 颗芯片，整 Pod 峰值算力约 $4.11\text{ EFLOPs/s}$。
</div>

现在轮到你亲自动手完成三步连续估算（[第 4 部分](../transformers)已推导过 $6P$ 的来源：前向 $2P$ + 反向求激活梯度 $2P$ + 反向求权重梯度 $2P$）：

**问题 1（单 Token 计算代价）：** LLaMA 3-70B 在每个训练步（training step）中，每处理一个 token 需要执行多少次 FLOPs？在单颗 TPU v5p 上理想耗时是多少？

{% details 想好之后，点击查看解答！ %}

**解答**：根据[第 4 部分](../transformers)的通用法则，每个 token 的训练计算量约为 $6 \cdot P$ FLOPs：

$$\text{FLOPs/token} \approx 6 \times 70 \times 10^9 = 4.2 \times 10^{11}\text{ FLOPs/token}$$

也就是每个训练步中，每处理 1 个 token 就要消耗接近**半个 TFLOP（0.42 TFLOPs）**。假设系统处于计算受限（compute-bound）状态且达到 100% 峰值算力利用率，在单颗 TPU v5p（$4.59 \times 10^{14}\text{ FLOPs/s}$）上的理论耗时约为：

$$t_\text{token} = \frac{4.2 \times 10^{11}}{4.59 \times 10^{14}} \approx 0.915\text{ ms} \approx \mathbf{1\text{ ms}}$$

{% enddetails %}

**问题 2（全量预训练总 FLOPs）：** LLaMA 3 总共训练了约 **15 万亿（15T）** 个 token。完整预训练的总计算量是多少 FLOPs？如果只用单颗 TPU v5p 跑，需要多少年？

{% details 想好之后，点击查看解答！ %}

**解答**：直接将单 token 计算量乘以总 token 数：

$$C_\text{total} = 4.2 \times 10^{11} \times 15 \times 10^{12} = \mathbf{6.3 \times 10^{24}\text{ FLOPs}} = \mathbf{6.3\text{ YFLOPs}}$$

6.3 yottaFLOPs（尧浮点运算）是一个真正的天文数字。如果仅在单颗 TPU v5p 上满载运行（即使按 100% 利用率算）：

$$T_\text{1 chip} = \frac{6.3 \times 10^{24}}{4.59 \times 10^{14}} \approx 1.37 \times 10^{10}\text{ s} \approx \mathbf{435\text{ 年}}$$

单卡训练不仅不切实际，而且跨越了数个世纪。

{% enddetails %}

**问题 3（完整 TPU v5p Pod 实际工期）：** 假设我们将训练部署在一个完整的 TPU v5p Pod（$16 \times 20 \times 28 = 8,960$ 颗芯片）上。在 bfloat16 精度、**40% MFU**（Model FLOPs Utilization）且处于计算受限的前提下，跑完 15T tokens 需要多久？

{% details 想好之后，点击查看解答！ %}

**解答**：单颗 TPU v5p 峰值算力为 $4.59 \times 10^{14}\text{ FLOPs/s}$，8,960 颗芯片在 40% MFU 下的有效集群算力为 $8960 \times 4.59 \times 10^{14} \times 0.4 \approx 1.645 \times 10^{18}\text{ FLOPs/s}$（1.65 EFLOPs/s）。总训练时间为：

$$T = \frac{6.3 \times 10^{24}}{8960 \times 4.59 \times 10^{14} \times 0.4} \approx 3.83 \times 10^6\text{ s} \approx \mathbf{44\text{ 天}}$$

**换算下来大约是 44 天！** 对于一个 70B 级别的旗舰预训练任务而言，在一个半月内完成迭代是完全可控且符合工业界预期的工程周期。

{% enddetails %}

<div markdown=1 class="intuition-box">
<p class="box-label">工程基准校验 · 为什么是 40% MFU？</p>
在真实的万卡级同步训练中，38%–45% MFU 是极具代表性的生产级水平（Meta 公开报告中 LLaMA 3-405B 在 16,384 张 H100 上的实测 MFU 也落在 **38%–43%** 区间）。其余约 60% 的理论算力差额主要消耗在：激活重计算（使实际执行 FLOPs 偏向 $8P$ 而非计入 MFU 的有效 $6P$）、未能完全重叠的跨节点集体通信、张量维度的硬件对齐损耗（padding）以及周期性 Checkpoint 写入。
</div>

### 交互实验：规划 LLaMA 3 全家族（8B / 70B / 405B）的算力与工期

你可以亲自切换 **LLaMA 3 8B / 70B / 405B** 三个真实规模，对比 **TPU v5p、NVIDIA H100 与 TPU v5e** 集群，拖动芯片总数 $N$ 与 MFU，直观验证算力需求、单步时间（4M token batch）和训练天数如何随规模剧烈变化：

<div class="interactive-widget" data-widget="llama3-train-planner"></div>

---

## <span class="step-badge">03</span> 显存账本：为什么用大集群？为了算力，不是为了显存！

一个在初学者中极其普遍的误解是：“动用几千张卡训练 70B 模型，是因为单机显存装不下”。下面两道题会用精确的 HBM 账本彻底打破这一直觉。

**问题 4（最小集群下限）：** LLaMA 3-70B 预训练时使用的全局批次大小（batch size）约为 **4M tokens**。要以这一批次大小完成训练，我们**最少**需要多少颗 TPU v5p？*假设参数为 bfloat16、优化器状态（optimizer state）为 float32，并采用极保守的激活检查点策略——每层仅保存 2 次激活值检查点（activation checkpoints，分别位于每层开头和注意力模块之后）。*

{% details 想好之后，点击查看解答！ %}

**解答**：这道题本质上是在算 **HBM 显存下界**，因为显存容量是决定最小可用芯片数的唯一硬性约束。训练期间 HBM 主要由三大块构成：模型参数、优化器状态与激活值检查点：

| **显存占用项** | **计算公式** | **总显存占用** | **占比** |
| :--- | :--- | :---: | :---: |
| **参数（Params, bf16）** | $2\text{ B} \times 70 \times 10^9$ | **~140 GB** | 1.3% |
| **优化器状态（Adam fp32）** | $8\text{ B} \times 70 \times 10^9$（一阶矩 $m$ + 二阶矩 $v$ 各 4B） | **~560 GB** | 5.0% |
| **激活值检查点（bf16）** | $2\text{ B} \times d_\text{model}(8192) \times B(4\times 10^6) \times 2\text{ ckpts/layer} \times L(80)$ | **~10.5 TB** | **93.7%** |
| **总计（Total）** | 三项求和 | **~11.2 TB** | 100% |

注意到一个极其反直觉的事实：**即便采用了每层只存 2 个点的极保守检查点策略，在 4M token 大批次下，激活值（10.5 TB）仍然比参数与优化器之和（700 GB）大 15 倍！**（技术上还可以进一步压到每层 1 个检查点或引入微批次梯度累积 microbatching 来缩减激活显存，但上述估算已足以看清量级。）

单颗 TPU v5p 拥有 96 GB HBM，因此满足显存容量的**最小芯片数**仅为：

$$N_\text{min} = \left\lceil \frac{11.2 \times 10^{12}}{96 \times 10^9} \right\rceil = \mathbf{117\text{ 颗芯片}}$$

仅仅 117 颗芯片就能装下整个 70B 训练任务——实际并不算多！

*那为什么工程上绝不会只用 117 颗芯片来训？* 直接按算力反推工期：

$$T_\text{117 chips} = 44\text{ 天} \times \frac{8960}{117} \approx \mathbf{3,369\text{ 天}} \approx \mathbf{9.2\text{ 年}}$$

将近十年才训完一版模型显然完全不可接受。此外，为了塞进 117 颗芯片，我们被迫采用极稀疏的激活检查点策略，导致反向传播期间必须频繁重计算前向激活，使实际执行的浮点运算量从 $6 P D$ 膨胀到接近 **$8 P D$**，进一步拖慢有效吞吐。

{% enddetails %}

**问题 5（万卡规模下的单卡显存）：** 沿用上一题的假设，当我们使用完整的 **8,960 颗 TPU v5p** 芯片时，平均每颗芯片实际占用多少 HBM 显存？

{% details 想好之后，点击查看解答！ %}

**解答**：全局总显存需求依然是约 11.2 TB，完全切分摊到 8,960 颗芯片上后：

$$\text{HBM/chip} = \frac{11.2 \times 10^{12}}{8960} \approx \mathbf{1.3\text{ GB}}$$

每颗拥有 96 GB HBM 的芯片居然只用了 **1.3 GB**（不到容量的 1.4%）！

这带来了一个巨大的附带工程红利：我们可以彻底放弃“每层只存 2 个检查点”的抠门做法，改为**激进缓存策略**（例如每层保存 12 个检查点甚至几乎不做重计算）——即便如此，单卡显存也仅占约 **8 GB**，远远触碰不到 96 GB 的显存上限，同时把原本浪费在重计算上的 ~25%–33% FLOPs 完整省了回来！

{% enddetails %}

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 显存下限集群：117 颗 TPU v5p
- **单卡 HBM 占用**：~96 GB（100% 紧绷）
- **检查点策略**：极度保守（2 个/层），反向重计算严重，实际算力逼近 **$8 P D$**
- **15T Tokens 耗时**：**3,369 天（约 9.2 年）**
- **核心矛盾**：装得下，但算不完
</div>
<div markdown=1 class="compare-card">
#### 算力导向集群：8,960 颗 TPU v5p（1 Pod）
- **单卡 HBM 占用**：仅 **1.3 GB**（1.4%）；放开到 12 个检查点/层也仅 **~8 GB**
- **检查点策略**：极其宽裕，可大幅减少重计算，有效算力贴近 **$6 P D$**
- **15T Tokens 耗时**：**44 天（@ 40% MFU）**
- **核心矛盾**：显存极度富余，真正的敌人变成了**跨芯片通信开销**
</div>
</div>

*注：如果按包含 fp32 主权重副本（4 B/param）与梯度缓冲（2 B/param）的完整混合精度口径（$16\text{ B/param}$）统计静态状态，70B 模型静态显存为 $1.12\text{ TB}$（后文交互器采用该完整口径），摊到 8,960 卡上依然只有 $0.125\text{ GB/卡}$，丝毫不影响上述核心结论。*

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>在超大规模集群上训练大模型，首要驱动力永远是<strong>压缩训练工期所需的总 FLOPs</strong>，而非显存容量。只要掌握 $6 P D$ 总计算量、合理的 MFU 假设以及集群芯片拓扑，就能在几秒内锁定工程工期；而随芯片数增加，显存约束会迅速消失，取而代之的是下一节要解决的<strong>通信屋顶线约束</strong>。</p>

---

## <span class="step-badge">04</span> 并行策略裁决：在 8,960 颗芯片上避开通信悬崖

明确了“我们要用 8,960 颗 TPU v5p 在 44 天内跑完 70B”之后，真正的系统架构难题浮出水面：**如何把矩阵切分到这 8,960 颗芯片上，确保硬件始终停留在计算受限区（compute-bound），而不是把时间白白烧在 ICI 芯片间互连通信上？**

先锁定具体训练设定与[第 5 部分](../training)推导出的 TPU v5p 通信屋顶线准则：
- **硬件拓扑**：单个完整 TPU v5p Pod，$N = 8,960$ 颗芯片，3D Torus（可用 ICI 互连轴数 $M_X = 3$）。
- **批次配置**：全局 $B = 4\text{M tokens} = 4 \times 1024 \times 1024 = 4,194,304\text{ tokens}$，预训练初期序列长度 $S = 4,096$，对应 **1,024 条序列**。

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · TPU v5p 并行通信屋顶线（回溯第 5 部分）</p>
设每颗芯片分摊到的局部 token 数为 $B_\text{chip} = B / N$，MLP 中间维度为 $F = d_\text{ff}$：

1. **纯 FSDP 不陷入 ICI 通信受限的下界**（跨 $M_X$ 条 Torus 轴）：

$$B_\text{chip} \ge \frac{2550}{M_X}$$

2. **FSDP + TP 混合方案的理论通信极限下界**（超过此线则无论怎么切都必然通信受限）：

$$B_\text{chip} \ge \frac{2550^2}{2 F}$$

3. **计算与通信最均衡的最优 FSDP 路数闭式解**（对应张量并行路数 $Y_\text{opt} = N / X_\text{opt}$）：

$$X_\text{opt} = \sqrt{\frac{2 B N}{F}}$$
</div>

下面我们像系统评审会一样，逐一否决行不通的简单方案，最终推导出唯一合理的 3D 并行组合。

### 候选方案 A：纯 FSDP（不切序列）能行吗？

**问题 6：** 在 8,960 颗芯片、4M token batch（1024 条 × 4096 序列）的设定下，我们能**仅靠纯 FSDP**（不做任何序列并行 / 上下文并行）来训练吗？*这理应是第一个评估的基线方案，因为结构最简单且激活值无需跨卡同步。*

{% details 想好之后，点击查看解答！ %}

**解答**：答案看似有点“抠字眼”，但却是硬性的维度约束。LLaMA 3-70B 初始预训练的序列长度为 $4\text{K}$（4,096），因此 4M tokens 对应的**序列级批次大小（sequence batch size）**仅为：

$$B_\text{seq} = \frac{4 \times 1024 \times 1024}{4096} = \mathbf{1,024\text{ 条序列}}$$

如果不切分序列维度，纯数据并行 / FSDP 最多只能沿 batch 维度切分到 **1,024 路**（每颗芯片至少要分到 1 条完整序列），根本喂不满 8,960 颗芯片！因此，在不切分序列的前提下，**纯 FSDP 不可行**。

{% enddetails %}

### 候选方案 B：放开序列并行（FSDP 沿 Batch + Sequence 切满 8,960 路）能行吗？

**问题 7：** 现在放宽限制，允许同时在批次（batch）和序列（sequence）两个维度上做 FSDP（即 DP + SP/CP）。这样就能切满 8,960 颗芯片了——但系统会保持在计算受限区吗？

{% details 想好之后，点击查看解答！ %}

**解答**：切满 8,960 路后，先算单颗芯片分摊到的局部 token 数（per-device batch size）：

$$B_\text{chip} = \frac{4 \times 1024 \times 1024}{8960} \approx \mathbf{468\text{ tokens/chip}}$$

接下来核对[第 5 部分](../training)的 FSDP 通信下界：在完整的 3D Torus Pod 上，我们可以同时动用全部 3 条 ICI 互连轴（$M_X = 3$），因此 FSDP 保持计算受限的最低单卡 batch 门槛为：

$$B_\text{min, FSDP} = \frac{2550}{M_X} = \frac{2550}{3} = \mathbf{850\text{ tokens/chip}}$$

对比两者：$468 < 850$，几乎只有门槛的一半！这意味着每层前向 AllGather 权重和反向 ReduceScatter 梯度的时间，都会远远超过 MXU 做矩阵乘的时间。**答案依然是否定的——即使动用全部 3 条 ICI 轴，纯 FSDP+SP 也会彻底陷入通信受限（communication-bound）！**

{% enddetails %}

### 候选方案 C：混合 FSDP + 张量并行（TP）能否力挽狂澜？

**问题 8：** 现在引入**张量并行（Tensor Parallelism, TP）**与 FSDP 组合。是否存在一种切分比例能让我们重回计算受限区？如果存在，FSDP 和 TP 各自应该切分多少路？

{% details 想好之后，点击查看解答！ %}

**解答**：分两步走——先验可行性下界，再算最优切分比。

**第一步：检查理论通信极限。** 对于 LLaMA 3-70B（$F = d_\text{ff} = 28,672$），FSDP + TP 混合方案可维持计算受限的单芯片最低 batch 下界为：

$$B_\text{min, hybrid} = \frac{2550^2}{2 F} = \frac{6,502,500}{57,344} \approx \mathbf{113\text{ tokens/chip}}$$

我们的单卡 batch 为 **468 tokens/chip**，稳稳高出 113 四倍以上，说明通过合理混搭 FSDP 和 TP，**绝对可以回到计算受限区**！

**第二步：套用最优 FSDP 路数闭式公式。** 将 $B = 4.19 \times 10^6$、$N = 8,960$、$F = 28,672$ 代入：

$$X_\text{opt} = \sqrt{\frac{2 B N}{F}} = \sqrt{\frac{2 \cdot 4.19 \times 10^6 \cdot 8960}{28672}} \approx \mathbf{1,618}$$

将其取整为最接近且便于硬件映射的 2 的幂次，即 **2,048 路 FSDP** 搭配 **4 路张量并行（TP）**！再把 2,048 路 FSDP 拆回 batch 与 sequence 两个物理维度：
- **1,024 路数据并行（DP）**：每条序列占 1 路
- **2 路序列/上下文并行（SP/CP）**：每条 4096 长度序列切成 2 段（每段 2048 tokens）
- **4 路张量并行（TP）**：沿隐藏维度 / FFW 维度切分权重，与 2048 路 FSDP 共同把每份 FSDP 副本的局部 batch 放大 4 倍（达到 $4 \times 468 \approx 1,872\text{ tokens}$，轻松越过 FSDP 通信门槛），同时 4 路 TP 在高速 ICI 上通信量极小，整套配置完全处于计算受限的高效区间！

{% enddetails %}

<div markdown=1 class="intuition-box">
<p class="box-label">系统级直觉 · 为什么加 4 路 TP 反而减少了通信瓶颈，以及流水线并行（PP）何时登场？</p>
- **FSDP 与 TP 的互补本质**：FSDP 沿“芯片数 $X$”缩放时，每卡通信的是**权重**（通信时间随 $X$ 增大而难被缩小的局部 batch 掩盖）；引入 $Y=4$ 路 TP 后，每个 FSDP 副本分到的局部 token 数瞬间放大 $Y$ 倍，同时总权重沿 $Y$ 切薄了 $Y$ 倍，FSDP 通信压力骤降；而 4 路 TP 在高带宽 ICI 内只需极小代价即可被矩阵乘隐藏。
- **那为什么单 Pod 内不用流水线并行（Pipeline Parallelism, PP）？** 在单个 TPU v5p Pod 内部，全芯片处于高速 3D Torus ICI 域内，FSDP+SP+TP 已经零气泡（zero bubble）跑满计算受限区，无需承担 PP 的流水线气泡和显存不均衡开销。**但一旦扩展到多个 Pod（跨较慢的 DCN 数据中心网络，见下文练习 1 与练习 2）**，跨 Pod 无法直接走高带宽 TP，此时就需要在 Pod 之间引入跨 Pod 数据并行或流水线并行（PP 仅在边界传递 $B \cdot D$ 规模的激活张量，对 DCN 带宽极其友好）。
</div>

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>在完整 TPU v5p Pod 上以 4M token batch 训练 LLaMA 3-70B，最优落地方案是 <strong>1024 路 DP × 2 路 SP × 4 路 TP</strong>。纯 FSDP 受限于序列数跑不满集群，FSDP+SP 会因单卡 468 &lt; 850 tokens 跌入通信受限区——第 5 部分的解析屋顶线公式在这里精准给出了避坑导航。</p>

### 交互实验：亲手调节并行切分，观察显存与局部 Batch 的实时权衡

使用下面的并行策略探索器，针对 **70B 模型 + TPU v5p（95 GB 可用 HBM/卡）** 自由拖动总芯片数 $N$、TP 切分度 $Y$ 与全局 Token Batch $B$，直观对比纯 DP（直接 OOM）、纯 TP 与混合 FSDP($X$)×TP($Y$) 下的单卡静态显存及每副本局部 Batch 是否足以掩盖通信：

<div class="interactive-widget" data-widget="training-parallelism"></div>

---

## <span class="step-badge">05</span> 进阶演练：多 Pod 扩展与 LLaMA 3-405B

前面我们完成了单 Pod（8,960 芯片）训练 LLaMA 3-70B 的完整核算。现实中的前沿模型训练往往跨越**多个 Pod（DCN 互连）**以及更大的 **405B** 规模。以下两道开放式工程演练将检验你综合运用 DCN 屋顶线、流水线并行与多维切分的能力：

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### 练习 1：将 LLaMA 3-70B 扩展到 4 个 Pod
假设我们保持相同的 **4M token** 全局批次大小不变，但把集群扩容到 **4 个 TPU v5p Pod**（$4 \times 8,960 = 35,840$ 颗芯片）来进一步压缩工期：
1. 此时应当采用怎样的并行方案？（提示：思考 Pod 内 ICI 与 Pod 间 DCN 带宽差异，以及是否需要引入跨 Pod DP 或 PP。）
2. 系统会处于**计算受限**还是**通信受限**？*请务必套用正确的屋顶线（roofline）界限，别忘了检查单卡 batch 是否跌破理论极限！*
3. 整个 15T tokens 训练大约需要多长时间？
</div>
<div markdown=1 class="compare-card">
#### 练习 2：端到端核算 LLaMA 3-405B
1. **(a) 架构与总算力**：查阅 LLaMA 3-405B 的[配置文件](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-405B/blob/main/config.json)（受限访问模型，可能需要先登录申请权限），仿照第 01 节列出完整超参数表。计算该模型的总参数量、单步每 token FLOPs，以及训练 **15T tokens** 的总 FLOPs。
2. **(b) 8 Pod 集群部署**：假设我们计划在 **8 个 TPU v5p Pod**（71,680 颗芯片）上进行预训练。应当选择怎样的混合并行策略（FSDP / TP / PP / 多 Pod DP）？训练大约耗时多久？此时系统是计算受限还是通信受限？
</div>
</div>

<h3 class="next-section">第 6 部分到此结束！我们刚刚算清了 70B 模型的“训练账本”；下一章将切换赛道，深入剖析大语言模型在生产环境中完全不同的 Roofline 世界——请<a href="../inference">继续学习第 7 部分：Transformer 推理</a>。</h3>
