---
title: "实战：在 TPU 上部署 LLaMA 3-70B（Serving LLaMA 3-70B on TPUs）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 硬件选型与 KV 容量红线</div>
    <p>推理优先选 <strong>FLOPs / $</strong> 最高的芯片（TPU v5e）。但单卡仅 16GB HBM，而 LLaMA 3-70B 单 token int8 KV Cache 达 160 KB——长上下文下 KV 体积会迅速淹没模型权重。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② 量化精度与扩容反直觉</div>
    <p><strong>W8A16</strong> 可将临界批大小从 240 砍半至 120；int4/int8 同步压缩权重与 KV，但当系统受限于 KV 容量时，<strong>装得下的最小切片往往不是吞吐最优切片</strong>。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ 通信墙与分离式配比</div>
    <p>2D 轴纯模型并行上限约 $Y \le 26$（实际止步 <code>4x4</code>）。分离式部署（Disaggregated Serving）下，长提示词会使 Prefill 节点需求反超 Decode 节点（约 $3:1$）。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">④ 帕累托前沿与带宽主导</div>
    <p>延迟翻倍即可换取 ~100× 成本骤降；在 $S > 2048$ 的长上下文场景下，<strong>KV Cache 的 HBM 读取耗时全面压过 FLOPs 计算耗时</strong>。</p>
  </div>
</div>

本章将[第 7 部分](../inference/)建立的推理屋顶线（Roofline）与分片理论直接落地到 **LLaMA 3-70B on TPU v5e** 的生产级估算中。建议每遇到折叠推导卡片，先用纸笔独立算一遍，再展开核对量级与边界条件。

## <span class="step-badge">01</span> 架构规格与推理硬件选型

首先锚定 LLaMA 3-70B 的核心架构超参数（完整推导见[第 6 部分：实战训练 LLaMA 3](../applied-training/)）：

| **超参数（hyperparam）** | **数值（value）** | **工程含义** |
| :--- | :---: | :--- |
| $n_\text{layers}$ ($L$) | 80 | Transformer 层数 |
| $d_\text{model}$ ($D$) | 8,192 | 隐藏层维度 |
| $d_{ff}$ ($F$) | 28,672 | FFN 中间层维度（决定张量并行通信上限） |
| $n_\text{heads}$ ($N$) | 64 | Query 注意力头数 |
| $n_\text{kv heads}$ ($K$) | 8 | GQA KV 头数（8:1 压缩 KV Cache） |
| $d_\text{qkv}$ ($H$) | 128 | 单头维度 |
| $n_\text{embeddings}$ ($V$) | 128,256 | 词表规模 |

硬件选型的第一性原理极其直接：**谁的单位美元算力（FLOPs / $）最高，就选谁。**<d-footnote>这并不总是绝对成立——有时更大的 HBM 容量或更高的 ICI 带宽比纯算力更关键，但总体而言这是一个非常好的经验法则。</d-footnote> 按 2025 年 2 月 [Google Cloud 定价页面](https://cloud.google.com/tpu/pricing)核算，**TPU v5e** 是专攻推理部署的性价比之选：

| **芯片型号（TPU type）** | **bfloat16 FLOPs/s** | **Google Cloud 美元 / 小时** | **FLOPs / $** |
| :--- | :---: | :---: | :---: |
| H100 | `9.9e14` | `$10.8` | `3.3e17` |
| v5p | `4.59e14` | `$4.2` | `3.9e17` |
| **v5e** | **`1.97e14`** | **`$1.2`** | **`5.8e17`** |

<div markdown=1 class="intuition-box">
<p class="box-label">核心直觉</p>

TPU v5e 拥有最高的单位美元算力，但单芯片 HBM 容量仅有 **16 GB**（带宽 **820 GB/s**，bf16 算力 **197 TFLOPs/s**，int8 算力 **394 TOPs/s**）。极小的单卡显存迫使我们必须对 70B 模型做激进分片（Sharding），并把每一字节的权重与 KV Cache 都算清楚。

</div>

## <span class="step-badge">02</span> KV Cache 容量、最小切片与单步延迟基线

进入具体核算前，先锁定贯穿全章的**单步解码（Decode Step）理论耗时屋顶线公式**：

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · Decode 单步理论耗时</p>

$$\text{Theoretical Step Time (General)} = \underbrace{\frac{\text{Batch Size} \times \text{KV Cache Size}}{\text{Total Memory Bandwidth}}}_{\text{Attention (always bandwidth-bound)}} + \underbrace{\max\left(\frac{2 \times \text{Batch Size} \times \text{Parameter Count}}{\text{Total FLOPs/s}}, \frac{\text{Parameter Size}}{\text{Total Memory Bandwidth}}\right)}_{\text{MLP (can be compute-bound)}}$$

其中单 token 的 KV Cache 字节数由层数 $L$、KV 头数 $K$、头维度 $H$ 以及数据类型字节数决定：$\text{KV}_{\text{per-token}} = 2 \cdot K \cdot H \cdot L \cdot \text{sizeof(dtype)}$。

</div>

下面通过三道递进计算，建立 LLaMA 3-70B 在 TPU v5e 上的显存、拓扑与延迟基线：

**推算 1（单 token KV 体积与长上下文灾难）：** LLaMA 3-70B 平均每个 token 的 KV Cache 有多大？（假设 KV Cache 采用 **int8** 精度存储，它直接决定了给定拓扑下能塞进的最大批大小 $B$。）

{% details 想清楚后点击这里查看解答！ %}

LLaMA 3-70B 共有 $K = 8$ 个 KV 头，因此在 int8（1 字节）精度下，每个 token 的 KV Cache 大小为：

$$2 \cdot K \cdot H \cdot L = 2 \times 8 \times 128 \times 80 = 163{,}840\text{ B} \approx 160\text{ kB}$$

**注意这个量级在长上下文下的爆炸效应：**

- 当上下文长度为 32k token 时，单条序列就需要占用 `160e3 * 32,768 = 5.3 GB / sequence`。
- 当批大小 `BS = 240` 时，KV Cache 总量高达 **1.3 TB**！
- 单颗 TPU v5e 只有 16 GB 显存，光是装下参数与 KV 就需要 `(70e9 + 1.3e12) / 16e9 = 86` 颗 TPU v5e 芯片。
- 对比之下，int8 模型参数本身仅占 70 GB——长上下文下，KV Cache 远超权重体积。

{% enddetails %}

**推算 2（最小拓扑估算）：** 假设在批大小 $B = 32$、序列长度 $S = 8192$ 条件下部署 LLaMA 3-70B，且参数与 KV Cache 均采用 **int8**。总共占用多少显存？能承载这一配置的最小 TPU v5e 切片是什么？

{% details 点击查看解答 %}

1. **KV Cache 显存**：`160e3 * 8192 * 32 = 41.9e9` 字节（约 **41.9 GB**）。
2. **模型参数显存**：int8 下每参数 1 字节，共 `70e9` 字节（**70 GB**）。
3. **静态显存合计**：`41.9 + 70 = 112 GB`。

所需最少芯片数为 `112e9 / 16e9 = 7` 颗 TPU，向上取整到合法的偶数拓扑规模即 **TPU v5e `4x2`（8 颗芯片，128 GB 总 HBM）**。不过这组余量极为紧绷，一旦计入激活值与运行时开销可能 OOM，因此生产环境中至少需要 **`4x4`（16 颗芯片）** 或适当调小批大小。

{% enddetails %}

**推算 3（单步延迟、系统吞吐与 ICI 核验）：** 沿用上述配置（$B=32, S=8192$，权重与 KV 均为 int8，**浮点计算使用 bfloat16**，张量充分分片），部署在 TPU v5e `4x2` 上时，单步解码延迟与单芯片吞吐（tokens / sec / chip）各是多少？换成 `4x4` 呢？

{% details 点击查看解答 %}

1. **判定 Roofline 区间**：W8A16（int8 权重 + bf16 算力）在 TPU v5e 上的临界批大小约 $B_{\text{crit}} \approx 120$。当前 $B = 32 \ll 120$，因此无论是 MLP 矩阵乘法还是 Attention，系统都深处于**显存带宽受限区（Memory-bound）**。
2. **`4x2`（8 芯片）延迟与吞吐**：
   - 理论单步延迟 $\approx (\text{KV size} + \text{param size}) / (8 \times W_{\text{HBM}}) = 112\text{e}9 / (8 \times 8.2\text{e}11) \approx \mathbf{17\text{ ms}}$。
   - 系统总吞吐：`32 / 0.017 = 1882 tokens / sec`。
   - 单芯片吞吐：`1882 / 8 = 235 tokens / sec / chip`。
3. **ICI 通信上限核验**：沿 2 个拓扑轴做模型并行时，理论 ICI 通信瓶颈阈值为：

   $$Y > \frac{2 \cdot F}{2200} = \frac{2 \times 28{,}672}{2200} \approx 26$$

   当前仅 8 颗芯片，完全不会受限于 ICI 通信。
4. **扩容至 `4x4`（16 芯片）**：依然远低于 ICI 通信上限，总 HBM 带宽翻倍，因此单步延迟减半至 **`17 / 2 = 8.5 ms`**，单芯片吞吐保持不变（235 tokens / sec / chip）。

{% enddetails %}

## <span class="step-badge">03</span> 吞吐优化：量化精度、临界批大小与扩容反直觉

当优化目标从“低延迟”转向“高吞吐 / 低单 token 成本”时，核心任务变为把 MLP 矩阵乘法推入**计算受限区（Compute-bound）**，尽可能吃满 TPU 矩阵乘法单元（MXU）的算力。

**推算 4（不同量化方案下的临界批大小 $B_{\text{crit}}$）：** 在 TPU v5e 上，以下三种组合各自需要多大的批大小才能让矩阵乘法进入计算受限区？（a）bf16 权重 + bf16 算力；（b）int8 权重 + bf16 算力；（c）int8 权重 + int8 算力。

{% details 点击查看解答 %}

由[第 7 部分](../inference/)结论，对于任意满足 $B \ll D, F$ 的 bfloat16 矩阵乘法，进入计算受限区的条件为：

$$T_\text{math} > T_\text{comms} \iff \frac{2BDF}{2DF} \ge \frac{\text{TPU bfloat16 FLOPs/s}}{\text{HBM bandwidth}} = \frac{1.97\text{e}14}{8.2\text{e}11} \approx 240$$

- **bf16 权重 + bf16 算力（W16A16）**：$B > 240$。
- **int8 权重 + bf16 算力（W8A16）**：权重字节数减半，算术强度翻倍为 $2BDF / DF = 2B$，不等式变为 $2B > 240 \implies \mathbf{B > 120}$。临界批大小直接砍半！
- **int8 权重 + int8 算力（W8A8）**：权重字节数减半的同时，TPU v5e 峰值算力也从 `1.97e14` 翻倍至 `3.94e14`，算力/带宽比翻倍为 480，因此 $2B > 480 \implies \mathbf{B > 240}$，临界批大小回到起点。

工程实践中 **W8A16（int8 权重 + bfloat16 算力）** 极其流行：对权重做近无损量化远比低精度激活算术容易，同时还能把吃满算力所需的临界批大小直接减半。

{% enddetails %}

<div class="compare-grid">
<div markdown=1 class="compare-card">
#### W16A16（全 bfloat16）
- **临界批大小**：$B_{\text{crit}} \approx 240$
- **70B 参数体积**：140 GB（至少 16 卡 v5e）
- **定位**：精度无损基准线，但显存占用大、极难推高并发 Batch。
</div>
<div markdown=1 class="compare-card">
#### W8A16（工程黄金甜点）
- **临界批大小**：$B_{\text{crit}} \approx \mathbf{120}$（直接砍半）
- **70B 参数体积**：70 GB（最低 8 卡 v5e）
- **定位**：低并发即可打满 MXU，量化精度损失极小，生产部署最常用。
</div>
<div markdown=1 class="compare-card">
#### W8A8 / int4（极致压缩）
- **临界批大小**：W8A8 回升至 $240$；W4A16 可进一步降至 $60$
- **70B 参数体积**：int4 仅 35 GB（最低 4 卡 v5e）
- **定位**：大幅释放 HBM 给 KV Cache，同步解锁更低延迟与更高单卡 QPS。
</div>
</div>

接下来看 **bf16 / int8 / int4** 在 8k 上下文下的最小切片、单步延迟与 QPS/chip 变化：

**推算 5（各精度最小拓扑与 KV 序列容量）：** 在 8k 上下文长度下，分别用 bfloat16、int8、int4（同时应用于参数与 KV Cache）部署 LLaMA 3-70B，所需的最小 TPU v5e 拓扑是什么？剩余 HBM 能容纳多少条 8k 序列？（先按仅装得下模型参数估算最小切片。）

{% details 点击查看解答 %}

最小切片由 `ceil(num_params * sizeof(dtype) / 16GB)` 决定，再向上取整到合法的 2 的幂次拓扑：

| 精度（dtype） | 参数体积 | 单 token KV Cache 大小 | 理论最少 TPU v5e 数 | 实际最小切片 | 剩余 HBM（用于 KV Cache，GB） | 8k 上下文下可容纳的 KV 序列数 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| bf16 | 140 GB | 324 kB | 8.75 | `4x4` = 16 芯片 | 116 | **43** |
| int8 | 70 GB | 162 kB | 4.38 | `4x2` = 8 芯片 | 58 | **43** |
| int4 | 35 GB | 81 kB | 2.81 | `2x2` = 4 芯片 | 29 | **43** |

我们甚至能把 LLaMA 3-70B 塞进一张仅 4 颗芯片的 TPU v5e `2x2`！但请注意最后一列：三种精度在各自最小拓扑上都只能容纳 **43 条序列**——这正是最大批大小，远低于 120/240 的临界批大小，意味着此时算力利用率（MFU）极低。

{% enddetails %}

**推算 6（塞满 HBM 时的单步延迟）：** 若在上述各个最小拓扑上把 HBM 全部塞满（即运行最大批大小 $B = 43$），每步解码的预期延迟是多少？

{% details 点击查看解答 %}

当批大小恰好填满整卡 HBM 时，每步解码本质上就是在扫描整颗芯片的 16 GB HBM：

$$T_{\text{step}} = \frac{\text{v5e HBM 容量}}{\text{v5e HBM 带宽}} = \frac{16\text{ GB}}{8.2\text{e}11\text{ B/s}} \approx \mathbf{19\text{ ms / step}}$$

按中位生成长度 512 token 计算，完整解码一条请求约需 `0.019 * 512 ≈ 9.7` 秒（约 9 秒）。若调小批大小使 HBM 不再塞满，延迟会进一步下降——例如 int4 下若只计模型参数加载，最低延迟可降至约 **10 ms / step**。

{% enddetails %}

<p markdown=1 class="takeaway"><strong>黄金法则（延迟下界估算）：</strong>我们始终可以用“将全部模型参数从 HBM 搬入 MXU 的耗时”作为解码延迟的硬下界。当 KV Cache 较小时，每一层近似为流式读取权重、算完即丢，该下界在无重度通信瓶颈时误差通常在 1.5 倍以内；而一旦批大小和上下文增大，KV Cache 读取耗时便会盖过权重读取。相应地，在算力受限区（训练或大批量推理），忽略通信开销的耗时下界为 $\text{Total FLOPs} / (N \cdot C) = 2 \cdot \text{param count} \cdot B / (N \cdot C)$。</p>

**推算 7（最小拓扑的单芯片 QPS）：** 在上述三种精度与最小拓扑下（中位生成长度 512 token），单芯片吞吐量（QPS / chip）分别是多少？

{% details 点击查看解答 %}

单芯片 QPS 决定了单位算力的每 token 推理成本：

$$\text{QPS / chip} = \frac{B}{T_{\text{step}} \cdot L_{\text{decode}} \cdot N} \approx \frac{43}{0.019 \times 512 \times N} \approx \frac{4.42}{N}$$

代入各自芯片数 $N$ 得：

| 精度（dtype） | 最小拓扑芯片数 $N$ | QPS / chip |
| :---: | :---: | :---: |
| bfloat16 | 16 (`4x4`) | **0.27** |
| int8 | 8 (`4x2`) | **0.55** |
| int4 | 4 (`2x2`) | **1.11** |

*工程修正提示*：上述数字偏乐观，因为它忽略了前向传播的工作内存（Working Memory，即激活值与注意力中间态）。配合 FlashAttention 后这一误差有所缩小，但实际生产吞吐通常约为理论值的一半。要逼近峰值吞吐，必须把芯片数扩至 2 倍以上并大幅拉高批大小。

{% enddetails %}

**推算 8（拓扑翻倍的扩容反直觉）：** 如果将上述三个最小拓扑的芯片数量全部**翻倍**，单芯片吞吐量（QPS / chip）会如何变化？

{% details 点击查看解答 %}

以 bfloat16 为例，从 `4x4`（16 卡）扩容到 `4x8`（32 卡）后，总 HBM 从 256 GB 翻倍至 512 GB，但模型参数依然只占 140 GB！于是留给 KV Cache 的显存从 116 GB 暴涨至 **372 GB**（超过 3 倍），最大批大小从 43 跃升至 **140**。

由于每卡 HBM 依然满载，单步延迟维持 19 ms 不变，系统总 QPS 跃升至 `140 / (0.019 * 512) = 14.39`，折合单芯片吞吐为 `14.39 / N`：

| 精度与翻倍后拓扑 | 芯片数 $N$ | 最大 Batch Size | QPS / chip（相比最小拓扑） |
| :---: | :---: | :---: | :---: |
| bfloat16 (`4x8`) | 32 | 140 | **0.44**（+63%） |
| int8 (`4x4`) | 16 | 140 | **0.90**（+64%） |
| int4 (`2x4`) | 8 | 140 | **1.80**（+62%） |

**核心系统洞见：当部署受限于 KV Cache 显存容量时，装得下模型的最小拓扑绝不是性价比最高、单卡吞吐最强的拓扑！** 扩容把新增 HBM 100% 转化为 KV Cache 并发度，摊薄了固定权重的带宽成本。

{% enddetails %}

你可以立刻在下方模拟器中切换 **bf16 / int8 / int4**，调节并发批大小 $B$ 与上下文长度 $S$，亲手验证在 8 卡 TPU v5e（128 GB 总 HBM）上的 OOM 边界、单步延迟与系统吞吐变化：

<div class="interactive-widget" data-widget="inference-sim"></div>

## <span class="step-badge">04</span> 张量并行通信墙：为什么 `4x8` 跑 bf16 会撞墙？

既然拓扑翻倍能显著提升单芯片 QPS，那我们能否无止境地扩大张量并行（Model Parallelism）规模？答案取决于 **ICI 芯片间互联通信墙**。

<div markdown=1 class="formula-card">
<p class="box-label">核心公式 · 张量并行 ICI 通信上限与三项单矩阵耗时</p>

在算力受限区，沿 $M_Y$ 个拓扑轴进行 $Y$ 路模型并行时，不陷入通信受限的临界条件为：

$$Y \le \frac{F \cdot M_Y}{2200}$$

而在任意批大小 $B$ 下，可以直接对比单个 MLP 矩阵乘法的三项底层耗时：

$$T_\text{ici comms} = \frac{2BD}{W_\text{ici}}, \qquad T_\text{hbm comms} = \frac{2DF}{Y \cdot W_\text{hbm}}, \qquad T_\text{math} = \frac{2BDF}{Y \cdot C}$$

</div>

**推算 9（`4x8` 分片可行性与三项微秒级核验）：** 假设我们希望在 TPU v5e `4x8`（32 卡）上以 bfloat16 部署 LLaMA 3-70B。在 Decode 阶段应采用何种分片策略？能否避免陷入通信受限（Communication-bound）？int8 与 int4 对应的翻倍拓扑又如何？

{% details 点击查看解答 %}

在生成阶段，核心分片手段就是**模型并行（张量并行）**。将 LLaMA 3-70B 的 $F = 28{,}672$ 与 2D 拓扑轴数 $M_Y = 2$ 代入通信上限公式：

$$Y_{\max} = \frac{28{,}672 \times 2}{2200} \approx \mathbf{26}$$

这意味着在算力受限的高吞吐区间，纯模型并行最多只能扩展到 **16 颗芯片（`4x4`）**；一旦扩展到 **`4x8`（32 芯片）** 就会撞上 ICI 通信墙——何况现实中计算与通信无法做到 100% 重叠（Overlap），理论上限本身已经偏乐观。**结论：无法在 `4x8` 上用纯模型并行高效跑满 bf16 吞吐，工程上首选 `4x2`，顶多用到 `4x4`。**

**但是，低批大小下的带宽受限区是例外：** 当系统本就受限于 HBM 带宽而非 MXU 算力时，临界上限放宽为 $Y \approx F / (8B)$。例如当 $B = 64$ 时，$Y_{\max} = 28{,}672 / (8 \times 64) = 56$。直接核验 `4x8`（$Y = 32, B = 64$）上的三项单矩阵耗时：

- **ICI 通信耗时**：$T_\text{ici comms} = (2 \times 64 \times 8192) / 9\text{e}10 \approx \mathbf{11\,\mu\text{s}}$
- **HBM 权重加载耗时**：$T_\text{hbm comms} = (2 \times 8192 \times 28{,}672) / (32 \times 8.2\text{e}11) \approx \mathbf{18\,\mu\text{s}}$
- **MXU 计算耗时**：$T_\text{math} = (2 \times 64 \times 8192 \times 28{,}672) / (32 \times 1.97\text{e}14) \approx \mathbf{4\,\mu\text{s}}$

可见在 $B = 64$ 时，系统依然由 HBM 带宽主导（$18\,\mu\text{s} > 11\,\mu\text{s} > 4\,\mu\text{s}$）——因此从 `4x4` 扩到 `4x8` 虽然救不了峰值吞吐，但确实能**有效压低单步延迟**！

**量化的隐藏红利：** 回头看推算 8 中 int8 (`4x4`, 16 卡) 和 int4 (`2x4`, 8 卡) 的翻倍拓扑，它们的芯片数均 $\le 16 < 26$，**纯模型并行完全可行且不会撞通信墙**。量化不仅缩小了显存、加快了搬运，还把所需拓扑压回了通信安全区内。

{% enddetails %}

<p markdown=1 class="takeaway"><strong>工程提示：</strong>有效模型并行度的上限由 $d_{ff}$ 和参与分片的拓扑轴数共同决定，通常落在 **8 到 32 之间**。为了满足严格的低延迟 SLA，你可以刻意突破这一上限，但代价是单芯片吞吐量必然折损。</p>

## <span class="step-badge">05</span> Prefill 延迟与分离式推理（Disaggregated Serving）配比

与高度带宽受限的 Decode 不同，**Prefill 阶段**一次并行处理整段提示词（数千 token），牢牢处于**计算受限区**。将 Prefill 与 Decode 解耦部署在独立集群上（即 **分离式推理 Disaggregated Serving**），可以避免长 Prefill 阻塞在线解码并分别采用最优分片，但必须精确匹配两类节点的数量配比。

**推算 10（Prefill 首字延迟 TTFT）：** 假设 Prefill 阶段达到 40% MFU，在 16 颗 TPU v5e 上处理一段长度 $S = 8192$ 的提示词需要多长时间？

{% details 点击查看解答 %}

8k token 输入稳稳落入计算受限区，直接按前向总 FLOPs（$2 \cdot N_{\text{params}} \cdot S$）核算：

$$T_{\text{prefill}} = \frac{2 \times 70\text{e}9 \times 8192}{16 \times 1.97\text{e}14 \times 0.4} \approx \mathbf{0.91\text{ s}}$$

相比十几毫秒的单步解码时间，一次 8k 长上下文 Prefill 需要近 1 秒，是端到端首字延迟（TTFT）的主要来源。

{% enddetails %}

**推算 11（稳态 KV Cache 驱逐率）：** 假设请求的中位 Prefill 长度为 $P = 8192$，中位 Decode 长度为 $G = 4096$，Decode 批大小 $B = 32$。稳态下，平均每个解码步会有多少条序列完成生成？平均每步会从 KV Cache 中驱逐（Evict）多少个 token？

{% details 点击查看解答 %}

- 平均每生成 4096 个 token 结束一条序列，即每条序列在每步有 $1 / 4096$ 的概率完成。在 $B = 32$ 时，平均每步完成并驱逐 **`32 / 4096` 条序列**。
- 每条序列结束时累积的 KV Cache 长度为 $P + G = 8192 + 4096$，因此每步平均驱逐的 token 数为：

$$\text{Evicted tokens / step} = \frac{32 \times (8192 + 4096)}{4096} = \mathbf{96\text{ tokens}}$$

推广到一般情形，稳态每步驱逐的 KV token 数为：

$$\frac{B \cdot (P + G)}{G}$$

{% enddetails %}

**推算 12（分离式集群 P/D 节点配比）：** 采用分离式推理服务，假设 Prefill 中位长度为 8192（耗时 910 ms），Decode 中位长度为 512，沿用上述 bfloat16 延迟（按 $B \approx 32$ 近似估算，单步 19 ms）。为了让两类集群同时满载饱和，Prefill 节点数 $N_P$ 与 Decode 节点数 $N_G$ 的配比应是多少？

{% details 点击查看解答 %}

这是一个典型的**流水线供需守恒问题**：

- **Prefill 侧产出速率**（条序列 / 秒）：$N_P / T_{\text{prefill}} = N_P / 0.91$
- **Decode 侧消纳速率**（条序列 / 秒）：$B \cdot N_G / (T_{\text{step}} \cdot L_{\text{decode}}) = 32 \cdot N_G / (0.019 \times 512)$

令两者相等：

$$\frac{N_P}{0.91} = \frac{32 \cdot N_G}{0.019 \times 512} \implies N_P \approx \mathbf{3\,N_G}$$

也就是说，在“8k 长输入 + 512 短输出”的典型 RAG / 摘要负载下，**所需的 Prefill 服务器数量大约是 Decode 服务器的 3 倍！**

{% enddetails %}

<div markdown=1 class="intuition-box">
<p class="box-label">核心直觉 · P/D 节点配比守恒</p>

分离式部署的配比完全由业务负载的**输入/输出长度比（$P / G$）**与两侧硬件效率共同决定：输入越长、输出越短，Prefill 算力池占比越高；反之（如长思考链 Reasoning 模型输出数千 token），瓶颈则会倒向 Decode 侧的 KV Cache 容量与带宽。

</div>

## <span class="step-badge">06</span> 延迟-吞吐帕累托前沿与单步耗时逐项拆解

现在固定采用 **TPU v5e `4x4`（16 路张量并行，int8 权重 + bf16 算力）**——这是在 MLP 块中不撞通信墙的合理上限——通过两张交互式 Plotly 图表审视完整的性能版图。

### 帕累托前沿：单芯片吞吐 vs. 单 token 延迟

拖动下方滑块切换上下文序列长度，观察曲线沿批大小（Batch Size）演进的形态；每条曲线的终点对应 KV Cache 刚好填满 256 GB HBM 时的最大批大小：

<figure class="plotly-embed">
  <iframe src="{{ 'assets/plotly/pareto.html' | relative_url }}" title="Latency/throughput Pareto frontier for LLaMA 3-70B" loading="lazy" scrolling="no"></iframe>
  <figcaption><b>图：</b>LLaMA 3-70B（int8 权重，16 路张量并行）在 TPU v5e 4x4 上的单芯片吞吐量 vs. 单 token 延迟曲线，沿曲线变化的参数为批大小（Batch Size）。拖动滑块可切换上下文长度；每条曲线的终点对应 KV Cache 刚好填满 HBM 时的最大批大小。</figcaption>
</figure>

这张帕累托前沿揭示了三条极其尖锐的工程规律：

- **剧烈的成本-延迟杠杆**：仅以单 token 延迟翻倍为代价，就能把单 token 推理成本压低约 **100 倍**！整条曲线的步长横跨低批大小的 `5.5 ms` 至超大批大小的 `20 ms`。
- **长上下文永远触不到算力拐点**：在 2k 上下文下，批大小触及 W8A16 的 Roofline 拐点 $B = 120$ 后，单卡吞吐在约 `1 token / ms / chip` 处趋平；但随着上下文拉长，HBM 根本装不下 120 条 KV 序列，系统在撞上显存上限前**永远无法进入算力饱和区**。
- **同吞吐、高延迟惩罚**：在相同单芯片吞吐水平下，长上下文对应的单步延迟明显更高，因为 KV Cache 加载已取代模型参数成为首要耗时项。

### 单步解码耗时拆解：参数加载 vs. KV 加载 vs. FLOPs 计算

进一步将单步耗时拆解为三部分（阴影区域代表 MLP 块进入计算受限区的范围）：

<figure class="plotly-embed">
  <iframe src="{{ 'assets/plotly/latency_breakdown_log.html' | relative_url }}" title="Decode step time breakdown for LLaMA 3-70B" loading="lazy" scrolling="no"></iframe>
  <figcaption><b>图：</b>LLaMA 3-70B 在 TPU v5e 4x4 上单步解码耗时随批大小的变化拆解，分为参数加载、KV Cache 加载和 FLOPs 计算三部分。总耗时等于 KV 加载时间加上“参数加载与 FLOPs 耗时二者中的较大值”。拖动滑块可改变上下文长度。</figcaption>
</figure>

从对数拆解图中可以看到一条极具说服力的分水岭：小批大小时，参数加载主宰一切；随着批大小增长，FLOPs 计算与 KV Cache 加载快速攀升；**而在所有超过 2048 的上下文长度下，花在 KV Cache 读取上的时间全面超过了 FLOPs 计算时间！** 即使不断拉高批大小，长上下文解码的终极瓶颈仍是 KV Cache 带宽。

### 跨拓扑实时拆解：4 / 8 / 16 / 32 卡横向对比

上方 Plotly 固定在 16 卡（`4x4`），使用下方交互面板可以自由切换 **4 / 8 / 16 / 32 卡 TPU v5e**、并发 Batch $B$ 与上下文长度 $S$，把 **权重搬运、KV 读取、ICI 通信、MXU 计算** 四项耗时放在同一把标尺下直接对照：

<div class="interactive-widget" data-widget="llama3-serve-pareto"></div>

<p markdown=1 class="takeaway"><strong>黄金法则：</strong>对于 LLaMA 3-70B，在绝大多数生产配置下系统都严重受限于 **KV Cache 显存带宽与 HBM 容量**。正因如此，GQA、MQA、MLA、KV 量化等一切能压缩 KV Cache 体积的技术，都是撬动长上下文生成吞吐的最强杠杆。</p>

{% details 实现这套屋顶线计算的代码其实非常简单。 %}

以下是生成上述 Roofline 与帕累托曲线的完整 Python 计算代码：

```py
import numpy as np

num_chips = 16  # 固定总模型并行路数为 16
bytes_per_param = 1  # int8 表示每个参数占 1 字节
param_count = 70e9
param_size = bytes_per_param * param_count
sequence_length = 8192  # 可按需调整该上下文长度

hbm_bandwidth = 8.20E+11  # TPU v5e HBM 带宽
flops = 1.97E+14  # TPU v5e bf16 算力

def kv_cache_size(bs):
    return 2 * bs * 128 * 8 * 80

def min_topology(bytes):
    return 2 ** np.ceil(np.log2(bytes / 16e9))

def get_max_batch_size(
    num_chips: int,
    sequence_length: int,
    param_size: float,
) -> int:
  batch_sizes = np.arange(1, 1024, 4)
  kv_sizes = kv_cache_size(sequence_length * batch_sizes)
  required_chips = min_topology(kv_sizes + param_size)
  max_idx = np.where(required_chips <= num_chips)[0][-1]
  return max_idx

max_idx = get_max_batch_size(
    num_chips=num_chips,
    sequence_length=sequence_length,
    param_size=param_size,
)  # 计算显存可容纳的最大批大小
batch_sizes = np.arange(1, 512, 1)[:max_idx]
kv_sizes = kv_cache_size(sequence_length * batch_sizes)

kv_comms_time = kv_sizes / (num_chips * hbm_bandwidth)

param_comms_time = param_size / (num_chips * hbm_bandwidth)
param_comms_time = np.asarray([param_comms_time] * batch_sizes.shape[0])

flops_time = 2 * param_size * batch_sizes / (num_chips * flops)  # 按 2ND 近似成立

mlp_time = np.maximum(flops_time, param_comms_time)
attn_time = kv_comms_time  # 生成阶段注意力始终受限于显存带宽

latency = 1000 * (mlp_time + attn_time)
throughput = batch_sizes / (latency * num_chips)
```

请注意代码如何显式分离了两个延迟来源（KV 加载与参数加载），并用 `np.maximum(flops_time, param_comms_time)` 精准刻画了 MLP 块在带宽受限与计算受限之间的 Roofline 切换。

{% enddetails %}

## <span class="step-badge">07</span> 实战练习题与从零构建路线图

以下四道实战题将本章方法迁移到 **LLaMA 3-405B** 与 **LLaMA 3-8B** 两个极端尺寸，并给出亲手搭建端到端推理引擎的五步工程路线：

**问题 1（LLaMA 3-405B 屋顶线下界）：** LLaMA 3-405B 每次前向传播平均每个 token 需要多少 FLOPs？假设处于算力受限区（FLOPs-bound），在 $N$ 颗 TPU v5e 芯片上执行一次前向传播的耗时下界是多少？如果处于通信/显存带宽受限区（Comms-bound）又如何？（暂且忽略单卡装不下该模型的事实。）

**问题 2（LLaMA 3-8B 高并发显存核算）：** 假设以批大小 `BS = 240`、int8 权重和 int8 KV Cache 部署 LLaMA 3-8B。请问（a）模型参数、（b）KV Cache 以及（c）峰值工作激活值（粗略估算）分别占用多少字节？能够运行这一配置的最小 TPU v5e 拓扑是什么？

**问题 3（LLaMA 3-405B 严格 SLA 选型）：** 你会如何在 TPU v5e 上部署 LLaMA 3-405B（采用 int8 权重与 bfloat16 FLOPs）？若业务给出严格的 **15 ms / token** 延迟上限，能达到最高吞吐量的部署配置是什么？理论上的最小单步耗时又是多少？

**问题 4（从零实现 LLaMA 3-8B 推理栈 · 五步路线图）：** 搭建完整训练流水线既昂贵又繁琐，但直接加载 [HuggingFace 上的 LLaMA 3.1-8B-Instruct 权重](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/) 从零构建推理引擎极具启发意义，建议按以下五步推进：

1. **权重加载与结构透视**：下载 LLaMA 3-8B 权重并在 Colab 中加载，用 [TreeScope](https://github.com/google-deepmind/treescope) 可视化每一个张量。核算参数总量是否符合预期，并拆解 MLP 与 Attention 各自的参数占比。
2. **朴素前向采样循环**：先不考虑 Prefill/Decode 分离或任何优化，实现完整前向传播（仅对照 LLaMA-3 论文，必要时参考 [`jax-ml/jax-llm-examples/llama3`](https://github.com/jax-ml/jax-llm-examples/tree/main/llama3)，重点留心 RoPE 位置编码与因果掩码）。输入提示词、取 argmax token 并循环生成连贯文本（单颗 >16 GiB HBM 的 TPU 即可运行）。
3. **接入 KV Caching**：缓存前向传播算出的 Key/Value 张量并在后续解码步直接复用，让采样循环提速一个数量级。
4. **实现 Prefill / Decode 分离部署**：将 Prefill 服务器与 Decode 服务器部署到独立芯片组上——Prefill 侧处理单条长提示词并将 KV 状态传递给批量解码的 Decode 侧。
5. **用 Pallas 手写 FlashAttention**：尽量独立实现一遍，切身感受分块计算与片上 VMEM 复用如何把注意力算子从 HBM 带宽瓶颈中解放出来。

<h3 class="next-section">以上就是第 8 部分的全部内容！想进入第 9 部分深入探索 XLA 与 TPU 性能剖析（Profiling），请点击<a href="../profiling/">这里</a>。</h3>
