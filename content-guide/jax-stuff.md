---
title: "用 JAX 编程 TPU（Programming TPUs in JAX）"
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">① 全局数组与 SPMD 心智模型</div>
    <p>把集群抽象为逻辑多维 <code>Mesh</code>，通过 <code>NamedSharding</code> 与 <code>PartitionSpec</code> 把跨卡张量当作单张全局数组来编程。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">② Auto vs Explicit 分片推导</div>
    <p><strong>Auto</strong> 把通信决策交给 XLA Shardy；<strong>Explicit</strong> 把分片写入 JAX 类型系统（<code>jax.typeof</code>），出现歧义立即在追踪期报错。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">③ <code>shard_map</code> 局部视角掌控</div>
    <p>下沉到单设备局部视角，亲手编排 <code>ppermute</code>、<code>all_gather</code>、<code>psum</code> 与 <code>all_to_all</code>，实现极致通信-计算重叠。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">④ 实战压榨：311 μs → 244 μs</div>
    <p>手写集合矩阵乘法（Collective Matmul），把阻塞式 AllGather 隐藏在环状计算流水中，逼近 224 μs 无分片基线。</p>
  </div>
</div>

前面各章从屋顶线、TPU 拓扑与集合通信原语出发，建立了大模型扩展的定量模型。本章将所有理论直接落到 **JAX 工程代码** 上（核心脉络参考 [JAX `shard_map` JEP](https://jax.readthedocs.io/en/latest/jep/14273-shard-map.html)），所有示例均可在 [Google Colab](https://colab.sandbox.google.com/)、Kaggle TPU 或 8 核虚拟 CPU 网格上直接运行。

## <span class="step-badge">01</span> JAX 并行编程全景：三大范式与 SPMD 心智模型

在多设备编程（multi-device programming）领域，JAX 并没有把工程师锁死在单一抽象层级上，而是沿“自动化程度 vs 控制粒度”的谱系提供了三种正交范式：

1. **Auto（交给编译器接管，Compiler, take the wheel!）**：调用搭配 `Auto` 网格轴的 `jax.jit`，只传入分片后的输入张量。底层由 OpenXLA 的 [Shardy](https://openxla.org/shardy) 分片传播器自动推导所有中间张量布局，并在必要处自动插入 `AllGather`、`ReduceScatter`、`AllReduce` 等集合通信原语。
2. **Explicit（交给 JAX 类型系统接管，JAX, take the wheel!）**：调用搭配 `Explicit` 网格轴的 `jax.jit`。依然保持单设备全局写法，但分片传播上移到 **JAX 追踪期（trace-time）** 成为静态类型的一部分；凡是存在多种合法通信解法的歧义算子，JAX 直接报错，强制工程师显式消解歧义。
3. **Manual（显式局部视角，`shard_map`）**：放弃全局视角，进入单设备局部视角（per-device local view）。每张卡只看到自己的局部切片，所有跨卡通信必须通过 `jax.lax.all_gather`、`jax.lax.psum`、`jax.lax.ppermute` 等原语显式写出，彻底杜绝编译器“自作主张”的通信开销。

| 模式（Mode） | 编程视角（View） | 显式分片（Explicit Sharding） | 显式集合通信（Explicit Collectives） | 核心 API | 典型定位 |
|:---:|:---:|:---:|:---:|:---|:---|
| **Auto（自动）** | 全局（Global） | ❌（XLA Shardy 推导） | ❌（编译器自动插入） | `jax.jit` + `AxisType.Auto` | 快速原型、常规 DP / FSDP / TP 组合 |
| **Explicit（显式）** | 全局（Global） | ✅（JAX 静态类型检查） | ❌（根据输出类型确定性降级） | `jax.jit` + `AxisType.Explicit` | 生产级模型代码、零静默性能退化 |
| **Manual（手动）** | 单设备局部（Per-device） | ✅（`in_specs` / `out_specs`） | ✅（手写 `lax.p*` 原语） | `jax.shard_map` | Collective Matmul、Ring Attention、分布式 MoE |

<div class="interactive-widget" data-widget="jax-modes-compare"></div>

### 工程视角对比：JAX 全局 SPMD vs PyTorch DDP / FSDP / DTensor

许多从 PyTorch 转向 JAX/TPU 的工程师，初学时最容易卡在“代码里既没有 `rank` 分支，也没有 `torch.distributed.all_reduce`，分布式究竟是在哪里发生的？”。二者的底层心智模型有本质差异：

<div class="compare-grid">
<div markdown=1 class="compare-card">

#### PyTorch 传统多进程模型（DDP / FSDP / Megatron）

- **默认视角**：进程局部（Per-rank local view）。每个进程看到的是本地 `Tensor` 分片，通信依赖显式 `ProcessGroup` 与 `dist.all_reduce` / Hook 回调。
- **并行切换成本**：把模型从 FSDP 改为 2D（FSDP + TP）往往需要侵入式修改线性层实现（如 `ColumnParallelLinear` / `RowParallelLinear`）并维护多组通信子组。
- **趋同演进**：PyTorch 近年引入的 `DTensor` + `DeviceMesh` 正在向全局分片语义靠拢，但在算子级全图融合与通信自动推导上仍弱于 XLA 整图编译栈。

</div>
<div markdown=1 class="compare-card">

#### JAX 全局数组模型（GSPMD / Shardy / `shard_map`）

- **默认视角**：全局单一数组（Global-array SPMD）。逻辑张量形状与集群规模解耦；硬件拓扑被抽象为带命名的逻辑 `Mesh`。
- **并行切换成本**：模型前向代码保持纯单卡数学形式；从纯数据并行切换到 FSDP + TP，本质上只是修改参数与激活的 `PartitionSpec` 元数据。
- **逃生舱机制**：当整图编译器（Auto/Explicit）无法调度出最优 Overlap 时，只需对热点子模块（如单个 Matmul 或 MoE 路由层）局部套用 `shard_map`，其余 95% 代码仍保留全局视角。

</div>
</div>

<div class="intuition-box">
<div class="box-label">生产选型决策准则：什么时候停留在 Auto，什么时候切 Explicit / shard_map？</div>

- **停留在 Auto**：探索模型架构、常规 Transformer 训练/推理基线阶段；先看 [第 9 部分 XProf 剖析](../profiling/)，只有确认编译器确实引入了异常通信才向下深挖。
- **切换到 Explicit**：进入稳定训练或团队多人协作阶段。用类型系统在编译/追踪期拦截意外的 Reshard 或歧义规约，避免“某次 PR 改了一个 `reshape` 导致隐式 `AllGather` 吞掉 40% 吞吐”。
- **下沉到 Manual（`shard_map`）**：满足以下任一条件时——① 需要表达**非均匀/局部依赖操作**（如单卡内局部切片或自定义 MoE 路由）；② 需要打破 XLA 默认串行通信，手写 **计算-通信重叠（Overlap）** 算子（如 Collective Matmul、双向环状归约、Ring Attention）。

</div>

---

## <span class="step-badge">02</span> 自动分片模式（Auto Sharding）与 Mesh 核心原语 {#auto-sharding-mode}

在 JAX 中，`jax.jit` 承担双重职责：

1. **即时编译（JIT Compilation）**：将 Python 函数追踪并编译为底层 XLA HLO → LLO 机器码，消除 Python 解释器开销并完成算子融合。
2. **自动并行化（Auto SPMD Lowering）**：一旦输入张量携带分片元数据，或显式指定了 `in_shardings` / `out_shardings`，XLA Shardy 会自动将整张计算图切分到多台设备上，并插入必需的集合通信。

在写第一行并行代码前，必须精准掌握 JAX 分片系统的三个基石对象：

- **`Mesh`（逻辑设备网格）**：通过 `jax.make_mesh(axis_sizes, axis_names, axis_types)` 把扁平设备列表组织成带命名轴的多维阵列（例如 4×2 的 `('X', 'Y')` 网格），并指定每个轴的分片模式（`Auto` 或 `Explicit`）。调用 `jax.set_mesh(mesh)` 可将其设为全局默认网格。
- **`PartitionSpec`（简称 `jax.P`）**：描述张量每个逻辑维度沿哪条（或哪几条）网格轴切分；`None` 表示该维度在对应轴上不切分（即跨设备复制，replicated）。
- **`NamedSharding(mesh, P(...))`**：将逻辑切分规则 `PartitionSpec` 绑定到具体物理 `Mesh`，唯一确定每个设备持有的物理切片。

<div class="interactive-widget" data-widget="jax-sharding"></div>

### 实战示例：用 `jax.jit` 实现 2D 混合分片矩阵乘

下面这段完整代码可以在普通 CPU 上直接运行（通过 `jax_num_cpu_devices=8` 虚拟出 8 台设备），构造一个 4×2 的 `('X', 'Y')` 网格并执行分片矩阵乘法：

```py
import jax
import jax.numpy as jnp

Auto = jax.sharding.AxisType.Auto

# 创建 8 个虚拟 CPU 设备，这样即使没有 TPU 也能在 CPU 上运行本示例。
jax.config.update("jax_num_cpu_devices", 8)

# 创建一个 2D 的 4x2 设备网格（mesh），轴名称为 X 和 Y，并设为 JAX 默认网格。
# 我们显式告知 JAX：沿这些轴的分片推导交给 XLA 编译器自动完成。
mesh = jax.make_mesh(axis_sizes=(4, 2), axis_names=('X', 'Y'), axis_types=(Auto, Auto))
jax.set_mesh(mesh)

# 创建权重矩阵 W 与输入激活 In，并将它们分片到各个设备上。
In = jnp.zeros((8, 2048), dtype=jnp.bfloat16, device=jax.NamedSharding(mesh, jax.P('X', 'Y')))
W = jnp.zeros((2048, 8192), dtype=jnp.bfloat16, device=jax.NamedSharding(mesh, jax.P('Y', None)))

def matmul_square(In, W):
  return jnp.einsum('bd,df->bf', jnp.square(In), W)

# 在这里显式编译这个分片矩阵乘法函数。编译器会自动插入所有
# 必要的通信操作（例如在矩阵乘法之后插入一次 AllReduce）。
jit_matmul = jax.jit(matmul_square, out_shardings=jax.P('X', None)).lower(In, W).compile()

out = jit_matmul(In, W)
```

**硬件层面到底发生了什么？**

1. **输入布局**：首先在多台设备上构造了分布式张量 `In` 和 `W`<d-footnote>请注意我们创建它们的方式：在数组创建函数中传入 `device` 参数只是创建特定分片数组的方法之一。另一种方法是先正常用 `jnp.array(....)` 创建数组，再调用类似 `jax.device_put(..., jax.P('X', 'Y'))` 的接口。还有一种方式是写一个专门生成所需数组的函数，然后配合你期望的 `out_shardings` 对该函数做 `jit` 编译。</d-footnote>。用[第 3 部分分片记号](../sharding/)表示，权重 $W[D_Y, F]$ 沿收缩维 $D$ 做 2 路分片，激活 $\text{In}[B_X, D_Y]$ 沿 batch 维切 4 路、收缩维切 2 路（共 8 路，即数据并行 + 张量并行混合）。
2. **局部计算与自动通信**：单设备下 `matmul_square` 只需逐元素平方再乘矩阵；但在分布式下，由于要求输出为 `P('X', None)`（沿 $B$ 分片、沿 $F$ 复制），收缩维 $D$ 被切分后每张卡只得到部分和 $\{U_Y\}$，因此 XLA 必须在末尾自动补上一次沿 $Y$ 轴的 `AllReduce`。

<div class="formula-card">
<div class="box-label">底层执行的两步分片语义（SPMD Lowering）</div>

1. **本地分片矩阵乘（产生未归约部分和）**：

   $$\text{Out}[B_X, F]\,\{U_Y\} = \text{In}[B_X, D_Y] \times_D W[D_Y, F]$$

2. **沿 $Y$ 轴跨设备归约**：

   $$\text{Out}[B_X, F] = \mathbf{AllReduce}_Y\!\left(\text{Out}[B_X, F]\,\{U_Y\}\right)$$

</div>

调用 `jit_matmul.as_text()` 打印编译后的底层 HLO，可以看到 XLA 精确生成了上述两步（大幅精简后）：

```py
# 这个 fusion 算子就是对分片后的输入与权重矩阵执行的实际矩阵乘法
%fusion = bf16[2,8192]{1,0:T(4,128)(2,1)S(1)} fusion(bf16[2,1024]{1,0:T(4,128)(2,1)} %param, bf16[8192,1024]{1,0:T(8,128)(2,1)S(1)} %copy-done)

# 跨设备规约部分和（partially summed）结果
ROOT %AllReduce = bf16[2,8192]{1,0:T(4,128)(2,1)} AllReduce(bf16[2,8192]{1,0:T(4,128)(2,1)S(1)} %fusion)
```

留意 HLO 中的单设备局部张量形状：`bf16[2, 1024]` 正是全局形状 `[8, 2048]` 按 `X=4, Y=2` 切分后的物理局部尺寸（$8/4 = 2$，$2048/2 = 1024$），紧接着 `ROOT %AllReduce` 沿 `Y` 轴汇总部分和。

### Auto 模式的工程痛点：“挠编译器痒痒（Compiler Tickling）”

[Shardy](https://openxla.org/shardy) 和 `jit` 在绝大多数标准场景下像魔法一样好用，但自动推导并不保证全局最优。在真实生产排障中，经常会出现打开 XProf 剖析图后大吃一惊：一个意料之外的巨型 `AllGather` 吞掉了 80% 的步时间。

此时，Auto 模式下的补救手段是用 `jax.lax.with_sharding_constraint` 为中间激活显式加锚点，强行引导编译器按指定布局传播（下例示范强行要求中间激活 `hidden` 沿 `Y` 维分片，虽然此处未必是性能最优解）：

```py
import jax
import jax.numpy as jnp

Auto = jax.sharding.AxisType.Auto

mesh = jax.make_mesh((4, 2), ('X', 'Y'), (Auto, Auto))
jax.set_mesh(mesh)

def matmul(x, W_in, W_out):
  hidden = jnp.einsum('bd,df->bf', x, W_in)
  hidden = jax.lax.with_sharding_constraint(hidden, jax.P('X', 'Y'))
  return jnp.einsum('bf,df->bd', hidden, W_out)
```

<p markdown=1 class="takeaway"><strong>Auto 模式的边界：</strong>在自动分片世界里，约 60% 的并行调优工作都在反复插入 <code>with_sharding_constraint</code> 来“安抚编译器”。然而，即使你给每个中间张量都加上约束，在真正跑编译并看 HLO/XProf 之前，依然无法从语言层面确定通信是否符合预期——这正是 <strong>Explicit Sharding</strong> 诞生的根本动因。</p>

---

## <span class="step-badge">03</span> 显式分片模式（Explicit Sharding / Sharding-in-Types） {#explicit-sharding-mode}

<div class="intuition-box">
<div class="box-label">核心直觉：把分片提升为静态类型系统的一等公民</div>

在 **Explicit Sharding（类型中的分片，Sharding-in-Types）** 模式下，你依然像写单卡代码一样操作全局张量，但分片传播规则从 XLA 编译器上移到了 **JAX 层级**：
- 每个 JAX 原语都有确定的分片推导规则；
- 任何中间张量的分片都可以直接在追踪期用 `jax.typeof(x)` 打印验证（形如 `float32[8@X, 2@Y]`）；
- 一旦某个算子的输出分片存在**多种合理解释（即通信歧义）**，JAX 会在追踪期直接抛出异常，拒绝替你静默猜测。

</div>

先看一个无歧义的逐元素算子示例（在 2×2 TPU v5e 网格上，逐元素乘 2 唯一合理的结果就是保持输入分片不变）：

```py
import jax
import jax.numpy as jnp
import numpy as np

Explicit = jax.sharding.AxisType.Explicit

# 运行在 2x2 的 TPU v5e 网格上，为硬件的两个物理轴赋予名称。
mesh = jax.make_mesh(axis_sizes=(2, 2), axis_names=('X', 'Y'), axis_types=(Explicit, Explicit))

# 告知 JAX 所有操作都默认使用该网格，此后只需指定 PartitionSpec（即 P）即可。
jax.set_mesh(mesh)

x = jax.device_put(np.arange(16, dtype=np.float32).reshape(8, 2), jax.P('X', 'Y'))

@jax.jit
def f(x):
  print(jax.typeof(x))  # float32[8@X,2@Y]
  out = x * 2
  print(jax.typeof(out))  # float32[8@X,2@Y]
  return out

f(x)
```

### 当分片产生通信歧义时：编译期硬拦截

现在把第 02 节的 `matmul_square` 迁移到 Explicit 模式——输入 $\text{In}$ 为 `bfloat16[8@X, 2048@Y]`，权重 $W$ 为 `bfloat16[2048@Y, 8192]`，直接执行 `jnp.einsum`：

```py
# 创建权重矩阵 W 与输入激活 In，并将它们分片到各个设备上。
In = jnp.zeros((8, 2048), dtype=jnp.bfloat16, out_sharding=jax.P('X', 'Y'))
W = jnp.zeros((2048, 8192), dtype=jnp.bfloat16, out_sharding=jax.P('Y', None))

@jax.jit
def matmul_square(In, W):
  print(jax.typeof(In))  # bfloat16[8@X, 2048@Y]
  print(jax.typeof(W))  # bfloat16[2048@Y, 8192]
  return jnp.einsum('bd,df->bf', jnp.square(In), W)

matmul_square(In, W)  # 这里会报错
```

JAX 会在追踪期立即拦截并给出精确的诊断信息：

```
Contracting dimensions are sharded and it is ambiguous how the output should be sharded.
Please specify the output sharding via the `out_sharding` parameter.
Got lhs_contracting_spec=('Y',) and rhs_contracting_spec=('Y',)
```

为什么这里存在歧义？因为收缩维 $D$ 沿 `Y` 轴分片后，数学上存在两种等价但通信代价完全不同的输出布局（详见[第 3 部分集合通信代价](../sharding/)）：

<div class="compare-grid">
<div markdown=1 class="compare-card">

#### 选项 A：`out_sharding=jax.P('X', 'Y')`

- **触发通信**：`ReduceScatter` 沿 `Y` 轴规约并分散到特征维 $F$。
- **通信量**：约为 `AllReduce` 的 **一半**，同时把输出激活显存也沿 `Y` 轴切分（序列并行 / 张量并行常见衔接方式）。

</div>
<div markdown=1 class="compare-card">

#### 选项 B：`out_sharding=jax.P('X', None)`

- **触发通信**：`AllReduce` 沿 `Y` 轴规约并在所有 `Y` 设备上保留完整副本。
- **通信量**：`ReduceScatter` 的 **2 倍**，适合下游算子需要完整特征维 $F$ 的场景。

</div>
</div>

只要在 `einsum`（同理也适用于 `jnp.reshape` 等存在布局歧义的算子）中显式传入 `out_sharding`，歧义即刻消除，类型推导也变得完全透明：

```py
@jax.jit
def matmul_square(In, W):
  return jnp.einsum('bd,df->bf', jnp.square(In), W, out_sharding=jax.P('X', 'Y'))

out = matmul_square(In, W)
print(jax.typeof(out))  # bfloat16[8@X,8192@Y]
```

**混合使用技巧**：Auto 与 Explicit 并非二选一。你可以在同一张计算图中借助 `jax.sharding.auto_axes` 与 `jax.sharding.explicit_axes` 在不同网格轴或不同子模块之间自由切换模式（更多细节参见 [JAX Explicit Sharding 官方指南](https://docs.jax.dev/en/latest/notebooks/explicit-sharding.html)）。

---

## <span class="step-badge">04</span> 手动分片模式：基于 `shard_map` 的局部视角与极致 Overlap {#manual-sharding-mode-via-shard-map}

如果说 Auto 是“编译器代驾”、Explicit 是“类型守门员”，那么 [`jax.shard_map`](https://jax.readthedocs.io/en/latest/jep/14273-shard-map.html) 则是彻底切入**手动挡**：

- **`jax.jit` 提供全局视角（Global View）**：函数签名和内部逻辑看到的都是完整的逻辑张量形状。
- **`jax.shard_map` 提供单设备局部视角（Per-device Local View）**：输入按 `in_specs` 切分后送入各卡，函数体看到的 `x.shape` 是**本卡真实持有的局部切片**；所有跨卡通信必须手写（如 `jax.lax.all_gather`、`jax.lax.psum`、`jax.lax.pmean`、`jax.lax.ppermute`、`jax.lax.all_to_all`），最终返回值按 `out_specs` 重新拼装为全局张量。

### 入门示例：在局部视角下做跨分片非均匀切片与求平均

试着读下面这段代码，判断输出 `out` 的数学含义<d-footnote>如果你想在 Colab 中通过模拟网格亲手跑一遍这段代码，可以在单元格里先执行 `import jax; jax.config.update('jax_num_cpu_devices', 8)`。</d-footnote>：

```py
import jax
import jax.numpy as jnp

Explicit = jax.sharding.AxisType.Explicit

mesh = jax.make_mesh((2, 4), ('x', 'y'), (Explicit, Explicit))
jax.set_mesh(mesh)

x = jnp.arange(0, 512, dtype=jnp.int32, out_sharding=jax.P(('x', 'y')))

# 该函数在每台设备上只会看到原数组的 1/8。
@jax.shard_map(in_specs=jax.P(('x', 'y')), out_specs=jax.P())
def slice_and_average(x):
  assert x.shape == (512 // 8,)
  return jax.lax.pmean(x[:4], axis_name=('x', 'y'))

out = slice_and_average(x)
assert out.shape == (4,)
```

**代码拆解**：`x` 的全局长度为 512，按 `('x', 'y')` 切分到 $2 \times 4 = 8$ 颗芯片，每颗芯片本地持有连续的 64 个元素。`slice_and_average` 在每颗芯片上各自切出本地前 4 个元素，再沿 `('x', 'y')` 执行 `pmean`（跨 8 卡求均值）。因此，它等价于计算：

$$\text{out} = \text{mean}\!\left(x[0:4],\; x[64:68],\; x[128:132],\; \dots,\; x[448:452]\right)$$

如果在全局视角的 `jax.jit` 下硬写这种“按物理分片取前缀再求平均”的逻辑，必须先 `reshape` 强行对齐物理切分粒度，并祈祷 XLA 不会插入莫名其妙的通信；而在 `shard_map` 中，局部视角天然表达了真实意图，且严格只执行你写出的那一次 `pmean`。

---

### 硬核实战：手写集合矩阵乘法（Collective Matmul）实现通信-计算重叠

现在进入真实大语言模型（LLM）张量并行中最核心的性能优化战场。假设输入激活已沿模型维 $D$ 切分，权重沿输出维 $F$ 切分，我们要计算：

$$A[B_X, D_Y] \times_D W[D, F_Y] \longrightarrow \text{Out}[B_X, F_Y]$$

<div class="compare-grid">
<div markdown=1 class="compare-card">

#### 朴素串行写法（默认 `jit` 行为）

1. $A[B_X, D] = \mathbf{AllGather}_Y\!\left(A[B_X, D_Y]\right)$
2. $\text{Out}[B_X, F_Y] = A[B_X, D] \times_D W[D, F_Y]$

**瓶颈**：第 1 步 `AllGather` 必须等所有分块传输完毕才能启动矩阵乘，通信期间 TPU 的 **MXU 完全空转**，无法 Overlap。

</div>
<div markdown=1 class="compare-card">

#### 集合矩阵乘法（Wang et al. 2023）

依据 [Wang et al. 2023](https://dl.acm.org/doi/pdf/10.1145/3567955.3567959) 的环状流水思想，把 `AllGather` 拆解为 $Y-1$ 步 **环置换（Ring Permute）**：
- 每张卡立即用**当前本地持有的 $A$ 分块**与对应的 $W$ 分块做子矩阵乘，累加到局部输出 `[B/X, F/Y]`；
- **与此同时**，通过 `lax.ppermute` 沿 `Y` 轴环形传递 $A$ 分块，把下一轮所需数据提前送到本地。

</div>
</div>

<div class="formula-card">
<div class="box-label">集合矩阵乘法的分块循环不变量（Y 轴共 M = axis_size('Y') 颗芯片）</div>

令当前芯片在 `Y` 轴上的坐标为 $\text{idx} = \text{axis\_index}(\text{'Y'})$，分块宽度 $c = D / M$。在第 $i \in \{0, 1, \dots, M-1\}$ 轮迭代中：

1. 当前驻留在芯片 $\text{idx}$ 上的 `lhs` 正好对应原激活 $A$ 的第 $(\text{idx} + i) \bmod M$ 个分块；
2. 用 `dynamic_slice_in_dim` 从本地 `rhs`（即 $W[D, F_Y]$）切出对应行块 $W_{(\text{idx}+i)\bmod M}$ 并执行乘加：

   $$\text{accum} \leftarrow \text{accum} + \text{lhs} \cdot W_{(\text{idx}+i)\bmod M}$$

3. 当 $i < M - 1$ 时，执行一次沿 `Y` 轴的**向左循环移位** `ppermute`（芯片 $j$ 发送给芯片 $(j - 1) \bmod M$），使硬件 ICI DMA 与本轮 MXU 矩阵乘并行重叠；最后一轮（$i = M - 1$）直接计算不再置换，省去一次多余通信。

</div>

下面是完整可运行的 `shard_map` 实现（设计运行于 TPU v5e-8，也可通过 `jax_num_cpu_devices=8` 在本地 CPU 上验证数值一致性）：

```py
import functools

import jax
import jax.numpy as jnp
import numpy as np

Explicit = jax.sharding.AxisType.Explicit

# 本代码设计运行在 TPU v5e-8 环境上。如果你暂时没有 TPU，
# 可以尝试设置 jax.config.update('jax_num_cpu_devices', 8) 来模拟。
#
mesh = jax.make_mesh(axis_sizes=(2, 4), axis_names=('X', 'Y'), axis_types=(Explicit, Explicit))
jax.set_mesh(mesh)

B, D, F = 1024, 2048, 8192
A = jnp.arange(np.prod((B, D))).reshape((B, D))
W = jnp.arange(np.prod((D, F))).reshape((D, F))

A = jax.device_put(A, jax.P('X', 'Y'))
W = jax.device_put(W, jax.P(None, 'Y'))

@functools.partial(jax.jit, out_shardings=jax.P('X', 'Y'))
def matmul(lhs, rhs):
  return lhs @ rhs

def collective_matmul_allgather_lhs_contracting(lhs, rhs):
  # lhs 是沿着环不断轮转的操作数；rhs 是驻留在本地的操作数
  axis_size = jax.lax.axis_size('Y')  # 本例中 axis_size = 4
  idx = jax.lax.axis_index('Y')

  chunk_size = lhs.shape[1]
  assert rhs.shape[0] % chunk_size == 0

  def f(i, carrys):
    accum, lhs = carrys
    rhs_chunk = jax.lax.dynamic_slice_in_dim(rhs, (idx + i) % axis_size * chunk_size, chunk_size)
    # 计算当前分块的矩阵乘法
    update = lhs @ rhs_chunk
    # 向左循环移位（circular shift）
    lhs = jax.lax.ppermute(
        lhs,
        axis_name='Y',
        perm=[(j, (j - 1) % axis_size) for j in range(axis_size)]
    )
    return accum + update, lhs

  accum = jnp.zeros((lhs.shape[0], rhs.shape[1]), dtype=lhs.dtype)
  accum = jax.lax.pcast(accum, ('X', 'Y'), to='varying')
  accum, lhs = jax.lax.fori_loop(0, axis_size - 1, f, (accum, lhs), unroll=True)

  # 在最后一次置换之后计算最后一个分块，使 lhs 保持在调用前的原始状态
  i = axis_size - 1
  rhs_chunk = jax.lax.dynamic_slice_in_dim(rhs, (idx + i) % axis_size * chunk_size, chunk_size)
  update = lhs @ rhs_chunk
  return accum + update

jit_sharded_f = jax.jit(jax.shard_map(
  collective_matmul_allgather_lhs_contracting,
  in_specs=(jax.P('X', 'Y'), jax.P(None, 'Y')), out_specs=jax.P('X', 'Y')))

shmapped_out = jit_sharded_f(A, W)
expected_out = matmul(A, W)

np.testing.assert_array_equal(shmapped_out, expected_out)
```

> **实现细节注记**：代码中 `jax.lax.pcast(accum, ('X', 'Y'), to='varying')` 是 Explicit/Sharding-in-Types 与 `shard_map` 协同时的关键标注——因为 `jnp.zeros` 初始在各设备上值相同（invariant），在累加随芯片变化的局部乘积前将其转为 `varying`；而 `fori_loop(..., unroll=True)` 将循环展开，让 XLA 调度器能直接看到相邻迭代间的 `lhs @ rhs_chunk` 与 `ppermute`，从而自动异步调度二者并行执行。

### XProf 实测对比：眼见为实的 Overlap 收益

在真实 TPU 上对上述实现进行性能剖析，结果极具说服力：

| 实现方案 | 实测总耗时 | 相对无分片基线开销 | XProf 瓶颈特征 |
|:---|---:|---:|:---|
| **默认 `jax.jit`（非重叠）** | **311 μs** | +38.8% | 开头存在大块阻塞式 `AllGather`，期间 MXU 闲置 |
| **手写 `shard_map` Collective Matmul** | **244 μs** | **+8.9%** | 阻塞式 `AllGather` 彻底消失，时间轴几乎全为有效矩阵计算 |
| **无收缩维分片纯矩阵乘基线** | **224 μs** | 0%（理论下界） | 零跨卡通信，纯 MXU 计算上限 |

下面是默认 `jit` 版本的 XProf 剖析图（原始链接见 [此处](https://imgur.com/a/e9I6SrM)），总耗时 **311 μs**，开头一段醒目的阻塞式 `AllGather` 暴露无遗：

{% include figure.liquid path="assets/img/not-overlapped.png" class="img-fluid" caption="默认 jax.jit 执行分片矩阵乘法的 XProf 剖析图（总耗时 311 μs）：开头的阻塞式 AllGather 独占了大量时间，期间 MXU 处于空转等待状态。" %}

而手写 `shard_map` 集合矩阵乘法的剖析图（原始链接见 [此处](https://imgur.com/a/21iy0Sv)）总耗时骤降至 **244 μs**——阻塞的 `AllGather` 已被完全消化在计算流水中，几乎全屏都是满载计算，非常逼近收缩维不分片时的 [224 μs 纯矩阵乘基线](https://imgur.com/a/i3gNKfq)：

{% include figure.liquid path="assets/img/overlapped.png" class="img-fluid" caption="手写 shard_map 集合矩阵乘法的 XProf 剖析图（总耗时 244 μs）：阻塞式 AllGather 彻底消失，通信与分块矩阵乘高度重叠，整体已非常逼近 224 μs 无分片基线。" %}

<p markdown=1 class="takeaway"><strong>TPU 性能工程闭环：</strong>先把模型在 Auto/Explicit 下跑通，用 XProf 抓出暴露在关键路径上的阻塞通信，再精准针对热点算子下沉到 <code>shard_map</code> 实现通信-计算重叠——这正是把大模型训练/推理 FLOPs 利用率推向硬件屋顶线的标准打法。更多实战模式强烈推荐阅读 <a href="https://jax.readthedocs.io/en/latest/notebooks/shard_map.html#example-1-all-gather-on-one-side">JAX 官方 <code>shard_map</code> 教程</a>。</p>

---

## <span class="step-badge">05</span> 实战练习题：从局部算子到 MoE 与双向集合矩阵乘

以下四道实战练习层层递进，覆盖局部视角算子、分布式 MoE 路由与端到端 Transformer Overlap 模块。由于 Colab 已不再免费提供 TPU v2-8 切片，建议使用 [Kaggle](https://www.kaggle.com/)（目前仍免费提供 TPU）或申请一个 8 核 GCP TPU 切片完成实测<d-footnote>如果你只是想在虚拟问题上模拟多设备网格，也可以在 CPU 上用 `import jax; jax.config.update('jax_num_cpu_devices', 8)` 虚拟出 8 个设备（需要 jax >= 0.4.27 左右），不过这无法反映真实的硬件性能。</d-footnote>。下文统一假设手头共有 $N$ 台可用设备。

### 问题 1：分片局部均值与分片内滚动差分

设激活张量 $A$ 形状为 `float32[S_X, D_Y]`，满足 $X \times Y = N$。请完成以下两项任务：

1. 编写一个 JAX 函数，计算每个 $(X, Y)$ 分片内部的均值，返回一个形状为 `[X, Y]` 的数组，其中 `arr[i, j]` 等于第 $(i, j)$ 个分片内所有元素的平均值。分别用 `jax.jit` 与 `shard_map` 实现，并做性能剖析对比耗时：编译器是否插入了额外通信？*提示：理论上应零通信，但 XLA 有时仍会多此一举插入通信。*
2. 编写一个 JAX 函数，对给定偏移量 `shift`，**在沿 `X` 轴的每个分片内部**计算 `roll(x, shift, axis=0) - x`。此处直接用 `shard_map` 实现即可（不必在 `jax.jit` 里硬拗）。

{% details 点击展开解答 %}

**第 1 小题**：注意在全局视角下用 `jax.jit` 表达局部均值，不得不先写一段相当别扭的 4D `reshape` 对齐物理分片维度；而 `shard_map` 只需一行 `lambda x: x.mean(keepdims=True)`。

```py
import numpy as np

import jax
import jax.numpy as jnp

Auto = jax.sharding.AxisType.Auto

mesh = jax.make_mesh((4, 2), ('X','Y'), (Auto, Auto))

average_shmap = jax.shard_map(
    lambda x: x.mean(keepdims=True),
    mesh=mesh,
    in_specs=jax.P('X','Y'), out_specs=jax.P('X','Y')
)

def average(x):
  X, Y = mesh.axis_sizes
  return x.reshape(X, x.shape[0] // X, Y, x.shape[1] // Y).mean(axis=(1, 3))

average_jit = jax.jit(average, out_shardings=jax.NamedSharding(mesh, jax.P('X','Y')))

x = jnp.arange(8 * 64 * 8, dtype=jnp.float32).reshape(8 * 64, 8)
x = jax.device_put(x, jax.NamedSharding(mesh, jax.P('X','Y')))

y1 = average_shmap(x)
y2 = average_jit(x)

np.testing.assert_array_equal(y1, y2)
```

**第 2 小题**：题目只要求 `shard_map` 版本，下面同时附上 `jax.jit` 写法以作直观对比：

```py
import numpy as np

import jax
import jax.numpy as jnp

import functools

Auto = jax.sharding.AxisType.Auto

mesh = jax.make_mesh((4, 2), ('X','Y'), (Auto, Auto))

def shift_shmap(x, shift: int):
  shmapped = jax.shard_map(
      lambda x: jnp.roll(x, shift, axis=0) - x,
      mesh=mesh,
      in_specs=jax.P('X','Y'), out_specs=jax.P('X','Y')
  )
  return shmapped(x)

@functools.partial(jax.jit, static_argnames=['shift'], out_shardings=jax.NamedSharding(mesh, jax.P('X','Y')))
def shift_jit(x, shift: int):
  X, Y = mesh.axis_sizes
  reshaped = x.reshape(X, x.shape[0] // X, -1)
  return (jnp.roll(reshaped, shift, axis=1) - reshaped).reshape(x.shape[0], x.shape[1])

x = jnp.arange(8 * 64 * 8, dtype=jnp.float32).reshape(8 * 64, 8)
x = jax.device_put(x, jax.NamedSharding(mesh, jax.P('X','Y')))

y1 = shift_shmap(x, 5)
y2 = shift_jit(x, 5)

np.testing.assert_array_equal(y1, y2)
```

{% enddetails %}

---

### 问题 2：从零搭建分布式混合专家（MoE）算子

设专家权重张量 $W$ 为 `float32[E_X, D, F]`（共 $E$ 个专家，沿 `X` 轴专家并行），输入激活 $A$ 为 `float32[S_X, D]`，路由分配数组 $B$ 为 `int32[S_X]`，其中 $B[i] \in [0, E)$ 指示第 $i$ 个 token 应交由哪个专家处理。目标是高效计算：

$$\text{Out}[i] = A[i] \,@\, W[B[i]]$$

1. **单设备基线**：先忽略分片、缩小张量尺寸，编写单设备本地实现。*要求：绝不能物化形状为 `[S, D, F]` 的中间张量！提示：可行方案包括——① 遍历各专家，对全量 $A$ 乘 `W[e]` 再乘以二值掩码（最简单但浪费算力）；② 将 token 按目标专家排序后放入形状为 `[E, S, D]` 的填充缓冲区再做批量矩阵乘并屏蔽填充（思考：为什么第二维长度最坏情况下必须取 $S$？）；③ 排序后直接调用 `jax.lax.ragged_dot`，彻底消除填充开销。*
2. **观察 `jax.jit` 的默认通信**：直接对第 1 步实现套上 `jax.jit` 并做性能剖析，观察编译器插入了哪些通信以及耗时如何。
3. **改用 `shard_map` 显式通信**：上面大概率会发现编译器对激活执行了全量 $\mathbf{AllGather}_X([S_X, D])$——既吃通信带宽又容易撑爆单卡 HBM。请用 `shard_map` 分两版重构：
   - **第一版**：先用 `jax.lax.all_gather` 搭配第 1 步的重排逻辑跑通；
   - **第二版**：彻底避免物化 `[E, S, D]`，在 `jax.lax.while_loop` 中配合 `jax.lax.all_to_all` 按不规则分块（ragged chunking）流式完成计算，既不攒全量激活也不浪费填充算力。对比实测加速比。
4. **扩展到 Top-$k$ 路由**：现实 MoE 通常将每个 token 同时路由至 $k$ 个专家并加权/算术平均，此时 $B$ 形状变为 `int32[S_X, k]`。重构代码以支持该场景。

{% details 点击展开（部分）解答 %}

**第 1 小题**：最直接的“遍历专家 + 掩码屏蔽”参考实现（不对 token 排序）：

```py
def moe_local(W: jnp.ndarray, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
    S, _ = A.shape
    E, _, F = W.shape

    def expert_forward(carry, e):
        output = carry  # [S, F]
        mask = (B == e)[:, None]  # [S, 1]
        expert_result = A @ W[e]  # [S, F] - 当前专家对全部 token 执行变换
        output = output + expert_result * mask  # 仅保留分配给当前专家的 token 结果
        return output, None

    output = jnp.zeros((S, F))
    output, _ = jax.lax.scan(expert_forward, output, jnp.arange(E))

    return output
```

> **性能诊断**：上述写法每个专家都把全部 $S$ 个 token 乘了一遍，有效算力利用率仅 $1/E$。生产级做法是先按 `B` 对 token 排序，统计每个专家分得的 token 计数，再调用 **`jax.lax.ragged_dot`** ——既避免了最坏情况（所有 token 涌入同一专家）导致的 `[E, S, D]` 静态填充缓冲区，又实现了零冗余 FLOPs。

**第 3 小题**：分块流式 `all_to_all` 的核心伪代码思路（欢迎补充完整可运行实现）：

```py
chunk_size = 128
def matmul(W, x, B):
  i = 0
  outs = []
  x = # 根据路由分配 B 对 x 进行排序
  while (chunk := x[i:i+chunk_size]).any():
     chunk = all_to_all(chunk)
     outs.append(matmul_local(W, chunk))
     i += chunk_size
  return concat(outs)
```

核心思路是按固定 `chunk_size` 迭代切片：对每个分块执行局部排序并通过 `all_to_all` 路由到对应专家所在设备，随后仅在本地完成有效专家矩阵乘，最后拼接回输出。

{% enddetails %}

---

### 问题 3：构建端到端 Overlap 的 Transformer MLP 模块

把正文中的 AllGather Collective Matmul 推广到完整的 Transformer 前馈网络（FFN）：

1. **热身：AllReduce 集合矩阵乘法** — 计算 $A[B_X, D_Y] \times_D W[D_Y, F] \to \text{Out}[B_X, F]$（输出沿 `X` 分片、沿 `Y` 复制）。对比“本地 Matmul + AllReduce”的朴素版本，尝试沿输出维 $F$ 分块（tile）并结合 `jax.lax.psum` 实现通信与计算重叠。*注：受限于 XLA 对此类模式的调度行为，实际速度未必优于基线，建议以 XProf 实测为准。*
2. **核心：ReduceScatter 集合矩阵乘法** — 对应 Transformer 下投影（down-projection）矩阵：

   $$\text{Tmp}[B_X, F_Y] \times_F W_2[F_Y, D] \longrightarrow \text{Out}[B_X, D_Y]$$

   用 `shard_map` 实现重叠版本，确保只传输理论最小数据量。*提示：每轮计算目标芯片对应的 $D$ 分块，并在累加的同时沿环 `ppermute` 传递中间部分和。*
3. **端到端拼接** — 将正文的 AllGather 集合矩阵乘法与第 2 小题的 ReduceScatter 集合矩阵乘法串联，构建完整且通信-计算重叠的 Transformer 块：

   $$\text{In}[B_X, D_Y] \times_D W_{\text{in}}[D, F_Y] \times_F W_{\text{out}}[F_Y, D] \longrightarrow \text{Out}[B_X, D_Y]$$

   注意此处依然不能预合并权重<d-footnote>与前文一样，由于此处省略了中间的非线性激活函数，我们并不能先合并计算 $W_{in} \cdot W_{out}$。</d-footnote>。与纯 `jax.jit` 基线相比，端到端提速了多少？

---

### 问题 4：升级为双向环（Bidirectional Ring）集合矩阵乘法

前面实现的所有集合矩阵乘法均采用**单向环（unidirectional）**：数据只沿环的单一方向置换，仅用掉了 TPU 2D/3D Torus ICI 链路一半的双向带宽（回顾[第 2 部分 TPU 互联拓扑](../tpus/)）。请改写集合 AllReduce 矩阵乘法与集合 ReduceScatter 矩阵乘法，将数据拆分为两半沿正反两个方向同时置换，实测还能再提速多少？

---

### 第 10 部分到此结束

全书的核心理论与工程代码已全部贯通！点击前往 **[第 11 部分：总结与延伸阅读](../conclusion/)**，复盘全书心法并获取精选进阶论文书单。
