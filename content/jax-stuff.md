---
layout: distill
title: "用 JAX 编程 TPU（Programming TPUs in JAX）"
# permalink: /main/
description: "如何高效地使用 JAX 为 TPU 编写程序！本节大部分内容取材自<a href='https://jax.readthedocs.io/en/latest/jep/14273-shard-map.html'>这篇文档</a>。你可以在 <a href='https://colab.sandbox.google.com/'>Google Colab</a> 上使用免费的 TPU 运行本节中的代码示例。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 10

previous_section_url: "../profiling"
previous_section_name: "第 9 部分：性能剖析"

next_section_url: ../conclusion
next_section_name: "第 11 部分：总结与延伸阅读"

giscus_comments: true
giscus_discussion: 12

authors:
  - name: Jacob Austin
    url: "https://www.jacobaustin.org/"
    affiliations:
      name: Google DeepMind
  - name: Sholto Douglas
    url: "https://x.com/_sholtodouglas"
  - name: Roy Frostig
    url: "https://cs.stanford.edu/~rfrostig/"
  - name: Anselm Levskaya
    url: "https://anselmlevskaya.com/"
  - name: Charlie Chen
    url: "https://x.com/charliexychen"
  - name: Sharad Vikram
    url: "https://sharadvikram.com/"
  - name: Federico Lebron
    url: "https://fedelebron.com/"
  - name: Peter Choy
    url: "https://x.com/pchoy95"
  - name: Vinay Ramasesh
    url: "https://x.com/vinayramasesh"
  - name: Albert Webson
    url: "https://representation.ai/"
  - name: Yash Katariya
    url: "https://x.com/yashk2810"
  - name: Reiner Pope<sup>*</sup>
    url: https://x.com/reinerpope

# Add a table of contents to your post.
#   - make sure that TOC names match the actual section names
#     for hyperlinks within the post to work correctly.
#   - please use this format rather than manually creating a markdown table of contents.
toc:
  - name: "JAX 中的并行机制是如何工作的？"
  - subsections:
    - name: "自动分片模式（Auto sharding mode）"
    - name: "显式分片模式（Explicit sharding mode）"
    - name: "基于 shard_map 的手动分片模式（Manual sharding mode）"
  - name: "实战练习题"

# Below is an example of injecting additional post-specific styles.
# This is used in the 'Layouts' section of this post.
# If you use this post as a template, delete this _styles block.
_styles: >
  .fake-img {
    background: #bbb;
    border: 1px solid rgba(0, 0, 0, 0.1);
    box-shadow: 0 0px 4px rgba(0, 0, 0, 0.1);
    margin-bottom: 12px;
  }
  .fake-img p {
    font-family: monospace;
    color: white;
    text-align: left;
    margin: 12px 0;
    text-align: center;
    font-size: 16px;
  }
---

> **本章导读**：前面各章从屋顶线与通信原语的角度建立了分布式计算的理论框架，本章则把这些理论真正落到 **JAX 工程代码**上。你将系统掌握 JAX 多设备并行的三大范式——**自动分片（Auto）**、**显式分片（Explicit）**与**手动分片（`shard_map`）**，理解 `Mesh`、`NamedSharding` 与 `PartitionSpec` 如何将逻辑张量映射到物理芯片网格，并通过一个完整的**集合矩阵乘法（Collective Matmul）**实战案例，亲眼看到手写通信与计算重叠（overlap）如何把原本阻塞的 AllGather 彻底隐藏、大幅逼近无分片基线性能。

## JAX 中的并行机制是如何工作的？

在多设备编程（multi-device programming）方面，JAX 支持三种主流理念（schools of thought）：

1. **交给编译器接管（Compiler, take the wheel!）**：让 XLA 编译器自动切分数组，并自行决定需要插入哪些通信原语来完成给定程序的计算。这样一来，你只需编写单设备程序，无需修改任何代码就能自动扩展到成千上万颗芯片上运行。
2. **交给 JAX 接管（JAX, take the wheel!）**：自动并行固然省心，但编译器偶尔也会做出令人费解的决策。显式分片（Explicit sharding）允许你像平常一样写单设备风格的代码，但将分片传播（sharding propagation）交给 JAX 而非编译器来处理。这意味着一旦出现语义不明确的地方，JAX 可以直接向你提问，请你明确意图。
3. **别替我做主，让我自己写清楚（Just let me write what I mean, dammit!）**：编译器虽然好用，但有时还是会做错事，插入你并不想要的通信。很多时候，我们希望精确且显式地控制到底要运行哪些通信操作。

| 模式（Mode） | 视角（View） | 显式分片（Explicit sharding） | 显式集合通信（Explicit Collectives） |
|:---:|:---:|:---:|:---:|
| Auto（自动） | 全局（Global） | ❌ | ❌ |
| Explicit（显式） | 全局（Global） | ✅ | ❌ |
| Manual（手动） | 单设备局部（Per-device） | ✅ | ✅ |

与此对应，JAX 为这三种模式分别提供了专属的 API：

1. 搭配 `Auto` 网格轴（mesh axes）的 `jax.jit`：你可以直接把任意现有的 JAX 函数拿来，喂入分片后的输入张量。随后 JAX 会调用 XLA 的 [Shardy](https://openxla.org/shardy) 编译器自动完成程序并行化。XLA 会在需要时自动为你插入通信原语（AllGather、ReduceScatter、AllReduce 等）以支持各项算子。尽管并非十全十美，但在不改代码的前提下把程序扩展到任意数量的芯片上，它的表现通常已经相当不错。
2. 搭配 `Explicit` 网格轴的 `jax.jit`：形式上与第（1）种非常相似，但分片传播由 JAX 本身而非 XLA 负责。这意味着数组的分片方式实际上成为了 JAX 类型系统的一部分；每当检测到存在歧义的通信时，JAX 会直接报错，交由用户来消解歧义。
3. `jax.shard_map`：更偏底层的手动并行接口。你会获得程序的单设备局部视角（device-local view），并且必须显式写出你需要的每一项通信操作。手里有一个分片数组，想在每台设备上拿到完整副本？手动加一个 `jax.lax.all_gather`。想把数组在所有设备上求和？手动加一个 `jax.lax.psum`（即 AllReduce）。这种写法门槛更高，但几乎不会出现“编译器自作聪明干了你不想要的事”的情况。

<h3 id="auto-sharding-mode">自动分片模式（Auto sharding mode）</h3>

`jax.jit` 在 JAX 内部承担着双重角色。顾名思义，它负责将 Python 函数“即时（just-in-time）”编译为底层字节码（经由 XLA/HLO/LLO）以获得极高的执行速度。而一旦输入张量是分片的，或者用户显式指定了 `in_sharding` 或 `out_sharding`，它还会触发 XLA 将计算分布到多台设备上，并在必要时自动插入通信。例如，下面展示了如何用 `jax.jit` 编写一个分片矩阵乘法（sharded matmul）：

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

无论你传入怎样的分片配置，这段代码都会自动将计算划分到各个设备上运行。**那么在硬件层面究竟发生了什么？**

1. 首先，我们创建了分布在多台设备上的分片张量 `In` 和 `W`<d-footnote>请注意我们创建它们的方式：在数组创建函数中传入 `device` 参数只是创建特定分片数组的方法之一。另一种方法是先正常用 `jnp.array(....)` 创建数组，再调用类似 `jax.device_put(..., jax.P('X', 'Y'))` 的接口。还有一种方式是写一个专门生成所需数组的函数，然后配合你期望的 `out_shardings` 对该函数做 `jit` 编译。</d-footnote>。`W` 沿收缩维（contracting dimension）做了 2 路分片，而 `In` 做了 8 路分片：沿输入批次维切分 4 路、沿收缩维切分 2 路。用我们熟悉的分片记号表示，即 W[D<sub>Y</sub>, F] 与 In[B<sub>X</sub>, D<sub>Y</sub>]，本质上是一种模型并行与数据并行的组合。
2. 如果这段代码运行在单台设备上，`matmul_square` 只需对输入逐元素平方再做一次普通的矩阵乘法。但由于我们将 `out_shardings` 指定为 `P('X', None)`，输出张量需要沿批次维分片、沿模型维复制（replicated），因此在计算末尾就必须执行一次 AllReduce。

使用前几章的记号，底层执行流程大致如下：

1. Out[B<sub>X</sub>, F] { U<sub>Y</sub> } = In[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D<sub>Y</sub>, F]
2. Out[B<sub>X</sub>, F] = **AllReduce**(Out[B<sub>X</sub>, F] { U<sub>Y</sub> })

<div class="interactive-widget" data-widget="jax-sharding"></div>

`jax.jit` 会自动为我们补全这些步骤！我们甚至可以通过 `jit_matmul.as_text()` 打印出底层 HLO，看到如下指令（大幅精简后）：

```py
# 这个 fusion 算子就是对分片后的输入与权重矩阵执行的实际矩阵乘法
%fusion = bf16[2,8192]{1,0:T(4,128)(2,1)S(1)} fusion(bf16[2,1024]{1,0:T(4,128)(2,1)} %param, bf16[8192,1024]{1,0:T(8,128)(2,1)S(1)} %copy-done)

# 跨设备规约部分和（partially summed）结果
ROOT %AllReduce = bf16[2,8192]{1,0:T(4,128)(2,1)} AllReduce(bf16[2,8192]{1,0:T(4,128)(2,1)S(1)} %fusion)
```

上面清晰地展示了矩阵乘法（即 `%fusion`）以及随后的 `AllReduce`。请特别留意这里的张量形状：`bf16[2, 1024]` 是激活张量的单设备局部视图，因为 `batch_size=8` 被切分到了 4 台设备上，而 `d_model=2048` 同样被切分为了 2 路。

**这简直像魔法一样！** 无论你的程序有多复杂，[Shardy](https://openxla.org/shardy) 和 `jit` 都会尝试为所有中间激活张量推导合适的分片策略，并在需要的地方自动插入通信。话虽如此，Shardy 也有局限性，它偶尔也会犯错。有时你在查看性能剖析报告（profile）时会突然发现不对劲：一个本不该存在的巨型 AllGather 居然占掉了 80% 的运行时间。遇到这种情况时，我们可以通过 `jax.lax.with_sharding_constraint` 显式标注中间张量的分片方式，来尝试“纠正”编译器。例如，在下面这个包含两次矩阵乘法的函数中，我可以强行要求中间激活沿 `Y` 维分片（尽管这未必是个好主意）：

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

在自动分片的世界里，大约 60% 的 JAX 并行编程工作都是通过 `jax.lax.with_sharding_constraint` 来引导中间张量的分片。然而，“挠编译器痒痒（compiler tickling）”向来不是一种令人愉快的编程体验——哪怕你给每一个中间变量都加了标注，也依然无法百分百确定最终编译结果是否合你心意。那么反过来想想：如果让 JAX 自己来掌控并执行分片传播，会怎样呢？

<h3 id="explicit-sharding-mode">显式分片模式（Explicit sharding mode）</h3>

显式分片（Explicit sharding，也称“类型中的分片”，sharding in types）在写法上与自动分片非常相似，但分片传播发生在 JAX 层级！每一个 JAX 算子都有一套明确的分片规则，根据输入参数的分片推导出输出结果的唯一分片。你可以随时用 `jax.typeof` 检查推导出的分片类型：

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

如你所见，JAX 将输入 `x` 的分片直接传播到了输出 `out`，并且在追踪期（trace-time）即可通过 `jax.typeof` 检查。对大多数算子而言，这些规则简单直观，因为只存在唯一合理的选择（例如逐元素算子会保持原有分片不变）。但对某些算子来说，结果该如何分片是存在歧义的——此时 JAX 会在追踪阶段直接抛出错误，要求程序员显式传入 `out_sharding` 参数（例如 `jnp.einsum`、`jnp.reshape` 等）。让我们看一个产生分片冲突的例子：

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

这段代码会抛出如下错误信息：

```
Contracting dimensions are sharded and it is ambiguous how the output should be sharded.
Please specify the output sharding via the `out_sharding` parameter.
Got lhs_contracting_spec=('Y',) and rhs_contracting_spec=('Y',)
```

这非常棒！因为这里 `einsum` 的输出该如何分片确实存在两种合理解释，输出分片既可以是：
* `P('X', 'Y')`，这会触发一次 ReduceScatter；也可以是
* `P('X', None)`，这会触发一次 AllReduce。

与 Auto 模式不同，Explicit 模式在检测到存在歧义的通信时会主动报错，要求用户明确做出选择。因此在这里你可以这样写：

```py
@jax.jit
def matmul_square(In, W):
  return jnp.einsum('bd,df->bf', jnp.square(In), W, out_sharding=jax.P('X', 'Y'))

out = matmul_square(In, W)
print(jax.typeof(out))  # bfloat16[8@X,8192@Y]
```

Auto 模式与 Explicit 模式还可以通过 `jax.sharding.auto_axes` 和 `jax.sharding.explicit_axes` 这两个 API 灵活组合使用。想了解更多细节，强烈推荐阅读[这篇官方文档](https://docs.jax.dev/en/latest/notebooks/explicit-sharding.html)。

<h3 id="manual-sharding-mode-via-shard-map">基于 shard_map 的手动分片模式（Manual sharding mode）</h3>

如果说 Shardy 是“交给编译器接管”的模式，那么 JAX 的 [`shard_map`](https://jax.readthedocs.io/en/latest/jep/14273-shard-map.html) 则是把控制权完完全全交到你手里。你依然像在 `jax.jit` 中那样指定输入的分片方式，但函数体内的所有通信都需要你亲手编写。`jax.jit` 提供的是跨设备的全局视角（global view），而 `shard_map` 提供的是单设备的局部视角（local per-device view）。

先看下面这个例子，试着推演一下这个函数究竟做了什么：<d-footnote>如果你想在 Colab 中通过模拟网格亲手跑一遍这段代码，可以在单元格里先执行 `import jax; jax.config.update('jax_num_cpu_devices', 8)`。</d-footnote>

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

**这段代码干了什么？** `slice_and_average` 会在每颗 TPU 上独立运行，各自只拿到数组的 1/8，接着从这 1/8 中切出前 4 个元素，并在整个网格上求平均。换句话说，我们实际上计算的是 `mean(x[:4], x[64:68], x[128:132], …)`。这非常酷——因为如果不借助局部视角，这种操作在普通 JAX 里其实并不好直接表达。

**为什么要用 `shard_map` 而不是 `jax.jit`？** 如果使用 `jax.jit`，`slice_and_average` 看到的是全局数组（完整的 `[512,]`）。我们必须先想办法切出这种非均匀的跨分片子集，然后再求平均，同时祈祷 XLA 能正确理解我们的意图——但 XLA 很可能插入错误的通信，或者直接犯糊涂。而在 `shard_map` 中，我们直接站在单设备局部视角下编程，只写出真正需要的那一次通信。

**示例【集合矩阵乘法（Collective Matmul）】：** 让我们来看一个更贴近实战的例子。假设我们要实现模型并行，其中输入激活初始时已经按模型维分片，即要计算 A[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D, F<sub>Y</sub>] -> Out[B<sub>X</sub>, F<sub>Y</sub>]。最朴素的做法是先对 A 做一次 AllGather，再执行本地矩阵乘法：

1. A[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(A[B<sub>X</sub>, D<sub>Y</sub>])
2. Out[B<sub>X</sub>, F<sub>Y</sub>] = A[B<sub>X</sub>, D] \*<sub>D</sub> W[D, F<sub>Y</sub>]

遗憾的是，这种写法性能欠佳，因为它无法让通信与计算重叠（overlap）。要实现通信与计算重叠，可以采用 [Wang et al. 2023](https://dl.acm.org/doi/pdf/10.1145/3567955.3567959) 中提出的“集合矩阵乘法（collective matmul）”。其核心算法非常简单：

* 对沿 Y 轴的每一个分片循环执行：将本地持有的 A 分块与对应的 W 分块相乘，得到形状为 `[B / X, F / Y]` 的部分结果；与此同时，沿着环置换（permute）A，把下一个分块传到本地，继续做矩阵乘法并累加结果。

用 `jax.shard_map` 实现这一算法非常轻松：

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

这段代码相当精巧！实测基准性能（benchmark）后你会发现，它不仅优雅，而且快得多！[这张图](https://imgur.com/a/e9I6SrM)是默认 `jit` 矩阵乘法的性能剖析（profile），总耗时 311us，开头有一段巨大的阻塞式 AllGather：

{% include figure.liquid path="assets/img/not-overlapped.png" class="img-fluid" %}

而[这张图](https://imgur.com/a/21iy0Sv)则是上面手写版本的剖析结果，总耗时降至 244us。可以看到，剖析图里已经看不到那个阻塞的 AllGather 了——几乎全都是有效计算！我们的 FLOPs 利用率也随之大幅提高。

{% include figure.liquid path="assets/img/overlapped.png" class="img-fluid" %}

同样值得一提的是，在收缩维不做任何分片的情况下，纯矩阵乘法耗时为 [224us](https://imgur.com/a/i3gNKfq)，也就是说我们的集合矩阵乘法已经极其接近无分片的理论基线了。这正是为了榨干 TPU 利用率而经常需要开展的一类典型性能工程优化。想看更多 `shard_map` 的实战案例，强烈推荐阅读[这篇教程](https://jax.readthedocs.io/en/latest/notebooks/shard_map.html#example-1-all-gather-on-one-side)。

下面准备了几道非常实用的实战练习题，不妨亲自动手用 `jax.jit` 或 `shard_map` 写一写！

## 实战练习题

这里挑选了一些与 JAX 并行编程相关的练习题（之后还会陆续补充）。完成这些练习需要一定数量的 TPU。由于 Colab 已不再免费提供 TPU v2-8 切片，建议使用 [Kaggle](https://www.kaggle.com/)（目前依然免费提供）或申请一个 8 核 GCP TPU 切片。<d-footnote>如果你只是想在虚拟问题上模拟多设备网格，也可以在 CPU 上用 `import jax; jax.config.update('jax_num_cpu_devices', 8)` 虚拟出 8 个设备（需要 jax >= 0.4.27 左右），不过这无法反映真实的硬件性能。</d-footnote> 从这里开始，我们假设你手头有 N 台可用设备。

**问题 1：** 设 **A** 是一个形状为 float32[S<sub>X</sub>, D<sub>Y</sub>] 的激活张量，满足 `X * Y = N`。请完成以下两项任务：

1. 在 JAX 中编写一个函数，计算每个 `(X, Y)` 分片内部的平均值，即返回一个形状为 `[X, Y]` 的数组，其中 `arr[i, j]` 等于第 `(i, j)` 个分片内所有元素的平均值。请分别用 `jax.jit` 和 `shard_map` 实现，并对两种方案做性能剖析、比较耗时。编译器是否插入了额外通信？*提示：理论上不应有任何通信，但 XLA 有时仍会多此一举地插入通信。*

2. 在 JAX 中编写一个函数，对给定的偏移量 `shift`，**在沿 X 轴的每个分片内部**计算 `roll(x, shift, axis=0) - x`。我还没“残忍”到让你用 `jax.jit` 硬写这个，直接用 `shard_map` 实现即可。

{% details 点击查看解答 %}

**第 1 小题：** 以下是第 1 小题的参考解答。注意为了用 `jax.jit` 实现局部均值，我们不得不写一串相当别扭的 `reshape`。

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

**第 2 小题：** 以下是第 2 小题的类似参考解答。题目只要求写 `shard_map` 版本，但这里也一并附上了 `jax.jit` 版本供你对照。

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

**问题 2：** 接下来让我们一起搭建一个基础的混合专家（Mixture of Experts，MoE）模型。设 **W**: float32[E<sub>X</sub>, D, F] 为一组共 E 个“专家”权重矩阵。设 **A**: float32[S<sub>X</sub>, D] 为输入激活，**B**: int32[S<sub>X</sub>] 为“路由分配（routing assignments）”数组，其中 `B[i]` 是一个取值范围在 `[0, E)` 的整数，指示第 `i` 个 token 应交由哪一个专家矩阵处理。我们希望在 JAX 中编写一个函数，返回 `Out[i] = A[i] @ W[B[i]]`。

1. 首先完全忽略分片，把所有张量尺寸设小，确保单台设备就能装下，编写该函数的单设备本地实现。*请确保不要物化（materialize）形状为 `[S, D, F]` 的中间数组！提示：有几种可行做法。最简单的一种是遍历所有专家，将整个 **A** 与 `W[e]` 相乘，然后用掩码（mask）屏蔽掉未路由到专家 `e` 的 token。另一种方法是将 token 按目标专家排序并放入形状为 `[E, S, D]` 的填充缓冲区（padded buffer），再做一次批量矩阵乘法并屏蔽填充部分（思考一下：为什么第二维的大小必须是 S？）。而 `jax.lax.ragged_dot` 则可以直接实现无需填充的排序版本。*

2. 如果你直接对上述方法套上 `jax.jit`，会发生一些有趣的事情。请对其进行性能剖析，看看编译器决定插入了哪些通信操作？耗时多久？

3. 你在上面很快会发现一个严重问题：编译器大概率会把完整的激活 **A** 收集到本地，即执行 AllGather<sub>X</sub>([S<sub>X</sub>, D])。这不仅通信开销极高，而且在单台设备显存装不下完整激活时还会造成巨大的显存压力。请改用 `shard_map` 搭配显式通信重新实现该算子：

      1. 第一版可以先图省事，使用 `jax.lax.all_gather` 并沿用第 1 步的重排逻辑。

      2. 第二版请设法避免物化任何大小为 `[E, S, D]` 的数组，即尝试在 `jax.lax.while_loop` 内部配合 `jax.lax.all_to_all` 以不规则（ragged）分块方式完成计算。这样既能避免在本地物化全部激活，又能避免在填充（padding）上浪费算力。与最初的实现相比，这一版快了多少？

4. 现实中的大多数 MoE 模型会将每个 token 同时路由给多个（k 个）专家，再对结果取加权/算术平均。请重构上述代码以支持该场景，此时 **B** 的形状为 int32[S<sub>X</sub>, k]，记录每个 token 路由到的 k 个专家编号。

{% details 点击查看（部分）解答 %}

**第 1 小题：** 这里有很多种实现方式。下面是最简单的一种——直接遍历各个专家并用掩码过滤，完全不对 token 排序：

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

这种做法浪费了大量算力，因为每个专家都把所有 token 算了一遍。更高效的做法是先按专家编号对 token 排序，再调用 `jax.lax.ragged_dot`——它接收排序后的激活张量以及每个专家分配到的 token 数量，无需任何填充或掩码即可完成矩阵乘法。

**第 3 小题：** 这里仅勾勒一下伪代码思路（如果你写出了优雅的完整实现，欢迎补充贡献）：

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

其核心思想是按分块（chunk）遍历数组：对每个分块排序并执行一次 `all_to_all`，然后在本地完成对应专家的 FLOPs 计算。

{% enddetails %}

**问题 3：** 正文中的集合矩阵乘法示例与真实的大语言模型（LLM）高度相关。现在让我们对它加以改造，构建出完整的 Transformer 模块。

1. 作为热身练习，先实现一个 AllReduce 集合矩阵乘法，即 A[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D<sub>Y</sub>, F] -> Out[B<sub>X</sub>, F]。注意输出仅沿 X 轴分片，沿 Y 轴是复制的（replicated）。前文已经讨论过朴素算法——先做本地矩阵乘法再接一次 AllReduce。请尝试写出一个让通信与计算重叠的“集合”版本。*提示：沿输出维进行分块（tile），并可以直接使用 `jax.lax.psum`（即 AllReduce）。* *注意：受限于 XLA 对此类模式的处理方式，最终速度未必真的比基线更快。*

2. 与上述 AllReduce 集合矩阵乘法相对应的是 ReduceScatter 集合矩阵乘法，即 Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W2[F<sub>Y</sub>, D] -> Out[B<sub>X</sub>, D<sub>Y</sub>]。它对应 Transformer 中的下投影（down-projection）矩阵。请在 JAX 中实现一个通信与计算重叠的集合版本，并注意只传输必要的最小数据量。*提示：尝试在累加结果的同时对中间结果做环置换（permute）。*

3. 将正文中的 AllGather 集合矩阵乘法与第（2）问的 ReduceScatter 集合矩阵乘法拼接起来，构建一个端到端且通信与计算重叠的 Transformer 块：In[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D] -> Out[B<sub>X</sub>, D<sub>Y</sub>]。<d-footnote>与前文一样，由于此处省略了中间的非线性激活函数，我们并不能先合并计算 $W_{in} \cdot W_{out}$。</d-footnote> 与纯 `jax.jit` 实现相比，它快了多少？

**问题 4：** 上面实现的所有集合矩阵乘法都是单向的（unidirectional）：数据只沿着环的一个方向置换。请改写集合 AllReduce 矩阵乘法与集合 ReduceScatter 矩阵乘法，使其采用双向（bidirectional）通信。这样又能再提速多少？

### 第 10 部分到此结束。全书核心内容也基本告一段落！点击[这里](../conclusion)查看最终总结与延伸阅读。
