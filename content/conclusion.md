---
layout: distill
title: "总结与延伸阅读（Conclusions and Further Reading）"
# permalink: /main/
description: "感谢你一路读到这里！在本章中，我们向全书的贡献者致谢，并整理了一份精选延伸阅读书单，供你进一步深入学习。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 11

previous_section_url: "../jax-stuff"
previous_section_name: "第 10 部分：用 JAX 编程 TPU"

next_section_url: "../gpus"
next_section_name: "第 12 部分：理解 GPU"

giscus_comments: true
giscus_discussion: 13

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
  - name: Reiner Pope<sup>*</sup>
    url: https://x.com/reinerpope

# Add a table of contents to your post.
#   - make sure that TOC names match the actual section names
#     for hyperlinks within the post to work correctly.
#   - please use this format rather than manually creating a markdown table of contents.
toc:
  - name: "致谢"
  - name: "延伸阅读"
  - name: "反馈与建议"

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
  .algorithm {
    padding: 10px;
    margin-top: 5px;
    margin-bottom: 5px;
    border-style: dashed;
    background-color: #fffaf2;
  }

  .algorithm li {
    margin-bottom: 0px;
  }
---

> **本章导读**：恭喜你走完全书从屋顶线（Roofline）分析、TPU 架构、分片矩阵乘法、分布式训练与推理，一直到性能剖析与 JAX 实战的完整旅程！本章汇集了 Google DeepMind 作者团队对各位贡献者的致谢、一份涵盖 TPU/GPU 体系结构、CUDA/Pallas 内核优化、集合通信与大规模工程实践的高质量延伸阅读清单，以及向原书团队反馈建议的渠道。别忘了在最后继续阅读关于 NVIDIA GPU 的[第 12 部分](../gpus)！

**感谢你读完全书，也祝贺你一路坚持到了终点！** 在正式收官之前，我们想先致以几句感谢：

## 致谢

这份文档凝聚了 Google DeepMind 许多同仁的巨大心血，我们在此向他们致以简短而诚挚的谢意！

- James Bradbury、Reiner Pope、Noam Shazeer 和 Blake Hechtman 最初推导出了本书中的许多核心思想，是最早从系统视角洞察 Transformer 的先驱。
- Sholto Douglas 撰写了这份文档的初稿并正式发起了该项目；本书整体的叙事脉络，归功于他的地方比任何人都多。
- Jacob Austin 主导了将初稿从零散笔记打磨成一部更加完善、系统之作的全部工作。他承担了大量的编辑、排版与发布事务，并协调了其他作者的贡献。
- 书中的绝大多数插图与动画由 Anselm Levskaya 和 Charlie Chen 制作完成。
- Charlie Chen 撰写了推理章节，并绘制了许多推理相关的配图。
- Roy Frostig 在出版发布、编辑润色以及一路走来的诸多环节中提供了大力协助。

我们还要感谢在整个过程中给出关键反馈的众多同仁，特别是 Zak Stone、Nikhil Sethi、Caitlin Stanton、Alek Dimitriev、Sridhar Lakshmanamurthy、Albert Magyar、Diwakar Gupta、Jeff Dean、Corry Wang、Matt Johnson、Peter Hawkins 以及其他许许多多的伙伴。同时感谢 Ruiqi Gao 在 HTML 排版格式方面提供的帮助。

**衷心感谢以上每一位！**

<p class="announce">在离开之前，你或许还会喜欢阅读全新推出的关于 NVIDIA GPU 的<a href="../gpus">第 12 部分</a>！</p>

## 延伸阅读 {#further-reading}

这一领域还有许多精彩的相关资料，推荐你进一步阅读以下内容：

- [**TPU Deep Dive**](https://henryhmko.github.io/posts/tpu/tpu.html)：一篇与本书一脉相承、深入剖析 TPU 体系结构的精彩文章。
- [**Domain specific architectures for AI inference**](https://fleetwood.dev/posts/domain-specific-architectures)：同样秉承本书精神，对 AI 推理专用硬件架构与模型展开深度解析的文章。
- [**A Domain-Specific Supercomputer for Training Deep Neural Networks**](https://dl.acm.org/doi/pdf/10.1145/3360307)：最早的经典 TPU 论文之一，包含大量本书未曾涵盖的 Google TPU 项目精彩细节。
- [**Making Deep Learning Go Brrrr From First Principles**](https://horace.io/brrr_intro.html)：一篇更侧重于 GPU 和 PyTorch 的教程，从第一性原理讲解大语言模型（LLM）的屋顶线（Roofline）分析与性能工程。
- [**Writing TPU Kernels with Pallas**](https://jax.readthedocs.io/en/latest/pallas/tpu/details.html)：如今，TPU 编程越来越多地涉及使用 Pallas 编写自定义内核（Kernel）。这一系列文档详细介绍了内核的编写方法，以及许多本书未提及的底层 TPU 硬件细节。
- [**How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog**](https://siboehm.com/articles/22/CUDA-MMM)：虽然面向的是 GPU 和 CUDA，但这仍是一篇极为出色的博客，完整记录了如何一步步优化 CUDA 矩阵乘法（Matmul）内核直至逼近 cuBLAS 性能的过程。它也是深入理解 TPU 与 GPU 差异的绝佳读物。
- [**Distributed arrays and automatic parallelization**](https://jax.readthedocs.io/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html)：一份非常清晰的 JAX 并行化 API 指南，非常适合用来动手实践我们在本书中讨论过的各种并行思想。
- [**Rafi Witten's High Performance LLMs 2024 Class**](https://github.com/rwitten/HighPerfLLMs2024)：我们的前同事 Rafi 开设了一门精彩的 TPU 性能工程课程，全部幻灯片都已开源在 GitHub 上，其中不少专题比本书讲得更加深入。
- [**&#91;2211.05102&#93; Efficiently Scaling Transformer Inference**](https://arxiv.org/abs/2211.05102)：一篇详尽阐述 Transformer 推理数学原理的经典论文，也是本书许多内容的灵感来源。
- [**Huggingface Ultra-Scale Playbook**](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：堪称本书的“GPU 姊妹篇”，更深入地探讨了 PyTorch 在训练阶段如何实现各类并行技术与显存节省（Memory-Saving）技巧。
- [**Transformer Inference Arithmetic**](https://kipp.ly/transformer-inference-arithmetic/)：一篇与本书核心思路高度契合的博客，配有非常精美的图解，系统梳理了 Transformer 推理的算术开销。
- [**Stanford CS336 Slides and Videos**](https://stanford-cs336.github.io/spring2025/index.html#coursework)：斯坦福大学一门极佳的课程，涵盖了 LLM 训练与推理服务（Serving）的众多细节，并配有非常实用的编程作业——其中 Assignment 1 和 Assignment 2 与本书尤为相关。
- [**Stas Bekman's ML Engineering Handbook**](https://github.com/stas00/ml-engineering)：一本高度务实的机器学习基础设施（ML Infrastructure）工程手册，涵盖了不少本书未涉及的实战主题，例如如何与云服务商谈判、大规模集群管理，以及 GPU 吞吐量的实测数据。
- [**ezyang's blog**](https://blog.ezyang.com/2026/01/computing-sharding-with-einsum/)：一位 PyTorch 核心负责人撰写的博客，涵盖分片（Sharding）与 PyTorch 的方方面面，其中包括[PyTorch 内部原理指南（guide to PyTorch internals）](https://blog.ezyang.com/2019/05/pytorch-internals/)以及一篇关于[分片矩阵乘法的深度解析（writeup of sharded matrix multiplication）](https://blog.ezyang.com/2026/01/computing-sharding-with-einsum/)，此外还有许多其他干货好文。
- [**The Anatomy of Collective Communication**](https://www.aleksagordic.com/blog/collective-operations)：一篇与本书风格一脉相承的佳作，细致剖析了 GPU 和 TPU 上的集合通信（Collective Communication），在多维（N-D）集合通信与 GPU 集合通信方面比本书讲解得更加透彻。

这一领域仍有广阔的空间等待更全面、系统的写作来填补，我们希望本书能激发更多优秀作品的诞生！同时，我们也坚信这是一个极具价值的研究与学习方向——在许多情况下，即便手头没有大量硬件加速器，你依然能够深入开展相关的探索与研究。

## 反馈与建议

欢迎留下你的评论或问题，帮助我们进一步完善本书。你可以通过邮箱 `jacobaustin123 [at] gmail [dot] com` 联系通讯作者 Jacob Austin，或者直接[在 GitHub 上](https://github.com/jax-ml/scaling-book)提交 Issue、Pull Request 或发起 Discussion 来提出修改建议。
