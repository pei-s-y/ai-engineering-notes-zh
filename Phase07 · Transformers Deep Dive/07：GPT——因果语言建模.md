# 07：GPT——因果语言建模

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases%2F07-transformers-deep-dive%2F07-gpt-causal-language-modeling) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/07-transformers-deep-dive/07-gpt-causal-language-modeling/docs/en.md)。原题：GPT — Causal Language Modeling。原文一句话导语：“BERT 两侧都看，GPT 只看过去。这个三角形掩码是现代 AI 中影响最深远的一行代码。”原文元信息：类型 Build；语言 Python（已核对仓库 `code/` 仅含 `main.py`）；前置第七阶段第 02 课（自注意力）、第 05 课（完整 Transformer）、第 06 课（BERT）；时长约 75 分钟。

## 零、初学者先读：只看过去，一个字一个字往下写

> 2026-11-06 整理的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。[第06课](<06：BERT——掩码语言建模.md>)的 BERT 双向看句、填中间的空；本课的 GPT 只能看左边、从左往右一次一个 token 地往外写——两课是同一副骨架的两种“注意力可见性”，对照着学最快。

### 0.1 先理解这一课在做什么

语言模型只回答一个问题：给定前 t−1 个 token，第 t 个 token 的概率分布是什么。用这个信号（下一词预测，next-token prediction）训练，就得到一个能一次一个 token 生成任意文本的模型。要在整条序列上端到端并行训练，你必须保证每个位置的预测只依赖更早的位置——否则模型会直接偷看答案。因果掩码（causal mask）就是干这个的：一个加在 softmax 之前注意力打分上的上三角 −∞ 矩阵。原课的说法很煽情但基本准确：这是现代 AI 里影响最深的一行代码。GPT-1（2018）到 GPT-5（2025）、Claude、Llama、Qwen、Mistral、DeepSeek、Kimi——全是解码器-only 的因果 Transformer，同一个核心循环；区别在数据质量、规模、架构微调和后训练（SFT、RLHF、DPO 及后继者）。

**“没有编码器”＝不需要理解？不——每出词必先理解前缀。** 解码器块里同样有自注意力＋FFN（第05课 2.2：把交叉注意力子层删掉就是 GPT），理解不是编码器的专利，是这些层算出来的；差别只在**能看见哪边**：BERT 双向看全句（第06课），GPT 只能回头看（因果掩码）。“直接出词”恰恰是反的：生成每个词都要跑一次完整前向——把已经写出的整段前缀重新喂进去，N 个块各自做掩码自注意力＋FFN，输出头给词表打分（0.3 第四步：P(mat)≈0.666）、采样、拼回输入、再来一遍。理解不只“有”，而是**每出一词都从头重算一遍**——这正是 2.3 的自回归税。总纲：损失决定模型能不能生成——P(x_t | x_{<t}) 惯出续写（GPT），P(x_masked | x_unmasked) 惯出填坑（BERT）。

### 0.2 本课术语先翻成白话

- 因果掩码（causal mask）=上三角全 −∞ 的矩阵，加到注意力打分上，让位置 i 只能看到 ≤i 的位置
- 下一词预测（next-token prediction）=每个位置对“下一个 token”算交叉熵的训练损失
- 自回归（autoregressive）=把自己的输出接回输入继续生成；训练时并行、生成时串行
- logits=softmax 之前的原始打分；采样都在这上面做文章
- 温度（temperature）=logits 除以 T 再 softmax：T→0 就是贪心，T 大分布变平
- top-k / top-p（nucleus，核采样）=只在前 k 个 / 累积概率达到 p 的最小集合里采样
- min-p=只保留概率 ≥ min_p × 最大概率 的 token，2024+ 的默认候选
- 投机解码（speculative decoding）=小模型草拟 N 个 token、大模型并行验证，同质量下 2—3 倍加速
- 束搜索（beam search）=每步保留前 k 条完整候选序列（练习 2 出现）
- teacher forcing（教师强制）=训练时喂真实的上一个 token，不是模型自己的预测
- KV 缓存（KV cache）=生成时缓存已算过的 K/V，避免重复计算（第12课专题）
- 困惑度（perplexity, ppl）=对数损失的指数，越低越好（解码策略对比的度量）

### 0.3 用小数字走一遍

**第一步：看清这张三角形。** N=5 时因果掩码长这样（0=可见，−∞=屏蔽）：

```
        j=0   j=1   j=2   j=3   j=4
i=0  [   0,  -inf,  -inf,  -inf,  -inf ]
i=1  [   0,    0,   -inf,  -inf,  -inf ]
i=2  [   0,    0,     0,   -inf,  -inf ]
i=3  [   0,    0,     0,     0,   -inf ]
i=4  [   0,    0,     0,     0,     0  ]
```

每行是“第 i 个位置能看到谁”：第 3 行只有 j=0—3 有 0。−∞ 加到打分上再过 softmax，e^−∞=0，屏蔽位权重精确为 0。

**第二步：验证 softmax 真的把右边清零。** 拿 2 个 token 的打分矩阵 [[1,2],[3,4]]，加掩码后第 0 行是 [1, −∞]：softmax 给出 [1, 0]；第 1 行 [3,4] 不受影响：e³/(e³+e⁴) = 1/(1+e) ≈ 0.269、e⁴/(e³+e⁴) = e/(1+e) ≈ 0.731。结果 [[1,0],[0.269,0.731]]——下三角、每行和为 1。

**第三步：三角形的“祖先”是前缀平均。** 序列 X=[2,4,6]（3 个标量），最朴素的因果摘要 = 每个位置取前缀均值：out[0]=2，out[1]=(2+4)/2=3，out[2]=(2+4+6)/3=4。写成矩阵：A = [[1,0,0],[0.5,0.5,0],[1/3,1/3,1/3]]，out = A·X = [2,3,4]。对角线以上的 0 就是因果性——不是“把未来遮住”，是求和范围里根本没有未来。

**第四步：用 “The cat sat on the” 预测下一个词。** 词表 {The, cat, sat, on, the, mat}。模型在最后一个位置输出 logits [0.1, 0.1, 0.1, 0.1, 0.1, 2.4]（mat 的分最高）。softmax 手算：e^2.4≈11.02，e^0.1≈1.11（五个），总和 = 11.02+5×1.11 ≈ 16.55。P(mat) = 11.02/16.55 ≈ **0.666**，其余每个 ≈ 0.0668（六项加起来恰好 1）。这一步的损失 = −ln(0.666) ≈ **0.406**。

**第五步：温度把分布摊平。** 同样 logits 除以 T=2 再 softmax：变成 [0.05×5, 1.2]，e^1.2≈3.32、e^0.05≈1.05，P(mat) = 3.32/(3.32+5×1.05) ≈ **0.387**，其余每个 ≈ 0.123。分布从“六四开”变成“四六开”——温度越高越接近均匀随机。

**第六步：shift-by-one（错位一位）。** 训练时输入和标签错开一格：输入 [The, cat, sat, on, the]，标签 [cat, sat, on, the, mat]。每个位置算一个 −log P(标签|前缀)，整句加总。一次前向 = 五道“预测下一词”的题同时作答，这就是并行训练的秘密。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按顺序读：先看第四节的 `causal_mask`（0.3 第一步的一行代码版）；再看概念节的两段 numpy 代码（前缀平均 → 学到的权重 → 内容相关权重，对应 0.3 第三步的推广）；然后是 Steps 2—4 的文字描述（2 层解码器、20 词玩具词表上算 shift-by-one 交叉熵、实现五种采样）。Use It 是 HF `generate()` 的真实用法。核心记忆点：**掩码加在 softmax 之前的打分上；训练并行、推理串行；损失错位一位**。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么掩码要加在 softmax **之前**、用 −∞，而不是把 softmax 之后的权重直接置 0？

**参考答案：** 两种做法最终权重都是 0，但先置 0 再归一化会改变剩余权重的相对比例——softmax 分母里少了一项，等于给没被遮的位置重新分配概率；用 −∞ 加在打分上则等价于“e^−∞=0 自然从分母里消失”，一步到位且实现上只是一次矩阵加法。原课三阶段推导还给了更深的理由：−∞ 就是第一阶段里“求和范围之外的 0”翻译到 softmax 输入域的写法。

**问题2：** 训练能并行、推理为什么必须串行？

**参考答案：** 训练时整条序列已知，N 个位置的“下一词”题可以一次前向同时作答（teacher forcing：每个位置喂真实的前文）。生成时第 t+1 个 token 依赖第 t 个 token 的生成结果，输出多长就得串行多少步——原课称之为“自回归税”，也是所有 LLM 延迟的瓶颈。KV 缓存（第12课）只能省重复计算，省不掉串行本身。

**问题3：** 温度设成 0 会发生什么？

**参考答案：** 数学上除以 0 未定义；工程上“T→0 等价于贪心 argmax”，所以实现里 T=0 直接走 argmax 分支。温度是“创造力旋钮”：0 确定性最强，越大越接近均匀随机。

**问题4：** BERT 和 GPT 一句话的区别？

**参考答案：** 原课原话：GPT 预测 P(x_t | x_{<t})，BERT 预测 P(x_masked | x_unmasked)。损失决定模型能不能生成——GPT 的训练形态和推理形态一致（接着往下写），所以能生成；BERT 不一致，所以不能。

能默画出 5×5 三角形并算完上面六步后，进入正文。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

语言模型（language model）只回答一个问题：给定前 `t-1` 个 token，第 `t` 个 token 上的概率分布是什么？用这个信号——下一词预测（next-token prediction）——去训练，就能得到一个可以一次生成一个 token、写出任意文本的模型。

为了在整条序列上端到端并行训练它，你需要每个位置的预测只依赖更早的位置。否则模型就会直接偷看答案，轻而易举地作弊。

因果掩码（causal mask）就是干这件事的。它是一个单一的上三角 `-\infty` 矩阵，在 softmax 之前加到注意力打分（attention scores）上。经过 softmax 之后，那些位置变成 0。每个位置只能关注（attend）自己以及更早的位置。而且因为你把它一次性施加到整条序列上，单次前向传播就能并行得到 N 个下一词预测。

GPT-1（2018）、GPT-2（2019）、GPT-3（2020）、GPT-4（2023）、GPT-5（2025）、Claude、Llama、Qwen、Mistral、DeepSeek、Kimi——它们全都是仅解码器（decoder-only）的因果 Transformer，跑着同一个核心循环。真正把它们区分开来的，是数据质量、规模与架构微调，以及后训练（post-training：SFT、RLHF、DPO 及其后继方法）。（补充：SFT＝监督微调 Supervised Fine-Tuning；RLHF＝基于人类反馈的强化学习；DPO＝直接偏好优化 Direct Preference Optimization。）

（补充，既有概括保留）

语言模型的任务定义（预测下一词分布）本身很简单，难点有二：一是怎么在整条序列上**并行**训练而不泄露未来信息——因果掩码解决；二是生成阶段天然串行——这是延迟瓶颈，衍生出 KV 缓存（第12课）、投机解码（[第16课](<16：投机解码——草拟、验证、重复.md>)）等一整套优化。本课把因果掩码的机制、三阶段推导、shift-by-one 损失和采样策略一次讲清。原课的历史叙事：GPT-1（2018）到 GPT-5（2025）、Claude、Llama 全是同一核心循环，分野发生在数据、规模与后训练。

（核对：原文 `docs/en.md` 无 Learning Objectives 一节。）

## 二、核心概念与推导

（原文 The Concept 开头插图说明：原文此处有一张 SVG 插图 `../assets/causal-attention.svg`，题注为“因果掩码造出一个三角形的注意力矩阵（Causal mask creates a triangular attention matrix）”，演示上三角被屏蔽后仅保留下三角可见区域的注意力矩阵形态。）

### 2.1 掩码的数学定义

原文导语：给定长度为 `N` 的序列，构造一个 `N × N` 的矩阵：

$$\begin{aligned}
M[i, j] &= 0 && \text{若 } j \le i \\
M[i, j] &= -\infty && \text{若 } j > i
\end{aligned}$$

公式解读：$i$ 是当前查询位置（行号），$j$ 是被关注的键位置（列号）；当 $j \le i$ 时表示“自己或过去”，掩码取 $0$（加到打分上等于原样放行）；当 $j > i$ 时表示“未来”，掩码取 $-\infty$（加到打分上把未来分数压到负无穷）。把这组条件按矩阵排开，对角线及其左下方全是 $0$，严格上三角全是 $-\infty$——这正是 0.3 第一步手画出的 $5\times 5$ 三角形。

原文：在 softmax 之前把 `M` 加到原始注意力打分上。$\exp(-\infty) = 0$，所以被掩码遮住的位置贡献零权重。注意力矩阵的每一行都只构成先前位置上的概率分布。

原文：实现成本：一次 `torch.tril()` 调用。计算耗时：纳秒级。对整个领域的影响：一切。

（补充，既有内容保留）

对长度 N 的序列，构造 N×N 矩阵：M_ij = 0（若 j ≤ i），−∞（若 j > i）。把 M 加到原始注意力打分上再 softmax：e^−∞ = 0，屏蔽位贡献零权重，注意力矩阵每一行变成“只在过去位置上的概率分布”。实现成本：一次 `torch.tril()` 调用；计算耗时：纳秒级；对整个领域的影响：一切（原课原话的意译）。

### 2.2 三角形从哪来：注意力是前缀平均的第三次改良

原文导语：掩码通常被讲成硬焊在注意力上的一个补丁。把推导反过来走一遍，它就不再神秘：注意力是前缀平均（prefix average）的第三次改良，而那个三角形就是这个平均运算的循环边界写成矩阵的样子。

原文（**Stage 1 — 前缀平均**）：对序列最笨的因果摘要：位置 `i` 变成位置 `0…i` 的均值。写成循环就是 `out[i] = X[:i+1].mean(0)`。同一个计算只需一次矩阵乘法：取一个下三角全 1 矩阵，把每一行除以它的元素个数，然后相乘：

~~~python
import numpy as np

A = np.tril(np.ones((n, n)))
A = A / A.sum(axis=1, keepdims=True)
out = A @ X
~~~

原文：`A` 的第 `i` 行是 `[1/(i+1), …, 1/(i+1), 0, …, 0]`。对角线以上的零就是因果性本身。没有任何关于未来的信息被“遮掉”；未来从一开始就不在求和里。

原文（**Stage 2 — 学到的权重**）：均匀平均把每个过去的 token 当作同等重要。把 1 换成一个学出来的打分矩阵 `S`。现在各行不再天然和为 1，于是改用 softmax 对每一行归一化，而不再是除以个数。但 softmax 永远不会输出精确的 0，这就破坏了因果性——除非把未来的打分以 `-inf` 送进去，因为 `exp(-inf) = 0`：

~~~python
def softmax(x, axis):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

S = S + np.triu(np.full((n, n), -np.inf), k=1)
A = softmax(S, axis=1)
out = A @ X
~~~

原文：同一个三角形、同一个行随机矩阵（row-stochastic matrix，补充：即每行元素非负且行和为 1 的矩阵）、同样一次矩阵乘法。`-inf` 掩码不是新发明的机械装置，它只是阶段一里的零元素被翻译进了 softmax 的输入域。

原文（**Stage 3 — 内容相关的权重**）：在阶段二里，`S` 在训练结束后就固定了：不管 token 说了什么，位置 7 永远给位置 3 同一个权重。让打分依赖 token 本身：

$$S = \frac{Q K^\top}{\sqrt{d_k}}$$

公式解读：$Q$（查询矩阵）与 $K$（键矩阵）都由当前序列的 token 表示线性投影而来，内积 $Q K^\top$ 让位置 $i$ 对位置 $j$ 的打分取决于“第 $i$ 个 token 想找什么”与“第 $j$ 个 token 提供了什么”的匹配度；除以 $\sqrt{d_k}$ 防止维度较大时点积方差过大把 softmax 推入饱和区（见第 02 课缩放点积注意力）。其余全部不变：加 $-\infty$ 上三角掩码、按行 softmax、再乘序列表示，与阶段二完全同构。

原文：其他一切不变。掩码、softmax、矩阵乘——完全一样。

原文：三个阶段，一个不变量：下三角行随机矩阵乘以序列。均匀平均、学到的静态权重、内容相关权重。掩码从来不是后来加到注意力上的，它是从前缀平均里一路存活下来的。

（原文插图提及：原文此处有 `mask-derivation` 交互插图，演示从前缀平均、静态学习权重到内容相关权重的三阶段演变，以及三者共享的“下三角行随机矩阵 × 序列”不变量。）

（补充，既有内容保留；对应原课两段 numpy 代码见上方）

原课这段推导是全课最精彩的部分，建议逐行读代码。通常因果掩码被讲成“焊在注意力上的补丁”；反过来推导，它就不神秘了：注意力是**前缀平均**的第三次改良，三角形只是那个平均的循环边界写成了矩阵。

**阶段一：前缀平均。** 最笨的因果摘要：位置 i 变成 0…i 的均值。一个下三角全 1 矩阵、每行除以个数，一次矩阵乘法完成（原课代码，逐字转录）：

A 的第 i 行是 [1/(i+1), …, 1/(i+1), 0, …, 0]。对角线以上的 0 就是因果性——不是未来被遮住了，是求和里从来没有未来（0.3 第三步手算过 [2,4,6]→[2,3,4]）。

**阶段二：学到的权重。** 均值把每个过去的 token 一视同仁；把 1 换成学出来的打分矩阵 S。行不再天然和为 1，改用 softmax 归一。但 softmax 不输出精确的 0，因果性破功——除非未来打分以 −∞ 进场（原课代码，逐字转录）：

同一个三角形、同样的行随机矩阵、同样一次矩阵乘法。−∞ 掩码不是新机器，是阶段一的 0 翻译到 softmax 输入域。

**阶段三：内容相关的权重。** 阶段二里 S 训练完就固定了：位置 7 永远以同一个权重看位置 3，不管 token 说了什么。让打分依赖 token 本身：S = Q·Kᵀ/√d_k。其他一切不变——掩码、softmax、矩阵乘，全部照旧。

三个阶段一个不变量：**下三角行随机矩阵 × 序列**。均匀平均 → 静态学习权重 → 内容相关权重。掩码从来不是加到注意力上的，它是从前缀平均里存活下来的。

### 2.3 并行训练，串行推理

原文：训练：把整条 `(N, d_model)` 序列做一次前向传播，算出 N 个交叉熵损失（每个位置一个），求和、反向传播。沿序列维度并行。这就是 GPT 训练能够扩展规模的原因——你在单次 GPU 前向/反向里就能处理一个 batch 中的 100 万（1M）个 token。

原文：推理：你必须一个 token 接一个 token 地生成。喂入 `[t1, t2, t3]`，得到 `t4`。喂入 `[t1, t2, t3, t4]`，得到 `t5`。喂入 `[t1, t2, t3, t4, t5]`，得到 `t6`。KV 缓存（KV cache，第 12 课）把 `t1…tn` 的隐状态存下来，让你不必每步重算它们。但推理时的串行深度仍等于输出长度。这就是自回归税（autoregressive tax），也是每个 LLM 解码延迟的瓶颈所在。

（补充，既有内容保留）

训练：整条 (N, d_model) 序列一次前向，算 N 个交叉熵损失（每位置一个），求和、反向传播——沿序列维并行，这就是 GPT 训练可扩展的原因：一个 GPU pass 处理一个 batch 里的 1M token。推理：逐 token 生成——喂 [t1,t2,t3] 得 t4，喂 [t1,t2,t3,t4] 得 t5……KV 缓存（第12课）保存 t1…tn 的隐状态免得重算，但推理的串行深度 = 输出长度。这是自回归税，也是每个 LLM 解码延迟的瓶颈。

### 2.4 损失：shift-by-one

原文导语：给定 token 序列 `[t1, t2, t3, t4]`：

- 输入（Input）：`[t1, t2, t3]`
- 目标（Targets）：`[t2, t3, t4]`

原文：对每一个位置 `i`，计算 $-\log P(\text{target}_i \mid \text{inputs}[:i+1])$，再求和。这就是整条序列的交叉熵损失：

$$\mathcal{L} = \sum_{i} -\log P(\text{target}_i \mid \text{inputs}[:i+1])$$

公式解读：`inputs[:i+1]` 是截至位置 $i$ 的前缀（包含位置 $i$ 本身），`target_i` 是该位置紧接着的下一个真实 token（即输入整体右移一位后的对应项）。模型在位置 $i$ 给词表输出概率分布，取出真实下一词的概率并取负对数：概率越接近 $1$，损失越接近 $0$；概率越低，惩罚急剧上升。对所有位置求和（实际训练常再除以有效 token 数取均值），就在一次前向里同时监督了全部位置的下一词预测。

原文：你听说过的每一个 Transformer 语言模型都是在这个损失上训练的。预训练（pre-training）、微调（fine-tuning）、SFT——同一个损失，只是数据不同。

（补充，既有内容保留）

给定 [t1,t2,t3,t4]：输入 [t1,t2,t3]，目标 [t2,t3,t4]。每个位置 i 算 −log P(target_i | inputs[:i+1])，求和即整句交叉熵。你听说过的每个 Transformer 语言模型都在这个损失上训练：预训练、微调、SFT——同一损失，不同数据（原课原话）。0.3 第六步的 6 词例子就是它的最小版。

### 2.5 解码策略

原文导语：训练完成后，采样（sampling）选择的重要性比大多数人以为的更大。

训练完之后，采样的选择比多数人以为的更重要（原课对照表）：

| 方法 | 做什么 | 何时用 |
|--------|--------------|----------------|
| Greedy（贪心） | 每步取 argmax | 确定性任务、代码补全 |
| Temperature（温度） | logits 除以 T 再采样 | 创意任务，T 高多样性高 |
| Top-k | 只在前 k 个 token 里采样 | 砍掉低概率长尾 |
| Top-p（nucleus） | 在累积概率 ≥ p 的最小集合里采样 | 2020+ 默认；适应分布形状 |
| Min-p | 只留 p > min_p × max_p 的 token | 2024+；比 top-p 更会拒绝长尾 |
| 投机解码 | 草稿模型提 N 个、大模型验证 | 同质量 2—3 倍降延迟 |

原文：在 2026 年，对开源权重（open-weights）模型来说，min-p 加温度 0.7 是一个合理的默认配置。投机解码（speculative decoding）则已是任何生产级推理栈的标配。

（补充，既有内容保留）

2026 年原课的建议：开源权重模型用 min-p + 温度 0.7 是合理默认；投机解码是生产推理栈的标配。0.3 第五步手算了温度的效果。

### 2.6 “GPT 配方”为什么灵

原文逐条翻译：

1. **仅解码器（Decoder-only）。** 没有编码器开销。每层只跑一遍注意力＋FFN。
2. **规模扩展（Scaling）。** 124M → 1.5B → 175B → 万亿级。Chinchilla 缩放定律（scaling laws，第 13 课）告诉你该怎么花算力预算。
3. **上下文学习（In-context learning）。** 大约在 6B–13B 参数规模涌现。模型无需微调就能照着少样本（few-shot）示例完成任务。
4. **RLHF。** 基于人类偏好的后训练，把原始的预训练文本续写器变成了聊天助手。
5. **Pre-norm + RoPE + SwiGLU。** 让大规模训练保持稳定。（补充：Pre-norm 将层归一化置于残差子层之前以稳定梯度；RoPE 用旋转矩阵编码相对位置；SwiGLU 是带门控的前馈网络激活结构，详见后续架构课。）

原文收尾段：自 GPT-2 以来，核心架构并没有太大变化。所有真正有趣的事情都发生在数据、规模和后训练里。

（原文插图提及：原文此处有 `causal-mask` 交互插图，演示因果掩码在自注意力分数矩阵中的上三角屏蔽与逐位置可见范围。）

（补充，既有内容保留）

1. **解码器-only**：没有编码器开销，每层一遍注意力 + FFN。
2. **规模**：124M → 1.5B → 175B → 万亿级；Chinchilla 缩放定律（[第13课](<13：缩放定律——算力、数据与参数的预算.md>)）告诉你怎么花钱。
3. **上下文学习（in-context learning）**：约 6B—13B 涌现（原课参考）；模型能照 few-shot 示例做题，不用微调。
4. **RLHF**：人类偏好后训练把原始预训练文本变成聊天助手。
5. **pre-norm + RoPE + SwiGLU**：大规模训练稳定。

原课的判断：GPT-2 以来核心架构没大变，有趣的事都发生在数据、规模和后训练里。

### 2.7 一图串起本课（补充）

把 2.1—2.6 压缩成一段“从一句训练语料到一次生成”的完整流程：语料 `[The, cat, sat, on, the, mat]` → 右移一位得到标签 → 嵌入 + 位置编码 → 每个解码器块里“打分 → 加因果掩码 → softmax → 加权”→ 末位置（训练时是全部位置）得到 logits → 与标签算交叉熵 → 反向传播更新参数。生成时同一套前向，只是每轮只关心最后一个位置的 logits，采样、拼接、再来一遍。训练和推理用的是同一个函数，差别只在“关心哪些位置”和“下一个输入从哪来”——这就是 2.3 说的形态一致性，也是 GPT 能生成、BERT 不能的根本原因。

## 三、操作前准备

概念推导用 numpy（2.2 的两段代码）；Build It 是纯 Python 一行掩码 + 文字描述的模型组装；Use It 需要 torch + transformers：

~~~bash
python -m pip install numpy torch transformers
~~~

（核对/说明：课程页 Build It 只内嵌 `causal_mask` 一个函数；Step 2 的 2 层模型、Step 3 的玩具词表前向、Step 4 的五种采样只有文字描述，代码在 `code/main.py` 未内嵌；本篇按页面实际内容整理，补充代码均显式标注。）

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：因果掩码

原文：见 `code/main.py`。一行就能写完：

原课代码（逐字转录，仅加中文注释）——一行列表推导：

~~~python
def causal_mask(n):
    return [[0.0 if j <= i else float("-inf") for j in range(n)] for i in range(n)]
    # 中文注释：i 行 j 列：j<=i 可见（0），j>i 屏蔽（-inf）。
    # 加到注意力打分上、softmax 之前——这就是全部机制。
~~~

原文：在 softmax 之前把它加到注意力打分上。这就是全部机制。

### 4.2 第 2 步：2 层“GPT 味”模型

原文：堆叠两个解码器块（掩码自注意力＋FFN，没有交叉注意力）。加上 token 嵌入（token embedding）、位置编码（positional encoding）和反嵌入层（unembedding，与 token 嵌入矩阵共享权重——这是自 GPT-2 以来的标准技巧）。

原课描述：堆两个解码器块（掩码自注意力 + FFN，无交叉注意力——纯解码器没有第05课那个中间子层），加 token 嵌入、位置编码、unembedding（与 token 嵌入矩阵共享权重——GPT-2 以来的标准技巧，叫 weight tying：嵌入表既是“词→向量”也是“向量→词”的查表，省一份 V×d 参数）。

### 4.3 第 3 步：端到端下一词预测

原文：在一个 20 个 token 的玩具词表上，为每个位置产出 logits。针对错位一位（shift-by-one）的目标计算交叉熵损失。不求梯度——这只是一次前向传播的健全性检查（sanity check）。

原课描述：20 token 玩具词表上，每个位置产出 logits，对 shift-by-one 的标签算交叉熵。无梯度——这是前向 sanity check（与第06课同样的克制：不假装训练）。

### 4.4 第 4 步：采样

原文：实现 greedy、temperature、top-k、top-p 和 min-p。在一个固定提示词（prompt）上分别运行并比较输出。一个采样函数只需要 10 行代码。

原课描述：实现 greedy、temperature、top-k、top-p、min-p，各自跑同一个固定 prompt 对比输出。原课原话：“一个采样函数 10 行。”（补充）这五种里 top-p 和 min-p 最容易写错截止条件，第五节给了可运行的对比例子。

## 五、把代码运行起来：补充入口与检查

（补充）课程页只内嵌了 `causal_mask`。下面自写最小检查，把 0.3 的六步手算逐项对上（**非原课代码**）：

~~~python
# 本块中文说明：（补充）自写的因果掩码与采样检查，非原课代码。
import numpy as np
import math

def causal_mask(n):
    return [[0.0 if j <= i else float("-inf") for j in range(n)] for i in range(n)]

def softmax_rows(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

# 检查1：5x5 掩码形状（0.3 第一步）。
M = np.array(causal_mask(5))
assert M[3][3] == 0.0 and M[3][4] == float("-inf")
assert M[0][1] == float("-inf") and M[4][0] == 0.0

# 检查2：softmax 后严格下三角、每行和为 1（练习 1 的内容）。
S = np.array([[1.0, 2.0], [3.0, 4.0]]) + np.array(causal_mask(2))
A = softmax_rows(S)
assert np.allclose(A, [[1.0, 0.0], [0.2689, 0.7311]], atol=1e-4)
assert np.allclose(A.sum(axis=1), 1.0)

# 检查3：前缀平均（0.3 第三步）。
X = np.array([[2.0], [4.0], [6.0]])
Ap = np.tril(np.ones((3, 3)))
Ap = Ap / Ap.sum(axis=1, keepdims=True)
assert np.allclose(Ap @ X, [[2.0], [3.0], [4.0]])

# 检查4：下一词分布与温度（0.3 第四、五步）。
logits = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 2.4])
p = np.exp(logits) / np.exp(logits).sum()
assert abs(p[5] - 0.6661) < 5e-4 and abs(-math.log(p[5]) - 0.4063) < 5e-4
logits2 = logits / 2.0
p2 = np.exp(logits2) / np.exp(logits2).sum()
assert abs(p2[5] - 0.3871) < 5e-4

# 检查5：（补充）min-p 与 top-p 的截止对比——同一组 logits 上的两种截法。
probs = sorted(p, reverse=True)
top_p_set, acc = [], 0.0
for v in probs:
    top_p_set.append(v)
    acc += v
    if acc >= 0.9:
        break
min_p_set = [v for v in probs if v >= 0.1 * probs[0]]
print("top-p(0.9) 保留数:", len(top_p_set), " min-p(0.1) 保留数:", len(min_p_set))
~~~

检查要点：掩码之后注意力矩阵“softmax 后下三角、行和为 1”是黄金不变量；温度只改变分布平坦度、不改变排名。

## 六、Use It：使用现成工具

原文导语：PyTorch，2026 年的惯用法：

原课代码（逐字转录，仅加中文注释），2026 年的 PyTorch 惯用法：

~~~python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

prompt = "Attention is all you need because"
inputs = tok(prompt, return_tensors="pt")
out = model.generate(
    **inputs,
    max_new_tokens=64,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
)
print(tok.decode(out[0]))
~~~

原文：在底层，`generate()` 运行前向传播、取出最后一个位置的 logits、采样出下一个 token、把它拼到输入末尾，然后重复这一循环。每一个生产级 LLM 推理栈（vLLM、TensorRT-LLM、llama.cpp、Ollama、MLX）实现的都是这同一个循环，只是加上了重度优化——批量预填充（batched prefill）、连续批处理（continuous batching）、KV 缓存分页（KV cache paging）与投机解码（speculative decoding）。（补充：批量预填充指把整段提示词并行算出 KV 缓存；连续批处理指请求随到随插、随完随出而不用等整批结束；KV 缓存分页如 PagedAttention 把显存按页动态分配以减少碎片。）

原文收尾句：**GPT 对比 BERT，各一句话：**

$$\begin{aligned}
\text{GPT：}\quad & P(x_t \mid x_{<t}) \\
\text{BERT：}\quad & P(x_{\text{masked}} \mid x_{\text{unmasked}})
\end{aligned}$$

公式解读：GPT 建模的是“给定全部先前 token $x_{<t}$ 时当前 token $x_t$ 的条件概率”，推理时只要不断把新生成的词塞进 $x_{<t}$ 就能顺着链式法则一路生成下去；BERT 建模的是“给定其余未遮挡上下文 $x_{\text{unmasked}}$ 时被挖空位置 $x_{\text{masked}}$ 的条件概率”，天然依赖右侧上下文，因此擅长理解与表征而不是从左到右自由生成。损失函数决定了模型能不能生成。

（补充，既有内容保留）

引擎盖下：`generate()` 跑一次前向，取最后位置的 logits，采样下一个 token，追加，重复。每个生产 LLM 推理栈（vLLM、TensorRT-LLM、llama.cpp、Ollama、MLX）实现的是同一个循环，外加重度优化——批量 prefill、连续批处理、KV 缓存分页、投机解码。

**GPT 对 BERT，各一句话**：GPT 预测 P(x_t | x_{<t})；BERT 预测 P(x_masked | x_unmasked)。损失决定模型能不能生成。

## 七、失败模式、原文边界与工程注意

1. 忘加掩码训练语言模型：损失迅速塌到接近 0——模型学会了“直接看答案位”，不是学会了语言。这是本课第一失败模式，且症状是“好得可疑”。
2. 在 softmax **之后**置零：等价于对剩余位置重新归一化，看似可行实则改变了模型语义；正确做法是打分上加 −∞（0.5 问题1 的结论）。
3. 温度 T=0 直接除零：实现上要特判走 argmax；同样，logits 全相等时 top-k=1 与采样无差别，别把边界情况混进主路径（补充提醒）。
4. 束搜索不是万能：练习 2 的答案——翻译这类窄分布任务常赢，开放式聊天常输（原课提示“usually for translation, not for open-ended chat”）。
5. 自回归税：输出多长就串行多少步，解码是每个 LLM 的延迟瓶颈；KV 缓存省的是重复计算不是串行（原课反复强调，专题在第12课）。
6. shift-by-one 错位对不齐：输入多一位或少一位，标签全错、损失异常大——检查方法是把输入和标签按 0.3 第六步那样并排打印（补充）。
7. 原文边界：“影响最深的一行代码”是原课的修辞判断；上下文学习“6B—13B 涌现”、“min-p + 0.7 是合理默认”、“投机解码 2—3 倍”都是原课参考，非本机实测；Build It Steps 2—4 的代码课程页未内嵌，本篇如实标注、未虚构。
8. weight tying 的边界：共享嵌入与 unembedding 省参数且通常无害，但词表极大时（如 128K）有的实现选择不共享（第05课参数账里 untied 的例子），不是铁律（补充）。
9. 采样参数不是免费旋钮（补充）：同一模型换温度/top-p 可以让输出质量天差地别；上线前要在真实 prompt 集上做 A/B，而不是凭感觉抄 0.7/0.9。原课 Ship It 技能（第八节模板）的存在本身就在提示这件事的工程分量。
10. 教师强制的隐含缺口（补充视角）：训练时模型永远见到“完美的前文”（真实 token），推理时见到的是“自己生成的前文”，一旦早期生成走偏，后续条件分布进入训练从未覆盖的区域——原课没展开此点（teacher forcing 只在术语表出现），此为通用文献常识，供延伸阅读时留意，不作为本课结论。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节翻译：见 `outputs/skill-sampling-tuner.md`。该技能（skill）为新的生成任务挑选采样参数，并标出何时必须采用确定性解码（deterministic decoding）。

原课产出 `outputs/skill-sampling-tuner.md`（为新生成任务选采样参数、标记何时必须确定性解码）。中文学习版自查模板（直接保存在本篇，不另建文件）：

~~~markdown
为一个生成任务选采样参数：任务要确定性还是多样性（代码/抽取类必须 greedy 或 T→0；创意类才放开）？温度取多少、是否需要 top-p/min-p 截断长尾、截断值依据是什么？输出长度上限与停止条件？是否需要 seed 固定以便复现？若延迟敏感，是否该上投机解码（草稿模型怎么选）？每个参数给出：取值、理由、超出默认值的风险。所有引用的效果数字标注来源与是否实测。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面中译（原文已标注 Easy / Medium / Hard 难度）：

1. **Easy。** 运行 `code/main.py`，验证经过 softmax 后的因果注意力矩阵是下三角矩阵。抽查：第 3 行应当只在第 0–3 列有权重。
2. **Medium。** 实现宽度为 4 的束搜索（beam search）。在 10 个简短 prompt 上比较束宽 4 与贪心解码的困惑度（perplexity）。束搜索总是赢吗？（提示：通常在翻译任务上如此，但在开放式聊天上并非如此。）
3. **Hard。** 实现投机解码（speculative decoding）：用一个极小的 2 层模型作草稿模型（draft），用一个 6 层模型作验证器（verifier）。在 100 条长度为 64 的补全任务上测量墙钟时间（wall-clock）加速比。确认输出结果与验证器的贪心解码完全一致。

（补充，既有练习整理与验收标准保留）

1. 原课 Easy：运行 `code/main.py`，验证 softmax 后的因果注意力矩阵是下三角。验收标准：抽查第 3 行——权重只出现在第 0—3 列且和为 1（可直接跑第五节检查 2 的代码核对 [[1,0],[0.269,0.731]] 一例）。
2. 原课 Medium：实现宽度 4 的束搜索，在 10 个短 prompt 上比较束-4 与贪心的困惑度。验收标准：能回答“束搜索总是赢吗”——通常翻译赢、开放式聊天输，并能解释原因（束搜索优化的是整体似然，不优化人类偏好）。
3. 原课 Hard：实现投机解码：2 层小模型当草稿、6 层模型当验证器，在 100 条长度 64 的补全上测墙钟加速比。验收标准：输出与验证器的 greedy 完全一致（接受-拒绝机制保证），加速比 >1 且能分解时间花在哪。

## 十、术语与完成标准

原课 Key Terms 表（共 9 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 因果掩码（Causal mask） | “那个三角形” | 加在注意力打分上的上三角 `-\infty` 矩阵，使位置 `i` 只能看到位置 `≤ i` |
| 下一词预测（Next-token prediction） | “那个损失” | 每个位置上模型预测分布与真实下一个 token 之间的交叉熵 |
| 自回归（Autoregressive） | “一次生成一个” | 把输出接回输入；只在训练时并行，生成时不能并行 |
| Logits | “softmax 之前的打分” | 语言模型输出头（LM head）在 softmax 之前的原始输出；采样在此基础上进行 |
| 温度（Temperature） | “创造力旋钮” | 将 logits 除以 T；T→0 为贪心，T→∞ 趋于均匀分布 |
| Top-p | “核采样（Nucleus sampling）” | 将分布截断为累积概率 ≥ p 的最小集合，再从中采样 |
| Min-p | “比 top-p 更好” | 保留满足 `p ≥ min_p × max_p` 的 token；能随分布尖锐度自适应调整阈值 |
| 投机解码（Speculative decoding） | “草拟＋验证” | 便宜的小模型提议 N 个 token，大模型并行验证 |
| 教师强制（Teacher forcing） | “训练技巧” | 训练时喂入真实的前一个 token，而非模型自己的预测；是每个 seq2seq 语言模型的标配 |

（补充，既有精简版保留）

因果掩码（causal mask）：上三角 −∞、位置 i 只见 ≤i；下一词预测：每个位置对真实下一 token 的交叉熵；自回归（autoregressive）：输出接回输入；logits：softmax 前的原始分；温度：logits ÷ T，T→0 贪心、T→∞ 均匀；top-p/nucleus：累积概率 ≥ p 的最小集合内采样；min-p：保留 p ≥ min_p×max_p；投机解码：草稿+验证；teacher forcing：训练喂真实前文。

完成检查：

- 能默写 5×5 因果掩码并解释 −∞ 为什么加在 softmax 之前。
- 能手算 0.3 的六步（三角形、softmax 清零、前缀平均 [2,3,4]、P(mat)≈0.666、T=2 摊平、shift-by-one）。
- 能复述三阶段推导：前缀平均 → 学习权重 → 内容相关权重，不变量是“下三角行随机矩阵 × 序列”。
- 能说清训练并行/推理串行的原因和“自回归税”。
- 能给出六种解码策略的适用场景。
- 能背出 GPT 配方五条并说出哪几条在架构里、哪几条在架构外。
- 能把 0.3 六步对应到 2.2 三阶段：掩码三角形（第一步）、前缀平均（第三步）、内容相关权重（第四步的 Q·Kᵀ 打分）。
- 能说出 teacher forcing 是什么、以及它为什么让训练能并行。

## 十一、验证范围与来源许可

课程页抓取成功（2026-11-06）；原课文档 raw.githubusercontent 与 github.com 页均不可达（502/504），与此前阶段相同，以课程页为准整理。原课页内嵌代码四段——2.2 的两段 numpy 推导、4.1 的 `causal_mask`、Use It 的 `generate()`——均已逐字转录（仅加中文注释，未改逻辑；2.2 阶段二代码里的 `S = S + ...` 依赖外部传入 S，原样保留）。0.3 节全部手算数字（5×5 掩码、softmax [[1,0],[0.269,0.731]]、前缀平均 [2,3,4]、P(mat)=0.6661/损失 0.4063、T=2 时 0.3871）已于本机 Python 3.12 + numpy 2.5 实际执行复核通过；第五节补充代码通过 `ast.parse` 静态检查并实际执行通过。未执行任何训练、未下载模型。标“原课参考”的数值均来自课程页原文。

2026-12-27 重写记录：按『原文完整翻译＋公式解读＋相关概念补充，只多不少』规范，对照仓库正本 `docs/en.md` 重写本篇。补齐的原文内容：篇首原文一句话导语与元信息（并核对仓库 `code/` 仅含 `main.py`）；一节 The Problem 全四段逐句翻译（并核对注明原文无 Learning Objectives 一节）；二节 2.1–2.6 各小节逐句译文（含 2.2 三阶段完整推导原文、2.3 并行训练与串行推理、2.4 shift-by-one 输入/目标与损失说明、2.5 导语与 2026 默认建议、2.6 GPT 配方五条与收尾段）；四节 Build It Steps 1–4 原文逐句翻译；六节 Use It 导语、底层循环说明段与收尾对比句；八节 Ship It 产出说明原文翻译；九节 Exercises 三题完整题面中译（核对原文已自带 Easy/Medium/Hard 难度标签）；十节补齐 3 列 9 行完整 Key Terms 中译表；十一节补齐 Further Reading 五条文献与链接中译。插图与公式：原文无 mermaid 图，按规范文字提及 1 张 SVG 插图（`causal-attention.svg`）与 2 处交互 figure 插图块（`mask-derivation`、`causal-mask`）；独立公式转写为 LaTeX 并附“公式解读”共 4 处（2.1 掩码矩阵定义、2.2 阶段三打分公式、2.4 shift-by-one 交叉熵损失、六节 GPT vs BERT 目标对比）。相关概念补充：于当处简短补注 SFT/RLHF/DPO、行随机矩阵、Pre-norm/RoPE/SwiGLU、批量预填充/连续批处理/KV 缓存分页。勘误三处：① 篇首来源行末尾按规范补齐原文导语与元信息；② 0.3 第二步原记“4/(3+4) 的比例即 ≈ 0.731”系手算笔误（4/7≈0.571），勘误为“e⁴/(e³+e⁴) = e/(1+e) ≈ 0.731”；③ 一节既有概括段中“延 迟”多余空格修正为“延迟”。小节编号（零节及一～十一节、2.1–2.7）与原文顺序完全一致，未做重排，全部交叉引用有效。所有既有围栏代码块（共 9 块：ASCII 掩码、2.2 两段 numpy、三节 bash、4.1 causal_mask、五节补充检查、六节 generate、八节模板、十一节 MIT 许可）零改动；既有补充内容零删减。本次未运行代码，历史验证记录（2026-11-06）原样保留。

原文 Further Reading 部分的中译：

- [Radford et al. (2018). Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)——GPT-1 论文。
- [Radford et al. (2019). Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)——GPT-2 论文。
- [Brown et al. (2020). Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)——GPT-3 与上下文学习（in-context learning）论文。
- [Leviathan, Kalman, Matias (2023). Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)——投机解码（speculative decoding）论文。
- [HuggingFace `modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)——经典的因果语言模型参考实现代码。

原项目按 [MIT License](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/LICENSE) 发布；作者 Rohit Ghumare。新增的中文解释、注释及纠错为学习整理。保留许可声明：

~~~text
MIT License

Copyright (c) 2026 Rohit Ghumare

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~
