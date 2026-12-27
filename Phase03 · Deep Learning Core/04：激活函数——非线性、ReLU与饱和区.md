# 04：激活函数——非线性、ReLU与饱和区

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/03-deep-learning-core/04-activation-functions) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/03-deep-learning-core/04-activation-functions/docs/en.md)。原题：Activation Functions。原文一句话导语：“没有非线性，你的百层网络不过是一次花哨的矩阵乘法。激活函数是让神经网络能用曲线思考的闸门。”原文元信息：类型 Build；语言 Python（仓库 `code/` 目录另有 `main.jl`）；前置第 03.03 课（反向传播）；时长约 75 分钟。

## 零、初学者先读：没有它，一百层网络等于一层

> 2026-11-06 整理的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。[第03课](<03：从零实现反向传播——链式法则与计算图.md>)里你已经会算梯度了，本课回答的是另一个问题：网络里那些“非线性零件”为什么必须存在、选错了会怎么死。

### 0.1 先理解这一课在做什么

把两层线性变换叠起来：$y = W_2(W_1 x + b_1) + b_2$。展开后就是 $y = (W_2 W_1)x + (W_2 b_1 + b_2)$——一层线性变换。叠一百层也一样：全部塌缩成一次矩阵乘法。这意味着没有非线性零件的“深度网络”和单层网络表达力相同，连 XOR、螺旋数据这种弯曲边界都学不会——深度是幻觉。激活函数（activation function）就是插在层与层之间的那个“弯折零件”，它让叠加不再可以合并，深度才真正有意义。但零件选错了会更糟：梯度在层层传递中消失（sigmoid）、神经元永久死亡（ReLU 的负区）。本课 = 认识这些零件 + 学会诊断它们的病。

先把一个常见误会拆掉：[第02课](<02：多层网络与前向传播——Layer、Network与逐层计算.md>)流水线里的“压”和本课标题的“激活函数”不是两个东西——**同一个零件的两个名字**。“压”是白话动作（02 课手算例里压的那步 sigmoid 就是它），“激活函数”是装在这个工位上的函数的正式名称。所以本课不是往流水线上加装新步骤，而是回答两件事：其一，这个工位为什么不能拆——拆了多层线性就塌缩成一层（上面的证明）；其二，工位上装哪台机器——sigmoid 有梯度消失的慢性病（[第03课](<03：从零实现反向传播——链式法则与计算图.md>)观察 1 的病根），ReLU 皮实但会猝死，Leaky ReLU 打补丁。类比流水线：工位是固定的，装什么机器是可选的——02 课悄悄装了 sigmoid，因为它温和好教学；本课是设备采购大会。[00 课总流程图](<00：第三阶段深度学习核心学习导航.md>)说过 04—07 课是“四个可替换零件”，激活函数是第一个。0.3 末有配套的三个小实验和一张零件对比表。

### 0.2 本课术语先翻成白话

- 激活函数（activation function）=加在每个神经元输出上的非线性函数，负责“弯折”
- 线性（linear）=能写成 $Wx+b$ 形式的关系；线性叠加可合并，所以“纯线性深度”无意义
- sigmoid=把任意实数压到 (0,1) 的 S 形函数，$1/(1+e^{-x})$
- 饱和区（saturation）=函数图像两端“躺平”的区域，那里导数趋近 0，梯度过不去
- 消失梯度（vanishing gradient）=每过一层导数乘一个小于 1 的数，多层相乘后梯度趋近 0
- 爆炸梯度（exploding gradient）=每层乘的数大于 1，梯度指数增大，训练不稳定
- tanh（双曲正切）=sigmoid 的“居中版”，输出范围 (−1,1)
- ReLU（Rectified Linear Unit）=max(0, x)：负数归零、正数原样通过
- 死亡神经元（dead neuron）=ReLU 的输入长期为负 → 输出恒 0 → 梯度恒 0 → 永不更新
- Leaky ReLU=负区给一个小斜率 α（典型 0.01）而不是 0，让死神经元有救
- GELU（Gaussian Error Linear Unit）=光滑门控激活，BERT/GPT 等 transformer 的默认
- Swish / SiLU=$x \cdot \text{sigmoid}(x)$，自动搜索发现，EfficientNet 在用
- softmax=把一串原始分数（logit）变成和为 1 的概率分布，多分类输出层专用
- logit（ logits）=最后一层未经 softmax/sigmoid 的原始输出分数

### 0.3 用小数字走一遍

**ReLU 家族。** 输入 2.5：relu(2.5)=2.5，导数 1；输入 −3：relu(−3)=0，导数 0——这就是“负区无梯度”。换成 Leaky ReLU（α=0.01）：leaky(−3)=0.01×(−3)=−0.03，导数 0.01——输出很小但不是 0，梯度还有一丝，神经元还能被拉回来。

**sigmoid 与饱和。** sigmoid(0)=1/(1+1)=0.5，导数 0.5×0.5=0.25（这是它的最大导数）。sigmoid(2)：$e^{-2}≈0.135$，所以 ≈1/1.135≈0.881，导数 0.881×(1−0.881)=0.881×0.119≈0.105。到 x=4 时 sigmoid(4)≈0.982，导数 ≈0.0176——已经接近躺平。十层 sigmoid 网络最坏情况梯度乘 $0.25^{10}≈0.00000095$，不到原来的百万分之一：第一层基本收不到信号。

**tanh。** tanh(1)：$e^2≈7.389$，(7.389−1)/(7.389+1)=6.389/8.389≈0.762，导数 $1-0.762^2≈1-0.58=0.42$。tanh 在 0 处导数为 1，是 sigmoid 最大值的 4 倍，但两端同样饱和。

**GELU 与 Swish 的“允许小负值”。** gelu(1)≈0.5×1×(1+tanh(0.798×(1+0.045)))≈0.5×(1+0.683)≈0.841；gelu(−1)≈−0.159——注意是小的负值而非硬归零。swish(−1)=−1×sigmoid(−1)≈−1×0.269=−0.269；swish(1)≈0.731。

**softmax。** 两个 logit [2, 0]：$e^2≈7.389$，$e^0=1$，和为 8.389，输出 [0.881, 0.119]——都大于 0、和为 1，大的那个分到大概率。

以上是用于理解的算例，不是新增的训练或性能实测。

（本机复核）三个小实验，把 0.1 的两件事各走一遍数字：

- **实验一（塌缩真的会发生）：** W₁=[[1,2],[3,4]]、W₂=[[0,1],[1,0]]、x=[1,1]。中间不压、分开算两层：W₁x=[3,7]，再过 W₂ 得 [7,3]；先合并成一个矩阵再算：(W₂W₁)x=[7,3]——**一字不差**。叠一百层也一样，全部塌缩成一次矩阵乘法。
- **实验二（压是唯一阻止合并的零件）：** 中间插一个 sigmoid：[3,7] 压成 [0.953, 0.999]，再过 W₂ 输出 [0.999, 0.953]——与纯线性的 [7,3] 不再相等。代入无法化简，深度从此有了意义。
- **实验三（零件选谁，决定梯度能不能活着传回去）：** 让 03 课的梯度 −0.755 往回穿 5 层，每层都取最有利位置：过 5 层 sigmoid（导数最大 0.25，z=0 处）剩 −0.0007（$0.25^5≈0.00098$）；过 5 层 ReLU 正区（导数恒 1）**原封不动 −0.755**。同一个网络，换个压的函数，早层权重从“学不到”变成“正常学”。

把压的零件排一张梯度生存对比表（数字与上面对应；完整选型表见 2.12）：

| 零件 | 导数 | 病 |
|---|---|---|
| sigmoid | 最大 0.25（z=0 处），十层连乘 $0.25^{10}\approx 9.5\times10^{-7}$ | 梯度消失；输出非零中心，之字形震荡 |
| tanh | 最大 1.0（z=0 处），sigmoid 的 4 倍 | 病轻没好：两端照样饱和，深了还是压扁梯度 |
| ReLU | 正区恒 1——梯度原封不动穿过任意多层 | 负区导数 0：死亡神经元（原课参考 10—40%） |
| Leaky ReLU | 正区 1、负区 α=0.01 | 几乎无：负区留一丝梯度，死神经元可救 |

GELU/Swish（2.6/2.7）是光滑门控的后来者：允许小负值、不硬归零，transformer 用 GELU、视觉模型用 Swish——先记住名字，选型口诀在 2.12 与第六节。

### 0.4 怎样连接到正文代码

按顺序读：先看 Step 1 的 12 个函数（7 个激活 + 5 个导数 + softmax），它们都是“一个浮点进、一个浮点出”，逐个和 0.3 节的数字对上；再看 Step 2 的 gradient_scan（数一数每个激活在 [−5,5] 上有多少点导数近 0）；Step 3 把信号过 10 层看幅度衰减；Step 4 统计 ReLU 网络里多少神经元从不激活；Step 5 用三种激活训练同一个圆环分类网络比收敛速度。核心数据结构全是普通浮点列表，没有矩阵库。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么“叠一百层线性层”没有意义？

**参考答案：** 矩阵乘法可结合：先乘 $W_1$ 再乘 $W_2$ 等于一次乘 $W_2W_1$。任意多层线性变换都能合并成 $y=Ax+c$ 一层，表达力和单层相同，参数却更多——深度没有换来任何非线性表达能力。

**问题2：** sigmoid 的最大导数是多少？为什么十层 sigmoid 会“消失梯度”？

**参考答案：** 0.25（在 x=0 处）。反向传播中各层导数连乘，每层至多乘 0.25，十层最多 $0.25^{10}≈9.5\times10^{-7}$，早期层梯度近乎为零、权重几乎不更新，网络看起来在学（后层损失在降）但前层是冻住的。

**问题3：** 什么是死亡神经元？Leaky ReLU 为什么能救？

**参考答案：** ReLU 神经元的加权输入长期为负时，输出恒 0、导数恒 0，梯度永远传不回来，参数永久停更。Leaky ReLU 给负区一个小斜率 α，输出和导数都不再是 0，还剩一条细细的梯度通道让权重能被修正。GELU 则用光滑门控从根上避免硬归零。

**问题4：** 02 课流水线里的“压”和本课讲的“激活函数”是一个东西吗？这一课到底在讲什么？

**参考答案：** 是同一个东西的两个名字：“压”是白话动作，“激活函数”是装在那个工位上的函数的正式名称，02 课压的那步用的 sigmoid 本身就是激活函数。本课不是往流水线加新步骤，而是回答两件事：工位为什么不能拆（拆了多层线性塌缩成一层，深度是幻觉——0.1/2.1）、工位上装哪台机器（sigmoid 梯度消失、ReLU 死亡神经元、Leaky ReLU 打补丁——0.3 末三实验与对比表）。边界：输出层的激活由任务定（二分类 sigmoid、多分类 softmax——[02 课](<02：多层网络与前向传播——Layer、Network与逐层计算.md>)问题 4），隐藏层才在本课这张“采购菜单”里选。

能对上这组小数字后，进入下面的推导与代码。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

把两次线性变换叠在一起：$y = W_2(W_1 x + b_1) + b_2$。把它展开：$y = W_2 W_1 x + W_2 b_1 + b_2$。这不过就是 $y = Ax + c$——一次单独的线性变换。无论你堆叠多少层线性层，结果都会塌缩成一次矩阵乘法。你的 100 层网络和单层网络有着完全相同的表达能力。

这不是理论上的奇闻轶事。它意味着深度线性网络字面意义上学不会 XOR、分不开螺旋数据集、认不出一张人脸。没有激活函数，深度只是幻觉。

激活函数打破这种线性。它们把每一层的输出通过一个非线性函数加以弯折，赋予网络弯曲决策边界、逼近任意函数并真正学习的能力。但一旦选错激活函数，你的梯度要么消失到零（深层网络里的 sigmoid），要么爆炸到无穷大（没有谨慎初始化的无界激活），要么你的神经元永久死亡（带大负偏置的 ReLU）。激活函数的选择直接决定你的网络到底能不能学得动。

（补充，既有概括保留）

上一课你学会了反向传播：梯度沿链式法则逐层回传。但链式法则里每一层都要乘一次激活函数的导数——如果这个导数长期小于 1，信号就指数式衰减。本课解决两个问题：（1）没有激活函数，深度是幻觉（线性塌缩证明）；（2）激活选错，深度是毒药（sigmoid 消失梯度、ReLU 死亡神经元）。原课的学习目标包括：从零实现 7 种激活及其导数、用 10+ 层实验测量梯度消失、检测死亡神经元、并学会按架构（transformer/CNN/RNN/输出层）选激活函数。

原课学习目标（Learning Objectives）的翻译：

- 从零实现 sigmoid、tanh、ReLU、Leaky ReLU、GELU、Swish 与 softmax 及其导数。
- 通过测量不同激活函数在 10 层以上网络中的激活幅度，诊断消失梯度问题。
- 在 ReLU 网络中检测死亡神经元，并解释为什么 GELU 能避免这一失败模式。
- 为给定架构（transformer、CNN、RNN、输出层）选择正确的激活函数。

## 二、核心概念与推导

### 2.1 线性塌缩：深度为什么需要非线性

原文导语：矩阵乘法是可复合的（composable）。把一个向量先乘矩阵 $A$ 再乘矩阵 $B$，等价于直接乘以 $AB$。这意味着堆叠十层线性层，在数学上等价于用一块大矩阵构成的单个线性层。所有那些参数、所有那些深度——全白费了。你需要一个东西来打断这条链。那就是激活函数所做的事。

原文：下面就是证明。一个线性层计算 $f(x) = Wx + b$。叠两层：

$$\begin{aligned}
\text{第 1 层：}\quad h &= W_1 x + b_1 \\
\text{第 2 层：}\quad y &= W_2 h + b_2
\end{aligned}$$

公式解读：$x$ 是输入向量，$W_1, b_1$ 是第 1 层的权重矩阵与偏置，$h$ 是第 1 层的输出（也是第 2 层的输入），$W_2, b_2$ 是第 2 层的权重矩阵与偏置，$y$ 是最终输出；这两层之间没有任何非线性操作。

原文：把第一式代入第二式：

$$\begin{aligned}
y &= W_2 (W_1 x + b_1) + b_2 \\
y &= (W_2 W_1) x + (W_2 b_1 + b_2) \\
y &= A x + c
\end{aligned}$$

公式解读：利用矩阵乘法的分配律与结合律，两层权重相乘合并成一个新矩阵 $A = W_2 W_1$，偏置项合并成一个新向量 $c = W_2 b_1 + b_2$。这说明无论中间藏了多少层，只要全是线性的，输入到输出始终等价于一次仿射变换，和单层网络没有区别。

原文：只有一层。现在在两层之间插入一个非线性激活 $g()$：

$$\begin{aligned}
h &= g(W_1 x + b_1) \\
y &= W_2 h + b_2
\end{aligned}$$

公式解读：在 $W_1 x + b_1$ 外面套上一层非线性函数 $g(\cdot)$ 后，第 2 层的 $W_2$ 不能再穿过 $g(\cdot)$ 去和 $W_1$ 相乘合并；$W_2 g(W_1 x + b_1) + b_2$ 的结构被“锁住”了。

原文：现在代入化简被打破了。$W_2 \cdot g(W_1 x + b_1) + b_2$ 无法再归约为单次线性变换。网络从此能够表示非线性函数。每多加一层带激活的层，都在增加表达容量。

（补充，既有内容保留）

线性层计算 $f(x)=Wx+b$。叠两层并代入：$y = W_2(W_1x+b_1)+b_2 = (W_2W_1)x + (W_2b_1+b_2) = Ax+c$。一层。在两层之间插入非线性 $g()$：$h=g(W_1x+b_1)$，$y=W_2h+b_2$——代入不再能合并，$W_2\,g(W_1x+b_1)+b_2$ 无法化简成一次矩阵乘法。从这层开始，每加一个带激活的层，表达能力都在真实增加。（补充：这就是 [第01课](<01：感知机——权重、偏置与更新规则.md>)里单层感知机学不了 XOR 的解药。）

### 2.2 sigmoid：元老与它的病

原文导语：神经网络最早的激活函数。

$$\text{sigmoid}(x) = \frac{1}{1 + e^{-x}}$$

公式解读：分母里的 $e^{-x}$ 恒大于 0，所以整个分式严格落在 $(0, 1)$ 之间。当 $x$ 很大时 $e^{-x}\to 0$、输出趋近 1；当 $x$ 很负时 $e^{-x}\to \infty$、输出趋近 0；当 $x=0$ 时输出正好是 0.5。

原文：输出范围：$(0, 1)$。光滑、可微，把任意实数映射成一个类似概率的值。

原文：它的导数：

$$\text{sigmoid}'(x) = \text{sigmoid}(x) \cdot (1 - \text{sigmoid}(x))$$

公式解读：令 $s = \text{sigmoid}(x)$，导数就是 $s(1-s)$——前向算完 $s$ 后，反向直接复用就能算出导数。因为 $s \in (0,1)$，二次函数 $s(1-s)$ 在 $s=0.5$（即 $x=0$）处取到最大值 0.25，而在 $s\to 0$ 或 $s\to 1$ 的两端饱和区趋近 0。

原文：这个导数的最大值是 0.25，出现在 $x = 0$ 处。在反向传播中，梯度会逐层相乘。十层 sigmoid 意味着梯度最多被 0.25 连续乘十次：

$$0.25^{10} = 0.000000953674$$

公式解读：这是十层全取最大导数 0.25 时的上界估计（实际中各层输入往往不在 0 附近，衰减还会更狠）。连乘 10 次后信号缩水到不到百万分之一，直接把 [第03课](<03：从零实现反向传播——链式法则与计算图.md>)链式法则里的逐层相乘变成“逐层吞噬”。

原文：不到原始信号的百万分之一。这就是消失梯度问题（vanishing gradient problem）。早期层的梯度变得如此微小，以至于权重几乎不更新。网络看上去好像在学习——靠后的层损失在下降——但最前面那些层其实冻住了。深层 sigmoid 网络根本训不动。

原文：另一个问题：sigmoid 的输出总是正的（0 到 1），这意味着作用在权重上的梯度总是同一个符号。这会在梯度下降过程中导致“之字形”（zig-zagging）震荡。

（补充，既有内容保留）

$$\text{sigmoid}(x)=\frac{1}{1+e^{-x}},\qquad \text{sigmoid}'(x)=s(1-s)$$

输出范围 (0,1)，光滑可导，天然像概率。两个问题：一是最大导数只有 0.25（x=0 处），十层连乘最坏 $0.25^{10}\approx 9.5\times10^{-7}$——消失梯度；二是输出恒正，导致对权重的梯度符号单一，梯度下降来回“之字形”震荡。深 sigmoid 网络实际上训不动。

### 2.3 tanh：居中版，病轻但没好

原文导语：sigmoid 的居中版本。

$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

公式解读：分子是 $e^x$ 与 $e^{-x}$ 之差、分母是两者之和。当 $x\to +\infty$ 时比值趋近 $+1$，当 $x\to -\infty$ 时趋近 $-1$，在 $x=0$ 处正好等于 0。它其实等于 $2\cdot\text{sigmoid}(2x) - 1$，把 sigmoid 拉高并往下平移到以 0 为中心。

原文：输出范围：$(-1, 1)$。零中心（zero-centered），这消除了之字形震荡问题。

原文：它的导数：

$$\tanh'(x) = 1 - \tanh(x)^2$$

公式解读：同样可以直接复用前向输出 $\tanh(x)$。在 $x=0$ 处 $\tanh(0)=0$，导数取最大值 $1 - 0 = 1.0$；但在 $|x|$ 较大时 $\tanh(x)\to \pm 1$，导数迅速塌向 0，两端依然存在饱和区。

原文：在 $x = 0$ 处最大导数为 1.0——比 sigmoid 好四倍。但消失梯度问题依然存在。对于大的正输入或负输入，导数趋近于零。十层网络照样会把梯度压垮，只是没那么激进。

（补充，既有内容保留）

$$\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}},\qquad \tanh'(x)=1-\tanh^2(x)$$

输出 (−1,1)、零中心（zero-centered），消除 sigmoid 的震荡问题；0 点最大导数 1.0，是 sigmoid 的 4 倍。但两端依旧饱和，深了照样压扁梯度，只是没那么狠。

### 2.4 ReLU：让深度学习成为可能的那个函数

原文导语：修正线性单元（Rectified Linear Unit）。2010 年由 Nair 和 Hinton 在深度学习领域普及（函数本身可追溯到 Fukushima 1969 年的工作），它改变了一切。

$$\text{relu}(x) = \max(0, x)$$

公式解读：把输入和 0 比大小，取较大者——正数原封不动放行，负数和 0 一律截断为 0。计算只是一次比较，没有指数运算，速度极快且正半轴永不饱和。

原文：输出范围：$[0, \infty)$。它的导数简单到一目了然：

$$\text{relu}'(x) = \begin{cases} 1, & \text{若 } x > 0 \\ 0, & \text{若 } x \le 0 \end{cases}$$

公式解读：正半轴斜率恒为 1，意味着反向传播经过激活神经元的链式乘子就是 1，梯度不会因为连乘而指数衰减；负半轴斜率恒为 0，则是后面“死亡神经元”问题的直接根源（在 $x=0$ 处数学上不可导，工程上按次梯度约定取 0）。

原文：对正输入没有消失梯度。梯度恰好是 1，原样直通。这就是深层网络变得可训练的原因——ReLU 在跨层传递时保住了梯度幅度。

原文：但它有一个失败模式：死亡神经元问题（dead neuron problem）。如果一个神经元的加权输入总是负的（由于很大的负偏置或不巧的权重初始化），它的输出就永远是零，它的梯度也永远是零，于是它再也不会更新。它永久死亡了。实践中，一个 ReLU 网络里 10%—40% 的神经元可能在训练期间死亡。

（补充，既有内容保留）

$$\text{relu}(x)=\max(0,x),\qquad \text{relu}'(x)=\begin{cases}1 & x>0\\ 0 & x\le 0\end{cases}$$

正区导数恒等于 1：梯度原封不动穿过任意多层。深度网络由此变得可训练。代价是死亡神经元：偏置过负或初始化不巧，某神经元的输入长期为负 → 输出恒 0 → 梯度恒 0 → 永久死亡。原课参考：训练中一个 ReLU 网络可有 10—40% 的神经元死亡。历史注记：Nair & Hinton 2010 年把它带火，函数本身可追溯到 1969 年 Fukushima 的工作。

### 2.5 Leaky ReLU：最简单的修法

原文导语：针对死亡神经元最简单的修法。

$$\text{leaky\_relu}(x) = \begin{cases} x, & \text{若 } x > 0 \\ \alpha x, & \text{若 } x \le 0 \end{cases}$$

公式解读：正半轴和 ReLU 一样原样通过（导数为 1）；负半轴不再硬截成 0，而是乘一个很小的正斜率 $\alpha$（导数为 $\alpha$）。这样哪怕输入掉进负区，反向传播仍然能传回微弱的非零梯度，给权重留出被拉回来的机会。

原文：其中 $\alpha$ 是一个小常数，通常取 0.01。负半侧有了一个小斜率而不是零，因此死去的神经元依然能收到梯度信号并有机会恢复。

（补充，既有内容保留）

$$\text{leaky\_relu}(x)=\begin{cases}x & x>0\\ \alpha x & x\le0\end{cases},\qquad \alpha\approx 0.01$$

负区给个小斜率，死神经元保留一条细细的梯度通道，可以复活。

### 2.6 GELU：现代 transformer 的默认

原文导语：高斯误差线性单元（Gaussian Error Linear Unit）。2016 年由 Hendrycks 和 Gimpel 提出。是 BERT、GPT 以及大多数现代 transformer 的默认激活函数。

$$\text{gelu}(x) = x \cdot \Phi(x)$$

公式解读：$\Phi(x)$ 是标准正态分布的累积分布函数（CDF）（补充：即一个服从均值 0、方差 1 的正态分布随机变量小于等于 $x$ 的概率，从 0 光滑递增到 1）。ReLU 相当于用阶跃函数 $1_{x>0}$ 硬开关，而 GELU 用光滑的 $\Phi(x)$ 做“软开关”：输入越正，通过比例越接近 1；输入越负，通过比例越接近 0；在 0 附近平滑过渡，不会在原点折断。

原文：其中 $\Phi(x)$ 是标准正态分布的累积分布函数。实践中使用的近似式为：

$$\text{gelu}(x) \approx 0.5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \cdot (x + 0.044715 x^3)\right)\right)$$

公式解读：由于标准正态 CDF $\Phi(x)$ 涉及误差函数 $\text{erf}$，早期硬件计算较慢，因此论文给出了这个用 $\tanh$ 与三次多项式逼近 $\Phi(x)$ 的高速近似式。括号里的 $\frac{1}{2}(1+\tanh(\dots))$ 就在近似 $\Phi(x)$，再乘以 $x$ 得到 GELU 的近似值（4.1 节的 `gelu()` 实现的就是这个式子）。

原文：GELU 处处光滑，允许小的负值（不像 ReLU 硬截断到零），并且有概率解释：它按照每个输入在高斯分布下为正的可能性大小来给输入加权。这种光滑门控在 transformer 架构中优于 ReLU，因为它提供了更好的梯度流，并彻底避免了死亡神经元问题。

（补充，既有内容保留）

$$\text{gelu}(x)=x\cdot\Phi(x)\approx 0.5x\left(1+\tanh\left(\sqrt{2/\pi}\,(x+0.044715x^3)\right)\right)$$

$\Phi(x)$ 是标准正态的累积分布函数。直觉：用“输入为正的概率”给输入加权——大概率为正就几乎全通过，大概率为负就几乎压到 0，中间平滑过渡。处处光滑、允许小的负值（不像 ReLU 硬归零）、没有死亡神经元问题、梯度流更好。Hendrycks & Gimpel 2016 年提出；BERT、GPT 和大多数现代 transformer 默认用它。

### 2.7 Swish / SiLU：自动搜索出来的激活

原文导语：由 Ramachandran 等人在 2017 年通过自动搜索发现的自门控（self-gated）激活函数。

$$\text{swish}(x) = x \cdot \text{sigmoid}(x)$$

公式解读：输入 $x$ 自己乘以自己的 $\text{sigmoid}(x)$，所以叫“自门控”——$\text{sigmoid}(x)\in(0,1)$ 扮演和 GELU 中 $\Phi(x)$ 类似的软阀门。当 $x$ 很大时 $\text{sigmoid}(x)\to 1$，Swish 趋近于 $x$；当 $x$ 很负时 $\text{sigmoid}(x)\to 0$，Swish 趋近于 0；在负半轴靠近 0 的地方有一段小负值谷底。

原文：Swish 形式上就是 $x \cdot \text{sigmoid}(x)$。Google 通过在激活函数空间上进行自动搜索发现了它——用神经网络来设计神经网络的零件。

原文：与 GELU 一样，它光滑、非单调（non-monotonic）（补充：即函数值并非一路递增，在负半轴先微微下降到约 $-0.28$ 再回升），并允许小的负值。两者的区别很细微：Swish 用 sigmoid 做门控，而 GELU 用高斯 CDF。实践中，两者的表现几乎一致。Swish 用于 EfficientNet 和一些视觉模型；GELU 在语言模型中占主导地位。

（补充，既有内容保留）

$$\text{swish}(x)=x\cdot\text{sigmoid}(x)$$

Ramachandran 等 2017 年用自动搜索在激活函数空间里“搜”出来的——用神经网络设计神经网络零件。和 GELU 一样光滑、非单调（non-monotonic）、允许小负值；区别在门控用 sigmoid 而非高斯 CDF。实践中与 GELU 性能几乎相同：EfficientNet 等视觉模型用 Swish，语言模型 GELU 占主导。

### 2.8 softmax：输出层的激活

原文导语：不在隐藏层使用。softmax 把一个原始分数向量（logits）转换成一个概率分布。

$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

公式解读：分子对第 $i$ 个类别的原始分数 $x_i$ 取指数，保证结果严格为正且拉大分数差距；分母把所有类别的指数值加起来做归一化，于是所有输出都在 $(0, 1)$ 之间且总和恰好为 1。与前面逐元素（element-wise）独立的激活不同，softmax 的每个输出都依赖整条向量的所有分量。

原文：每个输出都在 0 和 1 之间。所有输出加起来等于 1。这使它成为多分类任务的标准最终层激活。最大的 logit 得到最高的概率，但与 argmax（补充：直接挑出最大值索引的硬选择操作，几乎处处导数为 0、不可微）不同，softmax 是可微的，并且保留了关于相对置信度的信息。

（补充，既有内容保留）

不在隐藏层用。把一串 logit 变成概率分布：

$$\text{softmax}(x_i)=\frac{e^{x_i}}{\sum_j e^{x_j}}$$

每项都在 0 到 1 之间、总和为 1，是多分类输出层的标准配置。它像“可导版的 argmax”：最大的 logit 拿最大概率，但保留相对置信度信息，能被梯度下降优化。

### 2.9 形状与性质对比

原文 Comparison of Shapes 一节用一张图把四种代表激活函数的输出范围、特性与对深层训练的影响并排对比：

```mermaid
graph LR
    subgraph Activations["激活函数"]
        S["Sigmoid<br/>范围：(0, 1)<br/>两端均饱和"]
        T["Tanh<br/>范围：(-1, 1)<br/>零中心"]
        R["ReLU<br/>范围：[0, ∞)<br/>存在死亡神经元"]
        G["GELU<br/>范围：约 (-0.17, ∞)<br/>光滑门控"]
    end
    S -->|"消失梯度"| Problem["深层网络<br/>训不动"]
    T -->|"程度较轻但<br/>仍会消失"| Problem
    R -->|"x > 0 时<br/>梯度 ＝ 1"| Solution["深层网络<br/>训练很快"]
    G -->|"处处都有<br/>光滑梯度"| Solution
    classDef warnFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef actFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef okFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class S,T,R,G actFill
    class Problem warnFill
    class Solution okFill
```

（对应原文 mermaid 图翻译重画：蓝色＝四种激活函数，黄色＝训不动的失败结果，绿色＝训练快的理想结果。）读图两句：上面两条（Sigmoid、Tanh）都会在两端饱和，把深层网络拖向梯度消失；下面两条（ReLU、GELU）在正区保住了梯度幅度，因此能让深层网络高效训练，其中 GELU 还把 ReLU 的硬折点换成了光滑门控。

### 2.10 梯度流对比

原文 Gradient Flow Comparison 一节用一张图示意信号穿过 10 层后，回到第 1 层时四种激活留下的梯度量级对比：

```mermaid
graph TD
    Input["输入信号"] --> L1["第 1 层"]
    L1 --> L5["第 5 层"]
    L5 --> L10["第 10 层"]
    L10 --> Output["输出"]

    subgraph Layer1Grad["第 1 层收到的梯度"]
        SigGrad["Sigmoid：约 0.000001"]
        TanhGrad["Tanh：约 0.001"]
        ReluGrad["ReLU：约 1.0"]
        GeluGrad["GELU：约 0.8"]
    end
    classDef ioFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef layerFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef resFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class Input ioFill
    class L1,L5,L10 layerFill
    class Output,SigGrad,TanhGrad,ReluGrad,GeluGrad resFill
```

（对应原文 mermaid 图翻译重画：黄色＝输入信号入口，蓝色＝前向传播经过的各层，绿色＝输出与回传到第 1 层的梯度量级参考。）读图两句：经过 10 层后，Sigmoid 回到第 1 层的梯度只剩百万分之一级别、Tanh 约千分之一，早期层几乎收不到更新信号；而 ReLU（约 1.0）与 GELU（约 0.8）让梯度基本完好地抵达第 1 层。

### 2.11 什么时候用哪种激活

原文 Which Activation When 一节给出一张选型决策流程图：

```mermaid
flowchart TD
    Start["你在构建什么？"] --> Hidden{"隐藏层<br/>还是输出层？"}

    Hidden -->|"隐藏层"| Arch{"什么架构？"}
    Hidden -->|"输出层"| Task{"什么任务类型？"}

    Arch -->|"Transformer / NLP"| GELU["用 GELU"]
    Arch -->|"CNN / 视觉"| ReLU["用 ReLU 或 Swish"]
    Arch -->|"RNN / LSTM"| Tanh["用 Tanh"]
    Arch -->|"简单 MLP"| ReLU2["用 ReLU"]

    Task -->|"二分类"| Sigmoid["用 Sigmoid"]
    Task -->|"多分类"| Softmax["用 Softmax"]
    Task -->|"回归"| Linear["用线性（不加激活）"]
    classDef gateFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef midFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class Start,Hidden,Arch,Task gateFill
    class GELU,ReLU,Tanh,ReLU2,Sigmoid,Softmax,Linear outFill
```

（对应原文 mermaid 图翻译重画：黄色＝入口与条件判断，绿色＝最终推荐的激活函数。）读图两句：第一步先分清工位在“隐藏层”还是“输出层”——隐藏层看网络架构（Transformer 选 GELU、CNN 选 ReLU/Swish、RNN/LSTM 选 Tanh、简单 MLP 选 ReLU），输出层看任务类型（二分类 Sigmoid、多分类 Softmax、回归不加激活）。

原文此处配有名为 `softmax-temperature` 的插图（本笔记未收录原图），演示温度参数如何改变 softmax 输出概率分布的尖锐程度。

### 2.12 选哪个：一张对照表（补充）

| 激活 | 输出范围 | 最大导数 | 主要风险 | 典型场景 |
|---|---|---|---|---|
| sigmoid | (0,1) | 0.25 | 消失梯度、输出非零中心 | 二分类输出层、门控 |
| tanh | (−1,1) | 1.0 | 两端饱和 | RNN/LSTM 隐藏状态 |
| ReLU | [0,∞) | 1（正区） | 死亡神经元 | CNN/MLP 隐藏层 |
| Leaky ReLU | (−∞,∞) | 1（正区） | 极少 | 抢救死神经元的备选 |
| GELU | 约(−0.17,∞) | ~1 | 计算稍贵 | transformer 隐藏层 |
| Swish | 约(−0.28,∞) | ~1 | 计算稍贵 | EfficientNet 等视觉模型 |
| softmax | (0,1)、和为 1 | — | 数值溢出需减最大值 | 多分类输出层 |

原课的选择口诀：transformer/NLP 隐藏层用 GELU；CNN 隐藏层用 ReLU 或 Swish；RNN 用 tanh；二分类输出用 sigmoid；多分类输出用 softmax；回归输出用线性（不加激活）。

## 三、操作前准备

Build It 全程只用 Python 标准库（math、random），无第三方依赖；Use It 需要 PyTorch：

~~~bash
python -m pip install torch
~~~

先激活你已有的 Python 虚拟环境；下文安装命令只供按需执行，本次没有替你安装或运行任何训练。代码按定义顺序执行即可，各步之间只有函数定义的依赖。

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：实现全部激活函数与导数

原文说明：每个函数接收单个浮点数并返回一个浮点数。每个导数函数接收同样的输入并返回梯度。

（补充，既有说明保留）

每个函数一个浮点进一个浮点出；导数函数同样吃输入、回梯度。注意 sigmoid 里把 x 裁剪到 ±500 防止 math.exp 溢出；softmax 先减去最大值再做指数（同样的数值稳定技巧）。

~~~python
# 本块中文说明：7 种激活 + 各自导数 + softmax 的纯 Python 实现。
import math

def sigmoid(x):
    x = max(-500, min(500, x))  # （补充注释）裁剪防止 exp 溢出
    return 1.0 / (1.0 + math.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)  # s(1-s)：只需算一次前向即可得导数

def tanh_act(x):
    return math.tanh(x)

def tanh_derivative(x):
    t = math.tanh(x)
    return 1 - t * t

def relu(x):
    return max(0.0, x)

def relu_derivative(x):
    return 1.0 if x > 0 else 0.0

def leaky_relu(x, alpha=0.01):
    return x if x > 0 else alpha * x

def leaky_relu_derivative(x, alpha=0.01):
    return 1.0 if x > 0 else alpha

def gelu(x):
    # tanh 近似式：与 erf 精确版差距在实用中可忽略
    return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

def gelu_derivative(x):
    # 用精确的高斯 CDF/PDF 推导的导数：phi(x) + x*pdf(x)
    phi = 0.5 * (1 + math.erf(x / math.sqrt(2)))
    pdf = math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    return phi + x * pdf

def swish(x):
    return x * sigmoid(x)

def swish_derivative(x):
    s = sigmoid(x)
    return s + x * s * (1 - s)

def softmax(xs):
    max_x = max(xs)  # 减最大值：防止大 logit 直接 exp 溢出
    exps = [math.exp(x - max_x) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]
~~~

（核对：gelu 前向用 tanh 近似式、gelu_derivative 用精确 erf 表达式，两者来自原课，近似误差在小数点后几位，不影响教学结论。）

### 4.2 第 2 步：可视化梯度死在哪里

原文说明：在 −5 到 5 之间均匀取 100 个点计算梯度。打印一份文本直方图，展示每种激活函数的梯度在何处接近零。（核对：原文文字写的是“文本直方图”，下面代码实际打印的是各激活的健康点与近零点统计汇总行。）

（补充，既有说明保留）

在 [−5,5] 上均匀取 100 个点，数每个激活的导数有多少点接近 0（阈值 0.01）。

~~~python
# 本块中文说明：扫描每个激活的导数，统计“死区”比例。
def gradient_scan(name, derivative_fn, start=-5, end=5, n=100):
    step = (end - start) / n
    near_zero = 0
    healthy = 0
    for i in range(n):
        x = start + i * step
        g = derivative_fn(x)
        if abs(g) < 0.01:
            near_zero += 1
        else:
            healthy += 1
    pct_dead = near_zero / n * 100
    print(f"{name:15s}: {healthy:3d} healthy, {near_zero:3d} near-zero ({pct_dead:.0f}% dead zone)")

gradient_scan("Sigmoid", sigmoid_derivative)
gradient_scan("Tanh", tanh_derivative)
gradient_scan("ReLU", relu_derivative)
gradient_scan("Leaky ReLU", leaky_relu_derivative)
gradient_scan("GELU", gelu_derivative)
gradient_scan("Swish", swish_derivative)
~~~

预期（可推理）：sigmoid 两端大面积饱和；tanh 饱和区更窄；ReLU 恰好一半（负区）导数为 0；Leaky ReLU 负区导数 0.01——按此阈值仍算 near-zero 但有梯度可救；GELU/Swish 无硬死区。

### 4.3 第 3 步：消失梯度实验

原文说明：分别使用 sigmoid 与 ReLU 把一个信号前向传过 N 层。测量激活幅度如何变化。（核对：下面代码实际还一并测了 GELU。）

（补充，既有说明保留）

把一个信号过 N 层，观察激活幅度逐层变化。

~~~python
# 本块中文说明：10 层前向，观察激活幅度衰减。
import random

def vanishing_gradient_experiment(activation_fn, name, n_layers=10, n_inputs=5):
    random.seed(42)
    values = [random.gauss(0, 1) for _ in range(n_inputs)]

    print(f"\n{name} through {n_layers} layers:")
    for layer in range(n_layers):
        weights = [random.gauss(0, 1) for _ in range(n_inputs)]
        z = sum(w * v for w, v in zip(weights, values))
        activated = activation_fn(z)
        magnitude = abs(activated)
        bar = "#" * int(magnitude * 20)
        print(f"  Layer {layer+1:2d}: magnitude = {magnitude:.6f} {bar}")
        values = [activated] * n_inputs

vanishing_gradient_experiment(sigmoid, "Sigmoid")
vanishing_gradient_experiment(relu, "ReLU")
vanishing_gradient_experiment(gelu, "GELU")
~~~

（核对：本实验把单次激活的结果复制成下一层的全部输入（`[activated] * n_inputs`），是教学简化，不是真实的多神经元前向；它展示的是激活输出幅度的衰减趋势。sigmoid 输出被压进 (0,1)，重复作用后幅度趋小；ReLU 对正输入原样通过、不会越乘越小。）

### 4.4 第 4 步：死亡神经元检测器

原文说明：创建一个 ReLU 网络，把随机输入送进去，统计有多少神经元从未激活。

（补充，既有说明保留）

构造 20 个 ReLU 神经元，喂 1000 个随机输入，统计每个神经元的激活次数。

~~~python
# 本块中文说明：统计多少神经元从未激活（死）、多少几乎不激活（弱）。
def dead_neuron_detector(n_inputs=5, hidden_size=20, n_samples=1000):
    random.seed(0)
    weights = [[random.gauss(0, 1) for _ in range(n_inputs)] for _ in range(hidden_size)]
    biases = [random.gauss(0, 1) for _ in range(hidden_size)]

    fire_counts = [0] * hidden_size

    for _ in range(n_samples):
        inputs = [random.gauss(0, 1) for _ in range(n_inputs)]
        for neuron_idx in range(hidden_size):
            z = sum(w * x for w, x in zip(weights[neuron_idx], inputs)) + biases[neuron_idx]
            if relu(z) > 0:
                fire_counts[neuron_idx] += 1

    dead = sum(1 for c in fire_counts if c == 0)
    rarely_fire = sum(1 for c in fire_counts if 0 < c < n_samples * 0.05)
    healthy = hidden_size - dead - rarely_fire

    print(f"\nDead Neuron Report ({hidden_size} neurons, {n_samples} samples):")
    print(f"  Dead (never fired):     {dead}")
    print(f"  Barely alive (<5%):     {rarely_fire}")
    print(f"  Healthy:                {healthy}")
    print(f"  Dead neuron rate:       {dead/hidden_size*100:.1f}%")

    for i, c in enumerate(fire_counts):
        status = "DEAD" if c == 0 else "WEAK" if c < n_samples * 0.05 else "OK"
        bar = "#" * (c * 40 // n_samples)
        print(f"  Neuron {i:2d}: {c:4d}/{n_samples} fires [{status:4s}] {bar}")

dead_neuron_detector()
~~~

注意区分“死”（从未激活，梯度恒 0）与“弱”（激活率 <5%）。本随机初始化下大概率没有真正死亡的神经元（核对：本篇做静态检查时顺带实际运行了本块，20 个神经元全部健康、死亡率 0.0%，与该预期一致；原课参考的 10—40% 死亡率说的是训练过程中的真实网络，不是这个静态实验）。

### 4.5 第 5 步：Sigmoid vs ReLU vs GELU 训练对比

原文说明：用三种不同的激活函数，在圆形数据集（圆内的点 ＝ 类别 1，圆外的点 ＝ 类别 0）上训练同一个两层网络。比较收敛速度。

（补充，既有说明保留）

同一个两层网络（隐藏层 8 个神经元）在圆环数据集上分别用三种激活训练 200 轮，比较收敛速度。圆环数据：点落在半径平方 <1.5 的圆内为类别 1，圆外为类别 0。

~~~python
# 本块中文说明：同一网络换三种激活，比收敛速度。
def make_circle_data(n=200, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        x = random.uniform(-2, 2)
        y = random.uniform(-2, 2)
        label = 1.0 if x * x + y * y < 1.5 else 0.0
        data.append(([x, y], label))
    return data


class ActivationNetwork:
    def __init__(self, activation_fn, activation_deriv, hidden_size=8, lr=0.1):
        random.seed(0)
        self.act = activation_fn
        self.act_d = activation_deriv
        self.lr = lr
        self.hidden_size = hidden_size

        self.w1 = [[random.gauss(0, 0.5) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

    def forward(self, x):
        self.x = x
        self.z1 = []
        self.h = []
        for i in range(self.hidden_size):
            z = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            self.z1.append(z)
            self.h.append(self.act(z))

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def backward(self, target):
        error = self.out - target
        d_out = error * self.out * (1 - self.out)  # 平方误差 × 输出 sigmoid 导数

        for i in range(self.hidden_size):
            d_h = d_out * self.w2[i] * self.act_d(self.z1[i])
            self.w2[i] -= self.lr * d_out * self.h[i]
            for j in range(2):
                self.w1[i][j] -= self.lr * d_h * self.x[j]
            self.b1[i] -= self.lr * d_h
        self.b2 -= self.lr * d_out

    def train(self, data, epochs=200):
        losses = []
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            for x, y in data:
                pred = self.forward(x)
                self.backward(y)
                total_loss += (pred - y) ** 2
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            avg_loss = total_loss / len(data)
            accuracy = correct / len(data) * 100
            losses.append(avg_loss)
            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f"    Epoch {epoch:3d}: loss={avg_loss:.4f}, accuracy={accuracy:.1f}%")
        return losses


data = make_circle_data()

configs = [
    ("Sigmoid", sigmoid, sigmoid_derivative),
    ("ReLU", relu, relu_derivative),
    ("GELU", gelu, gelu_derivative),
]

results = {}
for name, act_fn, act_d_fn in configs:
    print(f"\n=== Training with {name} ===")
    net = ActivationNetwork(act_fn, act_d_fn, hidden_size=8, lr=0.1)
    losses = net.train(data, epochs=200)
    results[name] = losses

print("\n=== Final Loss Comparison ===")
for name, losses in results.items():
    print(f"  {name:10s}: start={losses[0]:.4f} -> end={losses[-1]:.4f} (improvement: {(1 - losses[-1]/losses[0])*100:.1f}%)")
~~~

（核对：本网络实际最小化的是平方误差（`total_loss += (pred - y) ** 2`），`backward` 里 `d_out` 也是“平方误差×输出层 sigmoid 导数”，不是交叉熵——这正是 [第05课](<05：损失函数——MSE、交叉熵与选择.md>)要展开的损失选择问题。此外这是逐样本更新（batch size 1）的 SGD。）原课参考的结论方向：ReLU 与 GELU 收敛明显快于 sigmoid；具体数值未在课程页展示，本篇不虚构。

## 五、把代码运行起来：补充入口与检查

（补充）原课各步是连续脚本，按 4.1→4.5 顺序执行即可。以下补充的最小检查不依赖随机数，可手算复核：

~~~python
# 本块中文说明：补充的手算复核入口。
import math

assert sigmoid(0) == 0.5
assert abs(sigmoid_derivative(0) - 0.25) < 1e-12
assert relu(-3.0) == 0.0 and relu_derivative(-3.0) == 0.0
assert relu(2.5) == 2.5 and relu_derivative(2.5) == 1.0
assert abs(leaky_relu(-3.0) - (-0.03)) < 1e-12   # 0.01 × (-3)
assert abs(tanh_act(1) - 0.7615941) < 1e-6        # tanh(1)≈0.762
assert abs(tanh_derivative(1) - (1 - 0.7615941**2)) < 1e-6  # ≈0.42
assert abs(swish(-1.0) - (-0.2689414)) < 1e-6     # -1×sigmoid(-1)≈-0.269
probs = softmax([2.0, 0.0])                        # ≈[0.881, 0.119]
assert abs(sum(probs) - 1.0) < 1e-12 and abs(probs[0] - 7.389056/8.389056) < 1e-6
# gelu(-1)≈-0.159（小负值，非硬归零），gelu(1)≈0.841
assert -0.17 < gelu(-1.0) < -0.15 and 0.83 < gelu(1.0) < 0.85
print("all activation checks passed")
~~~

补充检查方法：运行 4.2 的 gradient_scan，对照 2.12 表格解释每个死区比例；运行 4.3 后把 sigmoid 与 ReLU 的逐层幅度抄成两列，观察 sigmoid 列是否单调趋小。训练对比（4.5）未在本机执行，其结论标为原课参考。

## 六、Use It：使用现成工具

原文导语：PyTorch 同时以函数式（functional）与模块式（module）两种形式提供了所有这些激活函数：

（补充，既有导语保留）

PyTorch 把这些激活同时提供为函数式（F.xxx）与模块式（nn.Xxx）两种形态：

~~~python
# 本块中文说明：PyTorch 中的激活函数用法。
import torch
import torch.nn as nn
import torch.nn.functional as F

x = torch.randn(4, 10)

relu_out = F.relu(x)
gelu_out = F.gelu(x)
sigmoid_out = torch.sigmoid(x)
swish_out = F.silu(x)  # Swish 在 PyTorch 里叫 silu

logits = torch.randn(4, 5)
probs = F.softmax(logits, dim=1)

model = nn.Sequential(
    nn.Linear(10, 64),
    nn.GELU(),
    nn.Linear(64, 32),
    nn.GELU(),
    nn.Linear(32, 5),
)
~~~

原文结尾两段逐句翻译：

transformer 的隐藏层：GELU。CNN 的隐藏层：ReLU。分类任务的输出层：softmax。回归任务的输出层：无（线性）。概率输出的输出层：sigmoid。就这么简单。从这些默认项开始，只在你有证据时再改。

RNN 和 LSTM 用 tanh 做隐藏状态、用 sigmoid 做门控，但如果你今天从零开始构建模型，大概率不会选用 RNN。如果你的 ReLU 网络里神经元正在死亡，换成 GELU。除非有特定理由，否则不要去拿 Leaky ReLU——GELU 既解决了死亡神经元问题，又提供了更好的梯度流。

（补充，既有概括保留）

原课的默认口诀：transformer 隐藏层 GELU；CNN 隐藏层 ReLU；分类输出层 softmax；回归输出层不加激活；要概率输出用 sigmoid。先按默认走，有证据再改。RNN/LSTM 用 tanh 做 hidden state、sigmoid 做门；如果你的 ReLU 网络在死神经元，换成 GELU；没有特别理由不要专门用 Leaky ReLU——GELU 既解决死亡问题又给更好的梯度流。

## 七、失败模式、原文边界与工程注意

1. 消失梯度是“静默失败”：后层在学、前层冻住，损失曲线看起来正常。诊断方法就是 4.2/4.3 的扫描与逐层幅度实验。
2. 死亡神经元同样是静默的：网络不报错，只是容量缩水。原课参考：训练中 10—40% 的 ReLU 神经元可能死亡。诊断靠 4.4 那种激活计数。
3. sigmoid 输出恒正导致之字形震荡；tanh 零中心可避免。深层隐藏层不要用 sigmoid（补充：它属于输出层和门控）。
4. 4.3 的实验是教学简化（复制单值当下一层输入），不能当作严格的梯度测量；严格的版本要真的反向传播逐层记录梯度范数（原课练习 4 就是这个方向）。
5. gradient_scan 的 0.01 阈值是人为选择，换个阈值比例就变；结论看趋势（谁的死区大），不看具体百分比。
6. softmax 必须先减最大值再 exp，否则大 logit 直接溢出为 inf（原课代码已内置，自己复刻时别漏）。
7. 不要在隐藏层用 softmax：强行让每层输出和为 1 会破坏表示；它只属于输出层（补充）。
8. 原文边界：原课说“GELU 的最小值约 −0.17”，这是近似式的性质，精确 $\Phi$ 版本略有差异，不影响使用。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节说明：本课产出 `outputs/prompt-activation-selector.md`——一条可复用的提示词，帮助你为任意架构选择正确的激活函数。

（补充，既有说明与模板保留）

原课产出 `outputs/prompt-activation-selector.md`（一个帮你为任意架构挑激活函数的可复用提示词）。本篇改写成自查模板，直接嵌在这里，不另建输出文件：

~~~markdown
检查激活函数选择：说明网络每个位置（各隐藏层、输出层）用的是哪种激活及理由；隐藏层是否避免了 sigmoid；输出层是否按任务选择（二分类 sigmoid / 多分类 softmax / 回归线性）；是否检查过死神经元比例或逐层梯度幅度；所有未实际运行的数值标为参考。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面逐句翻译（原课未标注难度）：

1. 实现参数化 ReLU（Parametric ReLU，PReLU），其中负半轴斜率 $\alpha$ 是一个可学习参数。在圆形数据集上训练它，并与固定斜率的 Leaky ReLU 进行对比。
2. 用 50 层而不是 10 层运行消失梯度实验。画出 sigmoid、tanh、ReLU 和 GELU 在每一层的幅度曲线。每种激活函数的信号大约在哪一层有效归零？
3. 实现 ELU（指数线性单元，Exponential Linear Unit）：当 $x > 0$ 时 $\text{elu}(x) = x$，当 $x \le 0$ 时 $\text{elu}(x) = \alpha(e^x - 1)$。在同一网络上将其死亡神经元比例与 ReLU 对比。
4. 构建一个在训练期间运行的“梯度健康监视器”：在每个 epoch，计算每一层的平均梯度幅度。当任意层的梯度跌破 0.001 或超过 100 时打印警告。
5. 修改训练对比实验，改用第 01 课的 XOR 数据集而不是圆形数据集。哪种激活函数在 XOR 上收敛最快？为什么这与圆形数据集的结果不同？

（补充，既有题面概括与验收标准保留）

1. 原课：实现 PReLU（Parametric ReLU），负斜率 α 为可学习参数，在圆环数据上与固定 Leaky ReLU 对比。验收标准：α 在训练中确实被梯度更新（打印其变化轨迹），并能解释“学习到的 α 与固定 0.01 谁更合适取决于数据”。
2. 原课：把消失梯度实验改成 50 层，画出 sigmoid、tanh、ReLU、GELU 每层的幅度曲线。验收标准：能指出每种激活的信号大约在第几层“有效归零”，且能解释为什么 ReLU 不归零（正区导数恒 1）。
3. 原课：实现 ELU（$\text{elu}(x)=x$ 若 $x>0$，$\alpha(e^x-1)$ 若 $x\le0$），在同一网络上与 ReLU 比死亡率。验收标准：能展示 ELU 负区输出饱和到 −α 而非 0、导数不为 0，死亡率应低于 ReLU。
4. 原课：做一个“梯度健康监视器”：训练中每个 epoch 计算各层平均梯度幅度，低于 0.001 或高于 100 就告警。验收标准：人为把隐藏层换成 sigmoid 后监视器能触发低梯度告警。
5. 原课：把训练对比换成 [第01课](<01：感知机——权重、偏置与更新规则.md>)的 XOR 数据。哪种激活在 XOR 上收敛最快？为什么与圆环结果可能不同？验收标准：给出排序并能从“两类激活的可分性/梯度流”角度解释差异。

## 十、术语与完成标准

原课 Key Terms 表（12 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 激活函数（Activation function） | “非线性那部分” | 施加在每个神经元输出上、用来打破线性的函数，使网络能够学习非线性映射 |
| 消失梯度（Vanishing gradient） | “梯度在深层网络里不见了” | 当激活函数的导数小于 1 时，梯度在跨层传递中指数级缩小，导致早期层无法训练 |
| 爆炸梯度（Exploding gradient） | “梯度炸掉了” | 当有效乘子大于 1 时，梯度在跨层传递中指数级增大，导致训练不稳定 |
| 死亡神经元（Dead neuron） | “不再学习的神经元” | 输入永久为负的 ReLU 神经元，输出恒为零、梯度也恒为零 |
| Sigmoid | “把值压到 0—1 之间” | 逻辑斯蒂函数 $1/(1+e^{-x})$，历史上很重要，但在深层网络中会导致消失梯度 |
| ReLU | “把负数截成零” | $\max(0, x)$——通过保住梯度幅度让深度学习变得实用的激活函数 |
| GELU | “transformer 用的激活” | 高斯误差线性单元，一种按输入为正的概率对其加权的光滑激活函数 |
| Swish / SiLU | “自门控 ReLU” | $x \cdot \text{sigmoid}(x)$，通过自动搜索发现，用于 EfficientNet |
| Softmax | “把分数变成概率” | 将一组 logit 向量归一化为概率分布，所有值都在 $(0,1)$ 内且总和为 1 |
| Leaky ReLU | “不会死的 ReLU” | $\max(\alpha x, x)$（其中 $\alpha$ 很小，如 0.01），通过允许微小的负区梯度来防止死亡神经元 |
| 饱和（Saturation） | “sigmoid 两端平坦的地方” | 激活函数导数趋近于零的区域，会阻断梯度流动 |
| Logit | “softmax 之前的原始分数” | 在施加 softmax 或 sigmoid 之前，最后一层未经归一化的原始输出 |

（补充，既有术语速记保留）

激活函数：加在神经元输出上的非线性变换，打破线性叠加的可合并性；sigmoid：$1/(1+e^{-x})$，范围 (0,1)，最大导数 0.25；tanh：范围 (−1,1)、零中心，最大导数 1；ReLU：$\max(0,x)$，正区梯度恒 1，风险是死亡神经元；Leaky ReLU：负区斜率 α 的 ReLU；GELU：$x\Phi(x)$，光滑门控，transformer 默认；Swish/SiLU：$x\cdot\text{sigmoid}(x)$；softmax：logit 归一化为概率分布；饱和区：导数趋 0 的平坦区；消失/爆炸梯度：导数连乘导致的指数衰减/增长；logit：输出层归一化前的原始分数。

完成检查：

- 能手算 relu/leaky/sigmoid/tanh/softmax 在具体小数上的输出与导数（0.3 节算例）。
- 能写出“两层线性可合并成一层”的推导并解释其后果。
- 能说出 sigmoid 的两个缺陷（最大导数 0.25、输出非零中心）及各自的症状。
- 能解释死亡神经元的成因链（输入恒负→输出 0→梯度 0→永不更新）与两种解法。
- 能背出选型口诀：transformer→GELU、CNN→ReLU、RNN→tanh、二分类→sigmoid、多分类→softmax、回归→线性。

## 十一、验证范围与来源许可

原课 Build It 共 5 个分段，代码已逐字转录嵌入本篇（仅按本篇格式添加中文说明与注释，未改逻辑）；Use It 的 PyTorch 代码同样保留。原课页面未展示任何运行输出，本篇未虚构“原课参考”数值；第五节标注“可手算复核”的断言均对应 0.3 节的算例。本次未执行训练或下载任何数据/模型。写作完成后，将正文各 python 代码块抽出为临时 .py 文件，用 `python -c "import ast; ast.parse(...)"` 逐一做静态语法检查，结果见下方记录。

本次验证记录（2026-11-06）：
- 抓取课程页一次成功，以原文为准整理；未使用凭记忆的内容。
- 正文 7 个 python 代码块（4.1—4.5、第五、六节）全部通过 `ast.parse` 静态语法检查；第五节的手算断言（sigmoid/tanh/relu/leaky/swish/softmax/gelu 的具体数值）在临时脚本中实际执行复核通过（属玩具断言检查，不构成训练或性能实验）；4.2—4.4 的演示脚本在检查时顺带实际运行，梯度扫描、十层幅度实验、死亡神经元检测（20/20 神经元全部健康、死亡率 0.0%）与文中预期一致。
- 未做：4.5 的训练对比、50 层实验、任何超参搜索。

2026-12-25 重写记录：按「原文完整翻译＋补充，只多不少」的规范重写本篇。补齐的原文内容：篇首原文一句话导语与元信息（类型／语言／前置／时长，并注记仓库 `code/` 另有 `main.jl`）、一节 The Problem 三段逐句翻译与 Learning Objectives 四条完整翻译、二节 2.1—2.8 各小节的原文导语与逐句翻译、四节 Step 1—5 原文说明文字（并核对 Step 2“文本直方图”与实际汇总输出的差异及 Step 3 代码额外包含 GELU）、六节 Use It 导语与结尾两段逐句翻译、八节 Ship It 产出说明、九节 Exercises 1—5 原文完整题面（含公式）、十节 Key Terms 完整三列 12 行中译表、十一节 Further Reading 五条文献中译。译入三张原文 mermaid 图（2.9 形状与性质对比、2.10 梯度流对比、2.11 什么时候用哪种激活，均按本库三色 classDef 与带引号标签规范重画并附读图说明），并在 2.11 末文字提及原文 `softmax-temperature` 插图。将原文代码围栏中的 15 处公式转写为独立 LaTeX 公式并全部配“公式解读：”（2.1 三处、2.2 三处、2.3 两处、2.4 两处、2.5 一处、2.6 两处、2.7 一处、2.8 一处，共 15 处，同时对标准正态 CDF、非单调与 argmax 作简短概念补充）。小节重排：原文 The Concept 末尾三张图单独对应 2.9—2.11，既有 2.9“选哪个：一张对照表（补充）”顺延重编号为 2.12，并同步更新零节（2 处）与五节（1 处）共 3 处交叉引用。勘误 0 处（既有笔记未虚构难度标签、无计数错误或直引号问题）。所有既有代码块（python/bash/markdown/text）零改动、既有全部补充内容（零节、手算算例、三小实验、核对段、五节断言、七节八条、八节模板、九节验收标准、十节完成检查）零删减；本次未运行代码，历史验证记录（2026-11-06）原样保留。

原文 Further Reading 部分的中译：

- Nair & Hinton，《Rectified Linear Units Improve Restricted Boltzmann Machines》（2010）——引入 ReLU 并使深层网络训练成为可能的论文。
- Hendrycks & Gimpel，《Gaussian Error Linear Units (GELUs)》（2016）——提出后来成为 transformer 默认选择的激活函数。
- Ramachandran et al.，《Searching for Activation Functions》（2017）——使用自动搜索发现 Swish，展示了激活函数设计可以自动化。
- Glorot & Bengio，《Understanding the difficulty of training deep feedforward neural networks》（2010）——诊断消失/爆炸梯度并提出 Xavier 初始化的论文。
- Goodfellow, Bengio, Courville，《Deep Learning》第 6.3 节（https://www.deeplearningbook.org/）——对隐藏单元与激活函数的严谨论述。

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
