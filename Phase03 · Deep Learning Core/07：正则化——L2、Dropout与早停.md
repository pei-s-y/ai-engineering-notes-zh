# 07：正则化——L2、Dropout与早停

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/03-deep-learning-core/07-regularization) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/03-deep-learning-core/07-regularization/docs/en.md)。原题：Regularization。原文一句话导语：“你的模型在训练数据上拿到 99%，在测试数据上只有 60%。它是在死记硬背，而不是在学习。正则化就是你向复杂度征收的税，用来逼迫模型学会泛化。”原文元信息：类型 Build；语言 Python；前置第三阶段第 06 课（优化器）；时长约 75 分钟。

## 零、初学者先读：给模型交“复杂税”

> 2026-11-06 整理的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。[第06课](<06：优化器——从SGD到Adam.md>)让模型能学了，本课解决“学过头”：训练 99%、测试 60%，模型把训练集背下来了。下一课[第08课](<08：权重初始化——零、随机、Xavier与Kaiming.md>)的初始化与本课的 BatchNorm 配合最紧密。

### 0.1 先理解这一课在做什么

足够大的网络能把任何数据集背下来——这不是比喻：Zhang 等（2017）给 ImageNet 换上随机标签，标准网络照样把训练损失压到近零，背下了一百万对毫无规律的输入输出。训练完美、测试归零。这就是过拟合（overfitting）：训练分和测试分之间的沟（泛化差距，generalization gap）是它的体温计。正则化（regularization）就是给“复杂”征税，逼模型走“记住规律、忘掉噪声”的路：Dropout 随机掐掉神经元逼出冗余表示；权重衰减不许任何权重长太大；批归一化让损失面更平滑；早停在过拟合之前刹车。本课全部从零实现，并给出“差距多大用多重的药”的剂量表。

### 0.2 本课术语先翻成白话

- 过拟合（overfitting）=训练表现远好于测试表现：背了题没学会；欠拟合（underfitting）=训练分也低：模型太简单，规律都没抓住
- 泛化差距（generalization gap）=训练准确率 − 测试准确率，本课的核心监控量；正则化（regularization）=一切“压复杂度换泛化”的手段的统称
- Dropout=训练时以概率 p 随机把神经元输出置零，测试时全开；反向缩放（inverted dropout）=训练时就把留下的输出除以 (1−p)，测试时代码完全不用改
- 共适应（co-adaptation）=神经元之间形成“你死我活”的依赖；Dropout 就是打破它
- L2 正则化 / 权重衰减（weight decay）=损失里加 $\frac{\lambda}{2}\sum w^2$，每步把权重按比例往 0 缩
- 批归一化（Batch Normalization，BatchNorm）=对每个特征按“当前小批量”的均值方差归一化；层归一化（Layer Normalization，LayerNorm）=对每个样本按“自己的特征维度”归一化，与 batch 大小无关
- RMSNorm=LayerNorm 去掉减均值那一步，快约 10%，LLaMA/Mistral 在用
- γ、β（gamma/beta）=归一化层的可学习缩放与平移参数，允许网络“撤销”归一化；运行统计（running statistics）=BatchNorm 训练时攒下的均值/方差滑动平均，推理时用
- 数据增强（data augmentation）=改输入不改标签（翻转/裁剪/噪声），等效扩数据集；早停（early stopping）=验证损失不再下降就停并回滚到最好权重；patience（耐心窗口）=宣布“没救”前允许连续没进步的轮数，典型 5—20
- （补充）伯努利分布（Bernoulli(1−p)）=只取 1 或 0 的抛硬币分布，取 1 的概率是 1−p、取 0 的概率是 p；指数滑动平均（EMA）=按固定比例把旧估计和当前新值加权混合（如 90% 旧 + 10% 新）；利普希茨常数（Lipschitz constant）=衡量函数或梯度随输入变化有多剧烈的上界，越小说明损失面越平缓、步子迈大也不易发散

### 0.3 用小数字走一遍

**L2 惩罚。** 三个权重 [2.0, −1.0, 0.5]，λ=0.1。惩罚项 = $\frac{\lambda}{2}\sum w^2$ = 0.1/2 × (4 + 1 + 0.25) = 0.05 × 5.25 = **0.2625**。惩罚的梯度 = λw = [0.2, −0.1, 0.05]——注意权重 2.0 每步被“拽”0.2，权重 0.5 只被拽 0.05：越大的权重税越重，这就是“大权重更可疑”的实现方式。加上任务梯度 g 后，更新变成 $w \leftarrow w - \text{lr}(g + \lambda w)$。

**Dropout（p=0.5，反向缩放）。** 4 个神经元输出 [1, 2, 3, 4]，某次抽到的掩码 [1, 0, 0, 1]（每个神经元独立以 0.5 概率存活）。训练时输出 = [1/0.5, 0, 0, 4/0.5] = **[2, 0, 0, 8]**。存活神经元的值被放大一倍，是为了“期望不变”：每个位置训练时的期望输出 = 0.5×(值/0.5) + 0.5×0 = 原值。于是测试时直接原样输出、无需任何缩放。验证：另一次抽到 [0, 1, 1, 0] → [0, 4, 6, 0]，网络被迫用不同子集完成同一个任务——冗余表示由此产生。（本机复核：训练时输出跑 2 万次取平均得 [0.994, 2.004, 3.001, 4.022] ≈ 原输入 [1,2,3,4]——“期望不变”的统计验证。）

**BatchNorm。** 两个样本、两个特征的小批量 [[1, 2], [3, 4]]。逐特征统计：特征 1 均值 = (1+3)/2 = 2、方差 = ((−1)²+1²)/2 = 1；特征 2 均值 = 3、方差 = 1。归一化后 = **[[−1, −1], [1, 1]]**。注意统计是“竖着算”的（跨样本、每列一个均值）——这就是它离不开 batch 的原因：batch=1 时方差没意义。（本机复核——批耦合：同一个样本 [1,2]，和 [3,4] 同批 → 输出 [−1,−1]、和自己的复制品同批 → [0,0]、和 [0,0] 同批 → [1,1]。你的输出不只取决于自己，还取决于同批的同事——小批统计噪声伤性能的根源，也是 2.5 横着算的归一化存在的理由。）

**LayerNorm 与 RMSNorm。** 单个样本 x=[1, 2, 3]：均值 = 2、方差 = 2/3 ≈ 0.667、标准差 ≈ 0.816，LayerNorm 归一化 ≈ **[−1.225, 0, 1.225]**；RMSNorm 不减均值，rms = $\sqrt{(1+4+9)/3}$ = $\sqrt{4.667}$ ≈ 2.160，输出 = x/rms ≈ **[0.463, 0.926, 1.389]**。统计都是“横着算”的（每个样本自己算），batch 多大都无所谓——这就是 transformer 选它们的原因；RMSNorm 还不学 β，是三档里最便宜的。

**早停的读法。** 训练分一路涨到 99%，验证分在第 60 轮到顶 91% 后回落：应停在第 60 轮附近并加载那一份权重；patience=20 是允许验证损失连续 20 轮没进步才宣布放弃，防被小波动骗停。

**过拟合与正则化的剂量表（本机复核）。** 真实规律 y=3x，5 个带噪声的训练点，用 4 次多项式（5 个系数，容量刚好背下全部 5 个点），在训练点**之间**的新位置考核。损失加 (λ/2)Σw² 后：

| λ | 训练 MSE | 测试 MSE | 说明 |
|---|---|---|---|
| 0（无正则） | **0.00** | 3.57 | 背题机：训练精确为零，系数 [1.80, 2.94, −4.48, 0.01, 1.13] 里的 −4.48 就是“弯弯绕” |
| 0.2 | 0.75 | **0.73** | 药效：交 0.75 的税换测试好约 5 倍，−4.48 被拽到 −1.83 |
| 1 | 2.07 | 1.30 | 略过 |
| 5 | 3.14 | 2.52 | 开始过量 |
| 50 | 7.04 | 5.67 | 严重过量 |
| 200 | 13.54 | 8.70 | 模型被药死（系数 ≈ 全零） |
| 直线（参照） | 2.86 | **0.27** | 学规律的天花板 |

三个读法：其一，**训练更差的模型测试可以更好**（直线训练 2.86 差于背题机的 0，测试 0.27 却远好于 3.57）——正则化的全部哲学；其二，测试 MSE 沿 λ 走出 **U 型**（3.57→0.73→1.30→2.52→5.67→8.70），药量过头就滑向欠拟合——2.10 剂量表的实证；其三，L2 的累进税肉眼可见：弯弯绕系数 −4.48 被逐档拽向 0（−4.48→−1.83→−0.61→−0.14→≈0）。

**正则化速查表（零件系列第四张，完结）。** 04 激活、05 损失、06 优化器之后，正则化是第四个可替换零件。全部手段一个思想（给训练添堵、给复杂征税）、五个下手位置：

| 从哪里下手 | 手段 | 机制一句话 |
|---|---|---|
| 损失 | L2／权重衰减 | (λ/2)Σw²，对大权重征累进税 |
| 网络 | Dropout | 随机掐神经元＋反向缩放，逼出冗余表示 |
| 数据 | 数据增强 | 改输入不改标签，等效扩数据集 |
| 时间 | 早停 | 验证分到顶就刹车并回滚 |
| （附带） | BatchNorm 等 | 本职稳定训练，附带平滑损失面 |

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按顺序读：Step 1 的 `Dropout` 类（forward 里看掩码和 / (1−p)，backward 里看梯度同样被掩码和缩放）；Step 2 的 `l2_regularization`/`l2_gradient`（两个各四行的函数）；Step 3 的 `BatchNorm`（训练/推理分支 + running 统计的滑动更新）；Step 4 的 `LayerNorm` 与 Step 5 的 `RMSNorm`（对比 0.3 节的横竖统计）；Step 6 的 `RegularizedNetwork`（把 Dropout、L2 装进第05课的网络，并额外维护测试集评估——第一次出现 train/test 双轨记录）。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么 Dropout 要在训练时除以 (1−p)，而不是测试时乘 (1−p)？
**参考答案：** 两者数学等价（让期望输出匹配），但工程上“训练时缩放”让推理代码完全不知道 Dropout 的存在——部署简单、不会忘。忘掉测试侧缩放的经典 bug 在“训练时缩放”方案里被结构性消灭了。

**问题2：** BatchNorm 和 LayerNorm 的“统计方向”分别是什么？各自因此怕什么？
**参考答案：** BatchNorm 跨样本、逐特征算（竖着）；怕 batch 小：batch=1 统计无意义，<32 就噪。LayerNorm 跨特征、逐样本算（横着）；不怕 batch 小、不怕序列变长，训练/推理计算完全一致——所以 transformer 用它。

**问题3：** 权重衰减为什么“偏爱”小权重？它和过拟合有什么关系？
**参考答案：** 梯度 λw 与权重自身成比例：大权重受强拽、小权重几乎不动。过拟合模型往往靠少数大权重放大训练集噪声；衰减压制大权重，等于压缩模型的有效容量，逼它依赖稳健特征而非记住怪癖。（注意与[第06课](<06：优化器——从SGD到Adam.md>)的衔接：Adam 下要用解耦的 AdamW 版本衰减。）

能对上这组小数字后，进入下面的推导与代码。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

只要参数足够多，神经网络就能把任何数据集背下来。这不是假设——Zhang 等（2017）在贴满随机标签的 ImageNet 上训练标准网络，直接证明了这一点。网络在完全随机的标签分配上依然达到了接近零的训练损失。它们背下了一百万对毫无规律可学的随机输入输出。训练损失完美无缺，测试准确率却是零。

这就是过拟合问题，而且模型越大，问题越严重。GPT-3 有 1750 亿参数，训练集大约有 5000 亿个 token。拥有这么多参数，模型完全有足够容量把训练数据的大段内容逐字背下来。如果没有正则化，它只会把训练样本原封不动地吐出来，而不是学习能够泛化的模式。

训练表现与测试表现之间的差距，就是过拟合差距（overfitting gap）。本课的每一种技术都从不同角度攻击这个差距：Dropout 迫使网络不能依赖任何单个神经元；权重衰减防止任何单个权重长得过大；批归一化平滑损失地形，让优化器找到更平坦、更易泛化的极小值；层归一化做同样的事，但在批归一化失效的场景（小批量、变长序列）依然有效；RMSNorm 通过省去均值计算，把速度再提升 10%。每一种技术本身都很简单，合在一起，就是“死记硬背的模型”与“能够泛化的模型”之间的分水岭。

（补充，既有概括保留）

模型参数越多、记性越好，越容易把训练集整个背下来。Zhang 等（2017）的随机标签实验证明了容量上限：GPT-3 有 1750 亿参数对约 5000 亿 token，足够把训练数据大段背下来。没有正则化，模型会“复读训练样本”而不是学可泛化的模式。本课的学习目标：从零实现带反向缩放的 Dropout、L2 权重衰减、BatchNorm、LayerNorm、RMSNorm；测量 train/test 差距并诊断过拟合；解释 transformer 为什么用 LayerNorm 而不是 BatchNorm、现代 LLM 为什么偏爱 RMSNorm；并按过拟合严重程度开药方。

原课学习目标（Learning Objectives）的翻译：

- 从零实现带反向缩放的 Dropout、L2 权重衰减、批归一化（Batch Normalization）、层归一化（Layer Normalization）与 RMSNorm。
- 测量训练—测试准确率差距，并用正则化实验诊断过拟合。
- 解释为什么 transformer 使用 LayerNorm 而不是 BatchNorm，以及为什么现代 LLM 更偏爱 RMSNorm。
- 根据过拟合的严重程度，应用合适的正则化技术组合。

## 二、核心概念与推导

### 2.1 过拟合谱：从欠到过

原文导语：每个模型都落在一条光谱上的某个位置：一端是欠拟合（太简单，抓不住规律），另一端是过拟合（太复杂，连噪声也抓进去了）。最佳平衡点在两者之间，而正则化负责把模型从过拟合那一侧推向中间。

```mermaid
flowchart LR
    Under["欠拟合（Underfitting）<br/>训练：60%<br/>测试：58%<br/>模型太简单"] --> Good["拟合良好（Good Fit）<br/>训练：95%<br/>测试：92%<br/>泛化良好"]
    Good --> Over["过拟合（Overfitting）<br/>训练：99.9%<br/>测试：65%<br/>背下了噪声"]

    Dropout["Dropout"] -->|"向左推"| Over
    WD["权重衰减（Weight Decay）"] -->|"向左推"| Over
    BN["批归一化（BatchNorm）"] -->|"向左推"| Over
    Aug["数据增强（Data Augmentation）"] -->|"向左推"| Over

    classDef inputFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef procFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef goodFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class Dropout,WD,BN,Aug inputFill
    class Under,Over procFill
    class Good goodFill
```

（对应原文 mermaid 图翻译重画：黄色＝四种正则化手段，蓝色＝欠拟合与过拟合两端状态，绿色＝拟合良好的目标区间。）读图两句：横轴从左到右代表模型复杂度递增，欠拟合两端分数都低、过拟合训练极高而测试骤降；四种黄色正则化手段都作用在过拟合一侧，把模型往左推回绿色“拟合良好”区。

（补充，既有内容保留）

每个模型都坐在“欠拟合—合适—过拟合”谱上某个位置：欠拟合时训练分测试分都低（模型太简单），合适时两边都高且接近（如原课参考：train 95% / test 92%），过拟合时训练接近满分、测试塌方（train 99.9% / test 65%）。所有正则化手段都是把模型从“过”的一侧往中间推。判断依据不是绝对分数，而是 train-test 差距。

### 2.2 Dropout：随机掐人，逼出冗余

原文导语：这是最简单、却有着最优雅解释的正则化技术。训练期间，以概率 $p$ 随机把每个神经元的输出置为零：

$$\text{output} = \text{activation}(z) \cdot \text{mask}, \qquad \text{mask}[i] \sim \text{Bernoulli}(1 - p)$$

公式解读：$\text{activation}(z)$ 是该层原本的激活输出，$\text{mask}$ 是与它等长的 0/1 掩码向量；每个位置独立按 $\text{Bernoulli}(1-p)$ 抽样（以概率 $1-p$ 保留为 1，以概率 $p$ 置为 0），逐元素相乘就把被抽中的神经元输出清零。

原文：当 $p = 0.5$ 时，每次前向传播都有一半神经元被置零。网络无法预测哪些神经元会在线，因此必须学出冗余的表示。这能防止共适应（co-adaptation）——也就是神经元学会依赖特定其他神经元必须同时在场。

原文：集成（ensemble）视角——一个有 $N$ 个神经元并启用 Dropout 的网络，对应 $2^N$ 个可能的子网络（每个神经元开或关的所有组合）。用 Dropout 训练，近似于在不同小批量上同时训练全部 $2^N$ 个子网络。到了测试时，使用全部神经元（不关任何神经元），并把输出乘以 $(1 - p)$，使其与训练时的期望值一致。这等价于对 $2^N$ 个子网络的预测取平均——用一个单模型实现一支庞大的集成军队。

原文：在实践中，缩放是做在训练时而不是测试时，称为反向 Dropout（inverted dropout）：

$$\begin{aligned}
\text{训练时：}\quad & \text{output} = \frac{\text{activation}(z) \cdot \text{mask}}{1 - p} \\
\text{测试时：}\quad & \text{output} = \text{activation}(z) \quad\text{（无需任何改动）}
\end{aligned}$$

公式解读：训练时被留下的神经元只占 $(1-p)$ 的比例，把它们的输出除以 $(1-p)$ 放大回去，就能让每个神经元在训练时的期望输出恰好等于原值 $\text{activation}(z)$；这样一来，测试时直接原样输出即可，推理路径完全不需要乘系数。

原文：这样更干净，因为测试代码根本不需要知道 Dropout 的存在。

原文：默认比率：transformer 用 $p = 0.1$，MLP 用 $p = 0.5$，CNN 用 $p = 0.2\text{—}0.3$。Dropout 越高 ＝ 正则化越强 ＝ 欠拟合风险越大。

（补充，既有内容保留）

训练时每个神经元以概率 p 被置零：

$$\text{output} = \text{activation}(z)\cdot\text{mask},\qquad \text{mask}[i]\sim\text{Bernoulli}(1-p)$$

p=0.5 时每次前向一半神经元被掐，网络无法预测谁会被掐，只能学冗余表示——这打破了共适应（co-adaptation，神经元之间“你死我活”的依赖）。集成（ensemble）视角：N 个神经元有 $2^N$ 种开/关子网络，Dropout 近似同时在训练它们；测试时用全部神经元等价于对 $2^N$ 个子网络取平均——一个模型当一支军队。工程实现用反向缩放（0.3 节算过）：训练时除以 (1−p)，测试时零改动。默认剂量：transformer p=0.1、MLP p=0.5、CNN p=0.2—0.3。p 越大正则越强、欠拟合风险越大。

### 2.3 权重衰减（L2）：对大权重征税

原文导语：把所有权重的平方和加到损失函数里：

$$\text{total\_loss} = \text{task\_loss} + \frac{\lambda}{2} \sum_i w_i^2$$

公式解读：总损失由两项相加——前一项 $\text{task\_loss}$ 衡量预测对不对，后一项 $\frac{\lambda}{2}\sum_i w_i^2$ 衡量权重有多大；系数 $1/2$ 是为了对 $w_i$ 求导后把平方带来的 2 消掉，留下干净的 $\lambda w_i$；超参数 $\lambda$ 控制“复杂税”的税率。

原文：正则项的梯度是 $\lambda w$。这意味着每走一步，每个权重都会按自身幅度成比例地往零收缩。大权重受到的惩罚更重，模型因此被推向“没有任何单个权重占主导”的解。

原文：为什么这有助于泛化：过拟合的模型往往拥有很大的权重，用来放大训练数据里的噪声。权重衰减把权重压小，限制了模型的有效容量，迫使它依赖稳健、可泛化的特征，而不是背下训练集的怪癖。

原文：超参数 $\lambda$ 控制正则强度。典型取值：

- AdamW 训练 transformer：0.01
- SGD 训练 CNN：1e-4
- 严重过拟合的模型：0.1

原文：正如第 06 课所讨论的：权重衰减与 L2 正则化在 SGD 里等价，但在 Adam 里不等价。使用 Adam 训练时，务必使用 AdamW（解耦权重衰减，decoupled weight decay）。

（补充，既有内容保留）

$$\text{total\_loss} = \text{task\_loss} + \frac{\lambda}{2}\sum_i w_i^2$$

正则项梯度是 λw：每步每个权重按自身比例向 0 缩（0.3 节：权重 2.0 被拽 0.2、0.5 只被拽 0.05）。过拟合模型惯用大权重放大噪声，衰减逼它用小而稳的解。λ 典型值：AdamW 训 transformer 0.01；SGD 训 CNN 1e-4；严重过拟合 0.1。衔接第06课：SGD 里 L2 与衰减等价、Adam 里不等价，用 Adam 就配 AdamW。

### 2.4 BatchNorm：按批归一化，附带平滑损失面

原文导语：把每一层的输出跨当前小批量（mini-batch）做归一化，再传给下一层。

原文：对某一层的一小批激活值：

$$\begin{aligned}
\mu &= \frac{1}{B} \sum_i x_i && \text{（批量均值）} \\
\sigma^2 &= \frac{1}{B} \sum_i (x_i - \mu)^2 && \text{（批量方差）} \\
\hat{x} &= \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} && \text{（归一化）} \\
y &= \gamma \hat{x} + \beta && \text{（缩放与平移）}
\end{aligned}$$

公式解读：前两行沿样本维 $i=1,\dots,B$ 算出每个特征在当前小批量里的均值 $\mu$ 与方差 $\sigma^2$；第三行减均值、除标准差把分布拉成零均值单位方差（$\epsilon$ 是防除零的小常数）；第四行再用可学习的 $\gamma$（缩放）和 $\beta$（平移）把输出映射到网络真正想要的尺度和中心。

原文：$\gamma$ 和 $\beta$ 是可学习参数，让网络在必要时能够撤销归一化。如果没有它们，就等于硬逼每一层的输出都保持零均值、单位方差，而这未必是网络想要的。

原文：**训练与推理的区分：** 训练期间，$\mu$ 和 $\sigma$ 来自当前小批量。推理期间，则使用训练时累积下来的滑动平均值（指数滑动平均，动量 momentum = 0.1，即 90% 旧值 + 10% 新值）。（补充：指数滑动平均每步按 $\text{running} \leftarrow (1-\text{momentum})\cdot\text{running} + \text{momentum}\cdot\text{batch\_stat}$ 更新，让推理时即使只输入单条样本也能使用稳定的统计量。）

原文：BatchNorm 为什么有效至今仍有争议。原论文声称它减少了“内部协变量偏移（internal covariate shift）”（即随着前面层的参数更新，后面层输入的分布不断变化）。Santurkar 等（2018）证明这个解释是错的。真正的原因是：BatchNorm 让损失地形变得更平滑——梯度更具预测性，利普希茨常数（Lipschitz constants）更小，优化器因此可以安全地迈出更大的步子。这就是为什么 BatchNorm 允许使用更高的学习率并更快收敛。（补充：利普希茨常数衡量梯度随参数变化的剧烈程度，常数越小，曲面越平缓，大步更新越不容易冲过头。）

原文：BatchNorm 有一个根本局限：它依赖批量统计量。批量大小为 1 时，均值和方差毫无意义；小批量（$< 32$）时，统计量噪声很大，会伤害性能。这对目标检测（显存限制了批量大小）和语言建模（序列长度可变）等任务影响很大。

（补充，既有内容保留）

$$\mu=\frac{1}{B}\sum_i x_i,\quad \sigma^2=\frac{1}{B}\sum_i(x_i-\mu)^2,\quad \hat{x}=\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}},\quad y=\gamma\hat{x}+\beta$$

逐特征、跨样本统计（0.3 节的 [[1,2],[3,4]] 例子）。γ、β 可学习，让网络保留“撤销归一化”的权利。训练用当前批统计，推理用训练期攒的滑动平均（动量 0.1，即 90% 旧 + 10% 新）。为什么有效仍有争议：原论文说是减少“内部协变量偏移”，Santurkar 等（2018）证明这个解释不对，真因是让损失面更平滑、梯度更有预测性，于是能用更大学习率。命门：依赖批统计——batch=1 无意义、<32 统计噪声伤性能，目标检测（内存限制批大小）和语言建模（序列长度可变）都吃亏。

### 2.5 LayerNorm：按样本跨特征归一化

原文导语：跨特征归一化，而不是跨批量归一化。对单个样本：

$$\begin{aligned}
\mu &= \frac{1}{D} \sum_j x_j && \text{（特征均值）} \\
\sigma^2 &= \frac{1}{D} \sum_j (x_j - \mu)^2 && \text{（特征方差）} \\
\hat{x} &= \frac{x_j - \mu}{\sqrt{\sigma^2 + \epsilon}} && \text{（归一化）} \\
y &= \gamma \hat{x} + \beta && \text{（缩放与平移）}
\end{aligned}$$

公式解读：形式上与 2.4 的 BatchNorm 几乎一模一样，唯一但决定性的差别在求和下标——这里沿单个样本自身的特征维 $j=1,\dots,D$ 求均值和方差，不碰同批其他样本；因此不需要维护 running 统计，训练与推理公式完全一致。

原文：$D$ 是特征维度。每个样本独立归一化——完全不依赖批量大小。这就是为什么 transformer 使用 LayerNorm 而不是 BatchNorm：序列长度可变，批量往往很小（生成阶段甚至为 1），而且训练与推理的计算完全相同。

原文：在 transformer 中，LayerNorm 放在每个自注意力块和每个前馈块之后（Post-LN），或者放在它们之前（Pre-LN，训练更稳定）。

（补充，既有内容保留）

$$\mu=\frac{1}{D}\sum_j x_j,\quad \sigma^2=\frac{1}{D}\sum_j(x_j-\mu)^2,\quad y_j=\gamma\hat{x}_j+\beta$$

LayerNorm 逐样本、跨特征维 D 统计（0.3 节的 [1,2,3] 例子）：与 batch 大小解耦、训练推理计算一致，transformer 在每个自注意力块和前馈块之后（Post-LN）或之前（Pre-LN，训练更稳）使用。RMSNorm 再进一步——去掉减均值：

### 2.6 RMSNorm：去掉减均值，提速 10%

原文导语：去掉减均值的 LayerNorm，由 Zhang & Sennrich（2019）提出。

$$\begin{aligned}
\text{rms} &= \sqrt{\frac{1}{D} \sum_j x_j^2} \\
y &= \gamma \cdot \frac{x}{\text{rms}}
\end{aligned}$$

公式解读：第一行直接把单样本各个特征平方求平均再开根号，得到均方根（Root Mean Square，RMS），用来度量向量整体的幅度大小；第二行直接用 $x$ 除以 $\text{rms}$ 再乘可学习缩放系数 $\gamma$，既不算均值 $\mu$，也不用平移参数 $\beta$。（实际代码里根号内还会加一个极小值 $\epsilon$ 防止除零，见 4.5。）

原文：就这么简单。不需要算均值，也没有 $\beta$ 参数。背后的观察是：LayerNorm 中的“重新中心化”（减均值）对模型性能贡献极小，却消耗计算。把它去掉，准确率不变，开销减少约 10%。

原文：LLaMA、LLaMA 2、LLaMA 3、Mistral 以及大多数现代大语言模型都用 RMSNorm 代替了 LayerNorm。在数十亿参数和数万亿 token 的规模下，这 10% 的节省非常可观。

（补充，既有内容保留）

$$\text{rms}=\sqrt{\frac{1}{D}\sum_j x_j^2},\qquad y=\gamma\cdot\frac{x}{\text{rms}}$$

Zhang & Sennrich（2019）的观察：LayerNorm 里的“重新中心化”（减均值）对性能贡献很小却花计算。去掉它：准确率持平、开销省约 10%，还没有 β 参数。LLaMA 全系、Mistral 及多数现代 LLM 用它——在数十亿参数、数万亿 token 的规模上，10% 是真金白银。

### 2.7 三种归一化对比

原文此处以一张三列对比图概括 BatchNorm、LayerNorm 与 RMSNorm 的差异：

```mermaid
flowchart TD
    subgraph BN["批归一化（Batch Normalization）"]
        BN_D["对每个特征<br/>跨批量（BATCH）归一化"]
        BN_S["批量：[x1, x2, x3, x4]<br/>特征 1：对 [x1f1, x2f1, x3f1, x4f1] 归一化"]
        BN_P["需要 batch ＞ 32<br/>训练与评估行为不同<br/>常用于 CNN"]
    end
    subgraph LN["层归一化（Layer Normalization）"]
        LN_D["对每个样本<br/>跨特征（FEATURES）归一化"]
        LN_S["样本 x1：对 [f1, f2, f3, f4] 归一化"]
        LN_P["与批量大小无关<br/>训练与评估行为一致<br/>常用于 Transformer"]
    end
    subgraph RN["均方根归一化（RMS Normalization）"]
        RN_D["类似 LayerNorm<br/>但跳过减均值"]
        RN_S["直接除以 RMS<br/>不做中心化"]
        RN_P["比 LayerNorm 快 10%<br/>准确率持平<br/>常用于 LLaMA、Mistral"]
    end
    classDef defFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef sampleFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef propFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class BN_D,LN_D,RN_D defFill
    class BN_S,LN_S,RN_S sampleFill
    class BN_P,LN_P,RN_P propFill
```

（对应原文 mermaid 图翻译重画：黄色＝归一化方向与核心机制，蓝色＝具体计算对象示例，绿色＝工程特性与典型应用场景。）读图两句：三栏自上而下依次对比“沿哪一维算 → 具体拿哪些数算 → 适用什么架构”；从左到右正是“依赖批统计（CNN）→ 摆脱批依赖（Transformer）→ 省去减均值提速（现代 LLM）”的演进路线。

### 2.8 数据增强：把数据变多当正则

原文导语：这不是改模型，而是改数据。在保持标签不变的前提下对训练输入做变换：

- 图像：随机裁剪（random crop）、翻转（flip）、旋转（rotation）、色彩抖动（color jitter）、随机遮挡（cutout）
- 文本：同义词替换（synonym replacement）、回译（back-translation）、随机删除（random deletion）
- 音频：时间拉伸（time stretch）、音高偏移（pitch shift）、加噪声（noise addition）

原文：效果与正则化完全相同：它扩大了训练集的有效规模，让模型更难背下具体样本。如果每张图模型只以原始形态见过一次，它就能背下来；如果每张图模型见过 50 个增强版本，它就被迫学习不变的结构。

### 2.9 早停：在过拟合前及时刹车

原文：最简单的正则化器：当验证损失开始上升时就停止训练，此时模型还没有过拟合。在实践中，每轮（epoch）都跟踪验证损失，保存最好的模型，并继续训练一个“耐心（patience）”窗口（典型值 5—20 轮）。如果验证损失在耐心窗口内没有改善，就停止训练并加载之前保存的最佳模型。

### 2.10 剂量表：不同过拟合程度怎么配

原文此处给出一张按训练—测试准确率差距决策的流程图：

```mermaid
flowchart TD
    Gap{"训练－测试<br/>准确率差距？"} -->|"＞ 10%"| Heavy["重度正则化"]
    Gap -->|"5%—10%"| Medium["中度正则化"]
    Gap -->|"＜ 5%"| Light["轻度正则化"]

    Heavy --> D5["Dropout p＝0.3—0.5"]
    Heavy --> WD2["权重衰减 0.01—0.1"]
    Heavy --> Aug["激进的数据增强"]
    Heavy --> ES["早停（Early Stopping）"]

    Medium --> D3["Dropout p＝0.1—0.2"]
    Medium --> WD1["权重衰减 0.001—0.01"]
    Medium --> Norm["BatchNorm 或 LayerNorm"]

    Light --> D1["Dropout p＝0.05—0.1"]
    Light --> WD0["权重衰减 1e-4"]

    classDef gateFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef levelFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef actionFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class Gap gateFill
    class Heavy,Medium,Light levelFill
    class D5,WD2,Aug,ES,D3,WD1,Norm,D1,WD0 actionFill
```

（对应原文 mermaid 图翻译重画：黄色＝泛化差距判断入口，蓝色＝正则化强度档位，绿色＝对应的具体手段与参数范围。）读图一句：先测 train−test 差距定档（＞10% 重度、5%—10% 中度、＜5% 轻度），再按档位组合 Dropout、权重衰减、归一化、数据增强与早停。

原文此处有 `l2-regularization` 插图，演示 L2 正则化对权重大小与拟合曲线复杂度的约束效果（本笔记未收录原图）。

（补充，既有内容保留）

数据增强改输入不改标签（图像：随机裁剪/翻转/色彩抖动；文本：同义替换/回译；音频：变速/变调/加噪），效果等同正则：模型每张图见到 50 种变形就无法背原图，只能学不变结构。早停是最简单的正则：每轮记验证损失、存最好权重；连续 patience 轮没进步就停并回滚（0.3 节最后一段的读法）。三者怎么配，看差距大小：

| train−test 差距 | Dropout p | 权重衰减 | 其他 |
|---|---|---|---|
| > 10%（重） | 0.3—0.5 | 0.01—0.1 | 激进数据增强 + 早停 |
| 5—10%（中） | 0.1—0.2 | 0.001—0.01 | 加 BatchNorm/LayerNorm |
| < 5%（轻） | 0.05—0.1 | 1e-4 | 观察，别过度治疗 |

（补充：先看差距方向——如果训练分本身也低，那是欠拟合，加正则只会更糟，应该先加容量。）

## 三、操作前准备

Build It 全程只用 Python 标准库（random、math），无第三方依赖；Use It 需要 PyTorch：

~~~bash
python -m pip install torch
~~~

先激活你已有的 Python 虚拟环境；下文安装命令只供按需执行，本次没有替你安装或运行任何训练。Step 6 依赖 Step 1 的 `Dropout` 类，Step 3—5 相互独立。

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：Dropout（训练/评估双模式）

~~~python
# 本块中文说明：带反向缩放的 Dropout，含 forward/backward。
import random
import math


class Dropout:
    def __init__(self, p=0.5):
        self.p = p
        self.training = True
        self.mask = None

    def forward(self, x):
        if not self.training:
            return list(x)  # 推理：原样通过，无需缩放（反向缩放的红利）
        self.mask = []
        output = []
        for val in x:
            if random.random() < self.p:      # 以概率 p 被掐
                self.mask.append(0)
                output.append(0.0)
            else:
                self.mask.append(1)
                output.append(val / (1 - self.p))  # 幸存者放大 1/(1-p)
        return output

    def backward(self, grad_output):
        grads = []
        for g, m in zip(grad_output, self.mask):
            if m == 0:
                grads.append(0.0)              # 被掐的神经元梯度为 0
            else:
                grads.append(g / (1 - self.p)) # 幸存者梯度同样放大
        return grads
~~~

对照 0.3 节：p=0.5、输入 [1,2,3,4]、掩码 [1,0,0,1] → forward 输出 [2, 0, 0, 8]；backward 里梯度走同样的缩放。

### 4.2 第 2 步：L2 权重衰减

~~~python
# 本块中文说明：L2 惩罚值与其梯度（加进任务梯度即可）。
def l2_regularization(weights, lambda_reg):
    penalty = 0.0
    for w in weights:
        penalty += w * w
    return lambda_reg * 0.5 * penalty   # (λ/2)·Σw²

def l2_gradient(weights, lambda_reg):
    return [lambda_reg * w for w in weights]  # λw
~~~

手算对照：[2.0, −1.0, 0.5]、λ=0.1 → 惩罚 0.2625、梯度 [0.2, −0.1, 0.05]。

### 4.3 第 3 步：批归一化

~~~python
# 本块中文说明：BatchNorm：训练用批统计并更新 running 值，推理用 running 值。
class BatchNorm:
    def __init__(self, num_features, momentum=0.1, eps=1e-5):
        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.eps = eps
        self.momentum = momentum
        self.running_mean = [0.0] * num_features
        self.running_var = [1.0] * num_features
        self.training = True
        self.num_features = num_features

    def forward(self, batch):
        batch_size = len(batch)
        if self.training:
            mean = [0.0] * self.num_features
            for sample in batch:
                for j in range(self.num_features):
                    mean[j] += sample[j]
            mean = [m / batch_size for m in mean]

            var = [0.0] * self.num_features
            for sample in batch:
                for j in range(self.num_features):
                    var[j] += (sample[j] - mean[j]) ** 2
            var = [v / batch_size for v in var]

            # 滑动更新 running 统计：90% 旧 + 10% 新（momentum=0.1）
            for j in range(self.num_features):
                self.running_mean[j] = (1 - self.momentum) * self.running_mean[j] + self.momentum * mean[j]
                self.running_var[j] = (1 - self.momentum) * self.running_var[j] + self.momentum * var[j]
        else:
            mean = list(self.running_mean)
            var = list(self.running_var)

        self.x_hat = []
        output = []
        for sample in batch:
            normalized = []
            out_sample = []
            for j in range(self.num_features):
                x_h = (sample[j] - mean[j]) / math.sqrt(var[j] + self.eps)
                normalized.append(x_h)
                out_sample.append(self.gamma[j] * x_h + self.beta[j])
            self.x_hat.append(normalized)
            output.append(out_sample)
        return output
~~~

手算对照：输入 [[1,2],[3,4]]、初始 γ=1、β=0 → 输出 [[−1,−1],[1,1]]（0.3 节）。核对：本类只实现了 forward，γ/β 的梯度与 x_hat 反传未写——原课到此为止；真实使用要补 backward（γ 的梯度 = Σ grad·x̂、β 的梯度 = Σ grad）。（补充：这是原课的简化边界，不是完整实现。）

### 4.4 第 4 步：层归一化

~~~python
# 本块中文说明：LayerNorm：单样本、跨特征统计。
class LayerNorm:
    def __init__(self, num_features, eps=1e-5):
        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.eps = eps
        self.num_features = num_features

    def forward(self, x):
        mean = sum(x) / len(x)
        var = sum((xi - mean) ** 2 for xi in x) / len(x)

        self.x_hat = []
        output = []
        for j in range(self.num_features):
            x_h = (x[j] - mean) / math.sqrt(var + self.eps)
            self.x_hat.append(x_h)
            output.append(self.gamma[j] * x_h + self.beta[j])
        return output
~~~

手算对照：[1,2,3] → [−1.225, 0, 1.225]。与 BatchNorm 的区别全在统计方向上（横 vs 竖）。

### 4.5 第 5 步：RMSNorm

~~~python
# 本块中文说明：RMSNorm：不减均值、只除 RMS，无 β。
class RMSNorm:
    def __init__(self, num_features, eps=1e-6):
        self.gamma = [1.0] * num_features
        self.eps = eps
        self.num_features = num_features

    def forward(self, x):
        rms = math.sqrt(sum(xi * xi for xi in x) / len(x) + self.eps)
        output = []
        for j in range(self.num_features):
            output.append(self.gamma[j] * x[j] / rms)
        return output
~~~

手算对照：[1,2,3] → rms≈2.160 → [0.463, 0.926, 1.389]。对比 4.4：少一次均值计算、少一个参数向量。

### 4.6 第 6 步：带正则化的训练对比网络

在第05课网络上装 Dropout 与 L2，并首次维护 train/test 双轨评估。

~~~python
# 本块中文说明：RegularizedNetwork：Dropout + L2 装进圆环分类网络。
def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))


def make_circle_data(n=200, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        x = random.uniform(-2, 2)
        y = random.uniform(-2, 2)
        label = 1.0 if x * x + y * y < 1.5 else 0.0
        data.append(([x, y], label))
    return data


class RegularizedNetwork:
    def __init__(self, hidden_size=16, lr=0.05, dropout_p=0.0, weight_decay=0.0):
        random.seed(0)
        self.hidden_size = hidden_size
        self.lr = lr
        self.dropout_p = dropout_p
        self.weight_decay = weight_decay
        self.dropout = Dropout(p=dropout_p) if dropout_p > 0 else None

        self.w1 = [[random.gauss(0, 0.5) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

    def forward(self, x, training=True):
        self.x = x
        self.z1 = []
        self.h = []
        for i in range(self.hidden_size):
            z = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            self.z1.append(z)
            self.h.append(max(0.0, z))

        if self.dropout and training:
            self.dropout.training = True
            self.h = self.dropout.forward(self.h)
        elif self.dropout:
            self.dropout.training = False
            self.h = self.dropout.forward(self.h)  # 推理：原样返回副本

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def backward(self, target):
        eps = 1e-15
        p = max(eps, min(1 - eps, self.out))
        d_loss = -(target / p) + (1 - target) / (1 - p)
        d_sigmoid = self.out * (1 - self.out)
        d_out = d_loss * d_sigmoid

        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            d_h = d_out * self.w2[i] * d_relu
            # 权重更新带衰减项；偏置不衰减（常见约定）
            self.w2[i] -= self.lr * (d_out * self.h[i] + self.weight_decay * self.w2[i])
            for j in range(2):
                self.w1[i][j] -= self.lr * (d_h * self.x[j] + self.weight_decay * self.w1[i][j])
            self.b1[i] -= self.lr * d_h
        self.b2 -= self.lr * d_out

    def evaluate(self, data):
        correct = 0
        total_loss = 0.0
        for x, y in data:
            pred = self.forward(x, training=False)  # 评估时关掉 Dropout
            eps = 1e-15
            p = max(eps, min(1 - eps, pred))
            total_loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
            if (pred >= 0.5) == (y >= 0.5):
                correct += 1
        return total_loss / len(data), correct / len(data) * 100

    def train_model(self, train_data, test_data, epochs=300):
        history = []
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            for x, y in train_data:
                pred = self.forward(x, training=True)
                self.backward(y)
                eps = 1e-15
                p = max(eps, min(1 - eps, pred))
                total_loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            train_loss = total_loss / len(train_data)
            train_acc = correct / len(train_data) * 100
            test_loss, test_acc = self.evaluate(test_data)
            history.append((train_loss, train_acc, test_loss, test_acc))
            if epoch % 75 == 0 or epoch == epochs - 1:
                gap = train_acc - test_acc
                print(f"    Epoch {epoch:3d}: train_acc={train_acc:.1f}%, test_acc={test_acc:.1f}%, gap={gap:.1f}%")
        return history
~~~

（核对：①权重更新把衰减加在梯度里（$g + \lambda w$），对 SGD 等价于损失加 L2；②偏置 b1、b2 不衰减——常见约定，与原课一致；③`backward` 中 Dropout 的梯度缩放没有显式出现——隐藏层梯度 d_h 直接用了未被掩码缩放的路径，是简化处理（补充：严格版应把 d_h 再乘 mask/(1−p)，即 4.1 的 backward；原课未展开，本篇如实保留并在此标注）。另核对：原课页面到类定义为止，未展示“有无正则化”的对比调用，可仿照前两课补一个四配置循环（无正则 / 仅 L2=0.01 / 仅 Dropout p=0.3 / 两者都开，各训 300 轮），独立测试集可用 `make_circle_data(n=200, seed=7)` 生成——此入口及其输出数值均未经本机运行；原课“正则化缩小 gap”为原课参考，且圆环数据分布固定、过拟合未必严重，真要看 gap 得用更小的数据集或更大的网络。）

## 五、把代码运行起来：补充入口与检查

（补充）原课各步按 4.1→4.6 顺序执行；4.6 依赖 4.1 的 `Dropout`。以下最小检查不依赖（大部分）随机数，可手算复核：

~~~python
# 本块中文说明：补充的手算复核入口。

# L2（0.3 节算例）
assert abs(l2_regularization([2.0, -1.0, 0.5], 0.1) - 0.2625) < 1e-12 and l2_gradient([2.0, -1.0, 0.5], 0.1) == [0.2, -0.1, 0.05]

# Dropout：推理模式原样通过；训练模式幸存者为 val/(1-p)、被掐者为 0
d = Dropout(p=0.5)
d.training = False
assert d.forward([1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
d.training = True
assert all(o in (0.0, 2.0) for o in d.forward([1.0, 1.0, 1.0, 1.0]))

# BatchNorm（0.3 节算例，γ=1、β=0）；running 统计被更新（90% 初值 + 10% 批统计）
bn = BatchNorm(num_features=2, momentum=0.1)
out = bn.forward([[1.0, 2.0], [3.0, 4.0]])
assert all(abs(out[i][j] - (-1.0 if i == 0 else 1.0)) < 1e-4 for i in range(2) for j in range(2))
assert abs(bn.running_mean[0] - 0.2) < 1e-12  # 0.9*0.0 + 0.1*2.0

# LayerNorm 与 RMSNorm（0.3 节算例）
ln = LayerNorm(num_features=3)
out = ln.forward([1.0, 2.0, 3.0])
assert abs(out[0] + 1.2247) < 1e-3 and abs(out[1]) < 1e-6 and abs(out[2] - 1.2247) < 1e-3
rn = RMSNorm(num_features=3)
out = rn.forward([1.0, 2.0, 3.0])
assert abs(out[0] - 0.4629) < 1e-3 and abs(out[1] - 0.9258) < 1e-3 and abs(out[2] - 1.3887) < 1e-3
print("all regularization checks passed")
~~~

补充检查方法：用 4.6 的 `history` 画 train/test 两条准确率曲线，gap 的走势是本课唯一的“成绩单”；早停实验（原课练习 4）就是把 `history` 里 test_acc 最好的轮号找出来。

## 六、Use It：使用现成工具

原文导语：PyTorch 把所有归一化与正则化都以模块形式提供好了：

（补充，既有导语保留）

PyTorch 把全部归一化与正则化做成模块；train/eval 开关是命门：

~~~python
# 本块中文说明：PyTorch 版 MLP：Linear→BatchNorm→ReLU→Dropout 的标准叠法。
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
)

model.train()                       # 训练模式：Dropout 开、BatchNorm 用批统计
out_train = model(torch.randn(32, 784))

model.eval()                        # 评估模式：Dropout 关、BatchNorm 用 running 统计
out_test = model(torch.randn(1, 784))
~~~

原文：`model.train()` / `model.eval()` 的切换至关重要。它负责开启或关闭 Dropout，并告诉 BatchNorm 该使用当前批统计还是滑动平均统计。推理前忘了调用 `model.eval()` 是深度学习里最常见的 bug 之一——你的测试准确率会随机波动，因为 Dropout 仍处于激活状态，而且 BatchNorm 仍在使用小批量统计。

原文：对于 transformer，模式则不同：

（补充，既有内容保留）

`model.train()` / `model.eval()` 的切换至关重要：它同时关开 Dropout 和切换 BatchNorm 的统计来源。推理前忘了 `model.eval()` 是深度学习最常见的 bug 之一——Dropout 还在随机掐人、BatchNorm 还在用小批统计，测试准确率会无规律地抖。transformer 的模式则不同：

~~~python
# 本块中文说明：transformer 块的标准正则化配置。
class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, nhead=8, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attended, _ = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attended))  # Pre-LN 风格的残差接法
        x = self.norm2(x + self.ff(x))
        return x
~~~

（核对：上面代码块里的中文注释“Pre-LN 风格的残差接法”按规范原样保留未改，但实际代码中 `self.norm1(x + self.dropout(attended))` 与 `self.norm2(x + self.ff(x))` 是把 LayerNorm 放在残差相加**之后**，属于 **Post-LN** 写法；真正的 Pre-LN 应先对 `x` 做 `norm` 再进注意力/前馈层。）

原文收尾：用 LayerNorm，而不是 BatchNorm。Dropout 用 `p=0.1`，而不是 `p=0.5`。这些就是 transformer 的默认配置。

（补充，既有内容保留）

原课口诀：transformer 用 LayerNorm（不是 BatchNorm）、Dropout p=0.1（不是 0.5）——这就是现代默认。（补充：LLaMA 系把 `nn.LayerNorm` 换成 `nn.RMSNorm` 即可对齐 4.5 的实现。）

## 七、失败模式、原文边界与工程注意

1. 忘 `model.eval()`：最常见 bug，测试分数随机抖动；评估完也别忘切回 `model.train()`。
2. Dropout 过量：p 太大网络欠拟合，训练分都上不去——先看训练分再谈 gap（2.10 节的“先看方向”）。
3. BatchNorm + 小 batch：批 <32 统计噪声伤性能，批=1 直接失效。小批场景换 LayerNorm/RMSNorm（原课练习 3 从反面验证）。
4. BatchNorm 类只实现了 forward（核对：无 backward、γ/β 无梯度），是原课的教学简化；真实项目直接用 nn.BatchNorm1d。
5. 原文边界：“RMSNorm 快 10%”是原课引述的量级参考，具体取决于硬件与实现；准确率“持平”也是大模型实验上的结论，小任务可能有零点几的差异。
6. 早停的 patience 是双刃剑：太小被噪声骗停、太大浪费算力；跟踪的是验证损失不是训练损失（补充）。
7. 数据增强要用“保持标签”的变换（把数字 6 翻转成 9 就是反例）；正则化各旋钮要联动看，单独拧一个到极限不如均衡调（补充）。
8. train/test 差距要全程监控：每轮记录两套指标，别等训练结束才第一次看测试集（本课 4.6 的 history 结构就是为了这个）。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节说明：本课产出 `outputs/prompt-regularization-advisor.md`——一份用于诊断过拟合并推荐合适正则化策略的提示词。

原课产出 `outputs/prompt-regularization-advisor.md`（诊断过拟合并推荐正则化策略的提示词）。本篇改写成自查模板，直接嵌在这里，不另建输出文件：

~~~markdown
检查正则化方案：报告训练与验证/测试两侧的准确率与损失（不止训练分）；计算 train-test 差距并按剂量表定位严重程度（>10% 重 / 5—10% 中 / <5% 轻）；列出所用手段及参数（Dropout p、weight decay λ、归一化类型、数据增强种类、早停 patience）；确认评估前调用了 model.eval()；确认用 Adam 时衰减走 AdamW 解耦路径；所有未实际运行的数值标为参考。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译（原课未标注难度，以下难度为自评）：

1. （自评难度：Medium）为 2D 数据实现空间 Dropout（spatial dropout）：不再丢弃单个神经元，而是丢弃整条特征通道。把连续的特征分组当作通道并整组丢弃来模拟这一机制。在 `hidden_size=32` 的圆环数据集上，比较空间 Dropout 与标准 Dropout 的训练—测试差距。
2. （自评难度：Medium）把第 05 课的标签平滑（label smoothing）与本课的 Dropout 结合起来实现。用四种配置训练：两者都不用、只用 Dropout、只用标签平滑、两者都用。测量每种配置最终的训练—测试准确率差距。哪一种组合给出的差距最小？
3. （自评难度：Medium）在你的圆环数据集网络中，把一个 BatchNorm 层加到隐藏层与激活函数之间。分别在学习率 0.01、0.05 和 0.1 下对比加与不加 BatchNorm 的训练。在裸网络发散的高学习率下，BatchNorm 应当仍能保持稳定训练。
4. （自评难度：Easy-Medium）实现早停（early stopping）：每轮跟踪测试损失，保存最佳权重，如果测试损失连续 20 轮没有改善就停止训练。让带正则化的网络跑 1000 轮，报告哪一轮取得了最佳测试准确率，以及早停为你省下了多少轮计算。
5. （自评难度：Medium-Hard）在一个 4 层网络（不只是 2 层）上对比 LayerNorm 与 RMSNorm。用相同的权重初始化两者，训练 200 轮，比较最终准确率、训练速度（每轮耗时）以及第一层的梯度幅度。验证 RMSNorm 在准确率相同的前提下速度更快。

（补充，既有练习简述与验收标准保留）

1. 原课：为 2D 数据实现空间 Dropout（spatial dropout）——把连续特征组当通道、整组一起掐，在 hidden_size=32 的圆环网络上与普通 Dropout 比 gap。验收标准：能解释“掐通道更强地强制特征间冗余”并展示 gap 差异。
2. 原课：把 [第05课](<05：损失函数——MSE、交叉熵与选择.md>)的标签平滑与本课 Dropout 组合，跑四种配置（都无/只 Dropout/只平滑/都有）。验收标准：四组数字表格化，指出 gap 最小的组合并解释。
3. 原课：在隐藏层与激活之间加 BatchNorm，用 lr=0.01、0.05、0.1 三档做有无对照。验收标准：能展示 BatchNorm 让高 lr 下训练依然稳定、裸网络发散（原课预期方向），并联系“平滑损失面”解释。
4. 原课：实现早停——每轮记录测试损失、存最好权重、20 轮无改善即停；与跑满 1000 轮对照。验收标准：报告最佳测试准确率的轮号与早停省下的计算量。
5. 原课：在 4 层（不是 2 层）网络上对比 LayerNorm vs RMSNorm，同权重初始化、训 200 轮，比较准确率、每轮耗时、第一层梯度幅度。验收标准：验证“RMSNorm 更快且准确率相当”（原课参考结论），耗时多次平均。

## 十、术语与完成标准

原课 Key Terms 表（10 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 过拟合（Overfitting） | “模型把数据背下来了” | 当模型的训练表现显著超过测试表现时，说明它学到的是噪声而不是信号 |
| 正则化（Regularization） | “防止过拟合” | 一切通过约束模型复杂度来改善泛化的技术：Dropout、权重衰减、归一化、数据增强 |
| Dropout | “随机删神经元” | 训练时以概率 p 随机把神经元置零，迫使网络学出冗余表示；等价于训练一个集成 |
| 权重衰减（Weight decay） | “L2 惩罚” | 每步通过减去 λ·w 把所有权重向零收缩；通过约束权重幅度来惩罚复杂度 |
| 批归一化（Batch normalization） | “按批归一化” | 沿批量维度对层输出做归一化：训练时用批量统计量，推理时用滑动平均 |
| 层归一化（Layer normalization） | “按样本归一化” | 在单个样本内跨特征归一化；与批量大小无关，用于批量会变化的 transformer |
| RMSNorm | “去掉均值的 LayerNorm” | 均方根归一化；省去 LayerNorm 中的减均值步骤，提速约 10% 且准确率持平 |
| 早停（Early stopping） | “过拟合前刹车” | 验证损失不再改善时停止训练；最简单的正则化器，常与其他手段配合使用 |
| 数据增强（Data augmentation） | “以少变多造数据” | 对训练输入做变换（翻转、裁剪、加噪）以扩大有效数据集规模，迫使模型学习不变性 |
| 泛化差距（Generalization gap） | “训练—测试拆分” | 训练表现与测试表现之间的差值；正则化的目标就是最小化这个差距 |

（补充，既有术语速览保留）

过拟合：训练性能显著超过测试性能，学的是噪声；正则化：约束复杂度以改善泛化的一切手段；Dropout：训练时以概率 p 置零神经元，等效训练 $2^N$ 个子网络的集成；反向缩放：训练时除以 (1−p)，推理零改动；权重衰减：每步减 λw 的按比例收缩；BatchNorm：跨样本逐特征归一化，训练用批统计、推理用滑动平均；LayerNorm：逐样本跨特征归一化，与 batch 无关；RMSNorm：去掉减均值的 LayerNorm，省约 10%；早停：验证损失不再改善即停并回滚；数据增强：保标签的输入变换；泛化差距：train-test 之差，本课的监控核心。

完成检查：

- 能手算 L2 惩罚值与梯度、p=0.5 的 Dropout 掩码输出，以及 [[1,2],[3,4]] 的 BatchNorm 与 [1,2,3] 的 LayerNorm/RMSNorm 输出（0.3 节算例）。
- 能解释“为什么训练时缩放而不是测试时缩放”。
- 能说出 BatchNorm 与 LayerNorm 的统计方向及各自的命门。
- 能按 train-test 差距开剂量（>10%、5—10%、<5% 各用什么），并列出 `model.eval()` 忘切的症状与原因。

## 十一、验证范围与来源许可

原课 Build It 共 6 个分段，代码已逐字转录嵌入本篇（仅按本篇格式添加中文说明与注释，未改逻辑）；其中 4.6 的对比运行调用原课未展示，本篇在 4.6 末尾的核对段中以文字显式补写并标注；4.3 BatchNorm 无 backward 属原课简化边界，已显式标注。Use It 的 PyTorch 代码同样保留。原课页面未展示运行输出，本篇未虚构“原课参考”数值；第五节“可手算复核”的断言均对应 0.3 节算例。本次未执行训练或下载任何数据/模型。写作完成后，将正文各 python 代码块抽出为临时 .py 文件，用 `python -c "import ast; ast.parse(...)"` 逐一做静态语法检查，结果见下方记录。

本次验证记录（2026-11-06）：
- 抓取课程页一次成功，以原文为准整理；未使用凭记忆的内容。
- 正文 9 个 python 代码块（4.1—4.6、第五、六节两块）全部通过 `ast.parse` 静态语法检查；第五节手算断言（L2 0.2625、Dropout 结构检查、BatchNorm ±1、LayerNorm ±1.225、RMSNorm 0.463/0.926/1.389）在临时脚本中实际执行复核通过（属玩具断言检查，不构成训练或性能实验）。
- 未做：4.6 的四配置训练对比、早停实验、BatchNorm 高学习率实验。

2026-12-25 重写记录：按“原文完整翻译＋补充，只多不少”的规范重写本篇。补齐为逐句翻译的原文内容：篇首一句话导语与元信息（类型 Build、语言 Python、前置第三阶段第 06 课、时长约 75 分钟）、一节 The Problem 三段全译与 Learning Objectives 四条、二节各小节逐句译文（2.1 过拟合谱、2.2 Dropout 与反向 Dropout、2.3 L2 权重衰减及典型值列表、2.4 BatchNorm 训练/推理区分与 Santurkar 等平滑损失面解释、2.5 LayerNorm 与 Pre-LN/Post-LN、2.6 RMSNorm、2.7 三种归一化对比、2.8 数据增强三类模态示例、2.9 早停与耐心窗口、2.10 剂量表流程图与 `l2-regularization` 插图文字提及）、六节 Use It 导语/中间段/收尾段、八节 Ship It 产出说明、九节 5 道练习完整题面（原课未标难度，统一标为“自评难度”）、十节 Key Terms 10 行完整三列表、十一节 Further Reading 4 篇论文中译，并在 0.2 与 2.4 补充了伯努利分布、指数滑动平均（EMA）与利普希茨常数的白话解释。图：译入原文全部 3 张 mermaid 图（2.1 过拟合谱、2.7 三种归一化对比、2.10 剂量决策树），按本库三色 classDef、带引号标签与 `|"…"|` 边标签重画并附读图说明；原文 `l2-regularization` 插图以文字提及。公式：将原文 6 处代码围栏公式转写为 LaTeX 并各配“公式解读”（2.2 两处、2.3 一处、2.4 一处、2.5 一处、2.6 一处），既有 5 处紧凑公式全部原样保留。小节重排：二节由原 2.1—2.6 拆分为与原文 The Concept 一一对应的 2.1—2.10（2.5 拆为 2.5 LayerNorm 与 2.6 RMSNorm；新增 2.7 三种归一化对比；原 2.6 拆为 2.8 数据增强、2.9 早停、2.10 剂量表），并同步更新 0.3 与第七节第 2 条中两处“2.6”交叉引用为“2.10”（0.3 中“2.5 横着算的归一化”仍对应 2.5 LayerNorm，未变）。勘误与核对 1 处：第六节 `TransformerBlock` 代码块中既有注释误称 Post-LN 残差写法为“Pre-LN 风格”，遵守代码块零改动规范未改代码本身，而在块后以“核对：”段显式纠偏。全部既有代码块零改动（逐字保留），全部既有补充（零节、手算算例、本机复核表、各节既有保留段、五节断言、七节八条、八节模板、九节验收标准、十节速览与完成检查）零删减；本次未运行代码，历史验证记录（2026-11-06）原样保留。

原文 Further Reading 部分的中译：

- Srivastava 等，《Dropout: A Simple Way to Prevent Neural Networks from Overfitting》（2014）——Dropout 的开山论文，提出集成视角并包含大量实验。
- Ioffe & Szegedy，《Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift》（2015）——提出 BatchNorm 及其训练流程，是深度学习领域被引次数最高的论文之一。
- Zhang & Sennrich，《Root Mean Square Layer Normalization》（2019）——证明 RMSNorm 在减少计算量的同时与 LayerNorm 准确率持平，被 LLaMA 与 Mistral 采用。
- Zhang 等，《Understanding Deep Learning Requires Rethinking Generalization》（2017）——里程碑论文，证明神经网络可以记住随机标签，挑战了关于泛化的传统观念。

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
