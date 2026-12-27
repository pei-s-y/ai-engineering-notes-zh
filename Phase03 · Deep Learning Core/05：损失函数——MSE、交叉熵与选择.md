# 05：损失函数——MSE、交叉熵与选择

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/03-deep-learning-core/05-loss-functions) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/03-deep-learning-core/05-loss-functions/docs/en.md)。原题：Loss Functions。原文一句话导语：“你的网络做出了一个预测，真实标签却说了另一回事。它错得有多离谱？那个数字就是损失。选错了损失函数，你的模型就会彻头彻尾地去优化一件错误的事。”原文元信息：类型 Build；语言 Python（注：仓库 `code/` 另含 `main.jl`）；前置第三阶段第 04 课（激活函数）；时长约 75 分钟。

## 零、初学者先读：模型唯一真正优化的那个数

> 2026-11-06 整理的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。[第04课](<04：激活函数——非线性、ReLU与饱和区.md>)给了网络非线性表达能力，本课决定“往哪个方向学”；[第06课](<06：优化器——从SGD到Adam.md>)的优化器只是让这个数变小的机器。

### 0.1 先理解这一课在做什么

模型真正优化的不是准确率、不是 F1，只有损失函数（loss function）这一个数：优化器拿它的梯度去调权重。损失函数没写对，模型就会找到“数学上最省钱”的方式去满足它——而那几乎从来不是你想要的。原课的招牌例子：二分类（各占一半）用 MSE 训练，模型发现“对一切都预测 0.5”就能把平均 MSE 压到 0.25 这个“不学任何东西也能达到的最小值”；换成交叉熵（cross-entropy），预测 0.5 的损失是 −log(0.5)=0.693（很贵），预测 0.99 且对了只有 0.01（很便宜）——模型被逼着把预测推向 0 或 1。选损失 = 定义“错”的含义，是分类问题里和选架构同等重要的决定。本课还要顺带走三个进阶损失：标签平滑、对比损失、焦点损失。

### 0.2 本课术语先翻成白话

- 损失函数（loss function）=把“预测和真实的差距”写成一个可导的数，越小越好
- MSE（均方误差）=误差平方的平均，回归默认
- 梯度（gradient）=损失对预测（或参数）的导数，指出“怎么改能让损失变小”
- 交叉熵（cross-entropy）=用 −log(预测概率) 惩罚错误，分类的标准损失
- BCE（二元交叉熵，Binary Cross-Entropy）=两个类版本的交叉熵
- CCE（分类交叉熵，Categorical Cross-Entropy）=多类版本，配 one-hot 标签
- one-hot（独热编码）=类别标签写成 [0,0,1,0] 这种“只有正确类是 1”
- logit=softmax/sigmoid 之前的原始分数
- 数值裁剪（clipping）=把概率夹在 [ε, 1−ε] 内，避免 log(0) 算出 −∞
- 标签平滑（label smoothing）=把硬标签 0/1 软化成 0.01/0.91 之类，防过度自信
- 对比损失（contrastive loss）=没有标签时用“相似/不相似”定义的损失，拉近正对、推开负对
- InfoNCE / NT-Xent=对比损失的“分类化”版本：在一批相似度上做 softmax 交叉熵
- 温度（temperature）=除在相似度/logit 上的标量，越小分布越尖锐
- triplet 损失（triplet loss）=锚点-正例-负例三元组，要求正例比负例至少近一个 margin
- 焦点损失（focal loss）=交叉熵乘 $(1-p_t)^\gamma$，压低简单样本的权重，处理类别不平衡

### 0.3 用小数字走一遍

两条数据：预测 [0.9, 0.3]，真实 [1.0, 0.0]（第一条是正类、第二条是负类）。

**MSE。** 误差：0.9−1=−0.1，0.3−0=0.3。MSE = ((−0.1)² + 0.3²)/2 = (0.01+0.09)/2 = **0.05**。对每条预测的梯度 = 2(p−t)/n：第一条 2×(−0.1)/2 = −0.1（预测要变大），第二条 2×0.3/2 = 0.3（预测要变小）。注意梯度与误差成**线性**比例。

**BCE。** 第一条：y=1，p=0.9，损失 = −ln(0.9) ≈ 0.105；第二条：y=0，p=0.3，损失 = −ln(1−0.3) = −ln(0.7) ≈ 0.357。平均 ≈ (0.105+0.357)/2 ≈ **0.231**。梯度 = −y/p + (1−y)/(1−p)：第一条 −1/0.9 ≈ −1.111；第二条 1/0.7 ≈ 1.429。同样大小 0.1 的“差 0.1 没到 1”与“多 0.3 越过 0”，交叉熵给的梯度比 MSE 狠得多——这就是它纠正自信错误的速度来源。

**“预测 0.5”惨案。** 真值 0 或 1、预测恒 0.5：每条 MSE = 0.25（不学习也能达到）；每条 CE = −ln(0.5) ≈ 0.693，交叉熵不奖励偷懒。若预测 0.01 而真值是 1：CE = −ln(0.01) = 4.605，是 0.693 的 6.6 倍——自信地错，重罚。

**softmax + CCE。** 三个类的 logit [2, 0, 0]，正确类是第 0 类：$e^2≈7.389$，$e^0=1$、$e^0=1$，和 9.389，概率 ≈ [0.787, 0.107, 0.107]。CCE = −ln(0.787) ≈ 0.239。梯度有个漂亮的化简：概率 − one-hot = [0.787−1, 0.107, 0.107] = [−0.213, 0.107, 0.107]。正确类的 logit 要加 0.213、其余各减 0.107（三者和为 0，softmax 的和不变性质）。

**标签平滑。** 10 类、α=0.1：正确类目标 = 0.9+0.1/10 = 0.91，其余每类 = 0.01。模型不再被迫把 logit 推向无穷大去逼近概率 1。

以上是用于理解的算例，不是新增的训练或性能实测。

把本课的损失零件排一张对比表（损失优先视角；按任务反查的速查表见 2.8，两张互补）：

| 损失 | 一句话定义 | 梯度脾气 | 病 / 坑 | 用在哪 |
|---|---|---|---|---|
| MSE | 误差平方的平均 | 与误差线性；配 sigmoid 会被饱和区压扁 | 分类躺平 0.5；离群点绑架全局 | 回归 |
| MAE / Huber | 绝对值 / 小误差平方、大误差线性 | 线性，对离群点不敏感 | MAE 在零点不可导 | 抗离群的回归 |
| BCE | −log 被押注一方的概率 | 错得越自信、梯度越狠（1/p 发散） | log(0) 必须 clip | 二分类（配 sigmoid） |
| CCE | −log 正确类概率 | 化简成“概率−one-hot” | 必须配 softmax＋one-hot | 多分类 |
| 标签平滑 | 把 0/1 软化成 0.91/0.01 | 同 CCE，但不逼概率到 1 | α 过大等于教模型出错 | 防过度自信的补丁 |
| Focal | CE 乘 $(1-p_t)^\gamma$ | 简单样本降权、难样本保权 | γ 太猛训练信号变稀 | 类别不平衡 |
| InfoNCE | 相似度上的温度化 softmax 交叉熵 | 温度越小、梯度越尖 | 嵌入塌缩；温度敏感 | 自监督对比 |
| Triplet | 正例至少比负例近一个 margin | 负例够远就零梯度 | 依赖难例挖掘 | 三元组嵌入 |

（本机复核）两个小实验，把“梯度脾气”这一列走一遍数字：

- **实验一（谁纠正错误快）：** 0.3 那两条数据，MSE 梯度 [−0.1, 0.3]、BCE 梯度 [−1.111, 1.429]——同样“差 0.1 没到 1”，BCE 的梯度约 11 倍；“多 0.3 越过 0”约 4.8 倍。这就是交叉熵纠正自信错误的速度来源。
- **实验二（饱和区里谁还喊得动）：** 自信地错——预测 0.01、真值 1。梯度传到 logit 时：BCE 路线化简成 p−t=−0.99（几乎全额送达）；MSE 路线是 2(p−t)·p(1−p)≈−0.0196（被 sigmoid 饱和压扁约 50 倍）。2.4 说的“MSE 双重减速”的第二重就是这个数。

### 0.4 怎样连接到正文代码

按顺序读：Step 1 的 `mse`/`mse_gradient`（0.3 节第一段）；Step 2 的 `binary_cross_entropy`/`bce_gradient`（注意 eps 裁剪）；Step 3 的 softmax+CCE 和它的“梯度=概率−one-hot”化简；Step 4 标签平滑版 CCE；Step 5 简化 InfoNCE（先看 `cosine_similarity`，再看减最大值的 softmax 技巧）；Step 6 是把第04课的网络分别用 MSE 和 BCE 训练的对比类。所有函数都吃普通列表，先手算再读代码，每个数字都能对上。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么“用 MSE 做二分类”会收敛到“全预测 0.5”？

**参考答案：** 两类各占一半时，0.5 是让平方误差期望最小的常数预测：任何偏离都会在一半样本上产生更大误差。MSE 对“自信错误”只给线性惩罚，模型没有动力冒险；交叉熵用 −log 把自信错误（p→0 而真值 1）的损失推到无穷大，逼模型表态。

**问题2：** 为什么 `binary_cross_entropy` 里要 clip？

**参考答案：** 模型可能输出恰好 0 或 1（浮点舍入或 sigmoid 饱和），而真值是另一边时 −log(0) = −∞，损失直接爆掉。裁剪到 [1e-15, 1−1e-15] 给了个有限值，梯度也存在。

**问题3：** softmax+交叉熵的梯度为什么恰好是“概率减 one-hot”？

**参考答案：** 这是两个函数的导数相乘后大量项相消的结果（分母的指数和求导与分子相消）。正因为这个简洁性，两者总是配对使用——这也是 PyTorch 用 `F.cross_entropy` 直接吃 logit 的原因之一。

能对上这组小数字后，进入下面的推导与代码。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

在分类问题上最小化 MSE 的模型，会自信地对一切都预测 0.5。它确实在最小化损失，也同样毫无用处。

损失函数是你的模型唯一真正优化的东西。不是准确率，不是 F1 分数，也不是你向经理汇报的任何指标。优化器取损失函数的梯度，调整权重让这个数字变小。如果损失函数没有捕捉到你真正在乎的事，模型就会找到数学上最省事的办法去满足它，而那种办法几乎从来不是你想要的。

看一个具体例子。你有一个二分类任务：两个类，50/50 对半分，你选用 MSE 作为损失。模型对每一条输入都预测 0.5。平均 MSE 是 0.25——这是不真正学到任何东西的前提下所能达到的最小值。模型毫无区分能力，但从技术上讲它确实把你的损失函数最小化了。换成交叉熵，同一个模型就被迫把预测推向 0 或 1，因为 $-\log(0.5) = 0.693$ 是个很糟糕的损失，而 $-\log(0.99) = 0.01$ 会奖励自信且正确的预测。损失函数的选择，就是“学会解决问题的模型”和“钻指标空子的模型”之间的分水岭。

事情还会更糟。在自监督学习（self-supervised learning）中，你甚至连标签都没有。对比损失（contrastive loss）完全定义了学习信号：什么算相似、什么算不同，以及模型应该多用力把它们推开。对比损失一旦设计错，你的嵌入向量就会塌缩成同一个点——每条输入都映射到同一个向量。技术上零损失，实际上毫无价值。

（补充，既有概括保留）

网络能算出预测了，接下来要回答：这个预测有多错？这个数决定优化器把权重往哪推。损失是模型唯一真正优化的东西；报告给老板的准确率只是副产品。选错损失有三种典型后果：（1）分类用 MSE → “全预测 0.5”的躺平最优解；（2）不平衡数据用普通交叉熵 → 被海量简单样本淹没；（3）自监督里对比损失设计错 → 所有嵌入塌缩成同一个点，损失为零、模型无用。本课从零实现 MSE、BCE、CCE、InfoNCE 并做 MSE vs 交叉熵的训练对比。

原课学习目标（Learning Objectives）的翻译：

- 从零实现 MSE、二元交叉熵、分类交叉熵与对比损失（InfoNCE）及其梯度。
- 通过演示“对一切都预测 0.5”的失败模式，解释为什么 MSE 在分类任务上会失效。
- 将标签平滑应用到交叉熵上，并说明它如何防止过度自信的预测。
- 为回归、二分类、多分类与嵌入学习任务选择正确的损失函数。

## 二、核心概念与推导

### 2.1 MSE：回归默认

原文导语：回归任务的默认选择。计算预测值与目标值之差的平方，再对所有样本取平均。

$$\text{MSE} = \frac{1}{n}\sum (y_{\text{pred}} - y_{\text{true}})^2$$

公式解读：$y_{\text{pred}}$ 是模型预测值，$y_{\text{true}}$ 是真实目标值，$n$ 是样本数；括号内是单样本误差，平方既消除正负号抵消、又把大误差按平方级放大，再除以 $n$ 得到单样本平均代价。与后文梯度式直接相连：正是因为平方光滑可导，求导才得到干净的线性误差项。

原文：为什么要取平方：它按平方级惩罚大误差。误差为 2 的代价是误差为 1 的 4 倍，误差为 10 则是 100 倍。这使 MSE 对离群点（outliers）很敏感——单条极其离谱的预测就会主导整个损失。

原文：看一组真实数字：如果你的模型预测房价，在大多数房子上只差 10,000 美元，但在一栋豪宅上差了 200,000 美元，MSE 会激进地试图修好那一栋豪宅，从而可能伤及其他 99 栋房子的表现。

原文：MSE 对预测值的梯度是：

$$\frac{\partial \text{MSE}}{\partial y_{\text{pred}}} = \frac{2}{n}(y_{\text{pred}} - y_{\text{true}})$$

公式解读：$\partial \text{MSE}/\partial y_{\text{pred}}$ 是损失对单条预测值的偏导；常数 2 来自平方项求导，除以 $n$ 来自取平均，而 $(y_{\text{pred}} - y_{\text{true}})$ 就是误差本身。直觉上，梯度与误差成正比——预测高了梯度为正（往下调），预测低了梯度为负（往上调）；这也直接引出下文它与交叉熵在梯度脾气上的分歧。

原文：与误差呈线性关系。更大的误差得到更大的梯度。这对回归来说是特性（大误差需要大修正），对分类来说则是缺陷（在分类里你希望按指数级、而不是线性地惩罚自信的错误答案）。

（补充，既有内容保留）

$$\text{MSE}=\frac{1}{n}\sum(y_{\text{pred}}-y_{\text{true}})^2,\qquad \frac{\partial\text{MSE}}{\partial y_{\text{pred}}}=\frac{2}{n}(y_{\text{pred}}-y_{\text{true}})$$

平方让大误差被平方级放大：误差 2 的代价是误差 1 的 4 倍、误差 10 是 100 倍。代价是离群点敏感——房价预测里大多数房子差 1 万、一栋豪宅差 20 万时，MSE 会过度迁就那一栋，可能伤到其余 99 栋（原课的“真实数字”示例）。梯度对误差是线性的：大误差给大梯度，回归里这是特性（大错需要大修正）。

### 2.2 二元交叉熵：分类的标准答案

（注：原文将二元交叉熵与分类交叉熵合并在 `Cross-Entropy Loss` 一节下，本笔记为保持小节编号稳定，将总导语与二元交叉熵放在 2.2，分类交叉熵放在 2.3。）

原文导语：分类任务的损失函数。它植根于信息论（information theory）——衡量预测概率分布与真实分布之间的散度（divergence）。（补充：散度可直观理解为“用预测分布去编码真实分布时多花出的代价”，两分布越接近，散度越小，完全一致时达到最小。）

原文：**二元交叉熵（Binary Cross-Entropy，BCE）：**

$$\text{BCE} = -\left(y \cdot \log(p) + (1 - y) \cdot \log(1 - p)\right)$$

公式解读：$y \in \{0, 1\}$ 是真实二元标签，$p \in (0, 1)$ 是模型预测为类别 1 的概率。两项像一个二选一开关：$y=1$ 时只留 $-\log(p)$，$y=0$ 时只留 $-\log(1-p)$；无论哪一种，本质都是取“真实那一类所分到的预测概率”的负对数。

原文：其中 $y$ 是真实标签（0 或 1），$p$ 是预测概率。

原文：为什么 $-\log(p)$ 有效：当真实标签为 1 且你预测 $p = 0.99$ 时，损失是 $-\log(0.99) = 0.01$；当你预测 $p = 0.01$ 时，损失是 $-\log(0.01) = 4.6$。那 460 倍的差距正是交叉熵奏效的原因——它残酷地惩罚自信的错误预测，而对自信的正确预测几乎不加惩罚。

原文：梯度讲的是同一个故事：

$$\frac{\partial \text{BCE}}{\partial p} = -\frac{y}{p} + \frac{1 - y}{1 - p}$$

公式解读：这是对 $p$ 直接求导的结果——第一项 $-y/p$ 在 $y=1$ 时生效，第二项 $(1-y)/(1-p)$ 在 $y=0$ 时生效。分母上的 $p$ 或 $1-p$ 决定了它的“脾气”：预测离真相越远、分母越趋近 0，梯度就越剧烈发散；这为 2.4 节“抵消 sigmoid 饱和区”埋下了伏笔。

原文：当 $y = 1$ 且 $p$ 接近 0 时，梯度是 $-1/p$，趋向负无穷。模型会收到一个极其庞大的信号去纠正自己的错误。当 $p$ 接近 1 时，梯度微乎其微——已经对了，没什么可改的。

（补充，既有内容保留）

$$\text{BCE}=-\left(y\log p+(1-y)\log(1-p)\right),\qquad \frac{\partial\text{BCE}}{\partial p}=-\frac{y}{p}+\frac{1-y}{1-p}$$

−log(p) 的威力：真值 1、预测 0.99 → 损失 0.01；预测 0.01 → 损失 4.6（460 倍差距）。梯度更直白：真值 1、p 趋 0 时梯度是 −1/p 趋 −∞——模型收到一个巨大的“快改”信号；已经对了则梯度趋 0，不再瞎动。

### 2.3 分类交叉熵：多类版本

原文导语：**分类交叉熵（Categorical Cross-Entropy）：**用于带独热编码（one-hot）目标的多分类任务。

$$\text{CCE} = -\sum y_i \cdot \log(p_i)$$

公式解读：下标 $i$ 遍历所有类别，$y_i$ 是独热目标向量的第 $i$ 位（只有正确类为 1、其余全 0），$p_i$ 是模型经 softmax 输出的第 $i$ 类概率。求和号看似遍历全部类别，但在独热标签下其实只挑出了正确类那一项的 $-\log(p_{\text{true}})$；若把硬标签换成 2.5 节的平滑标签，则所有类别都会按权重参与求和。

原文：只有真实类别会对损失有贡献（因为其他所有 $y_i$ 都是 0）。如果有 10 个类，正确类分到的概率是 0.1（随机乱猜），损失就是 $-\log(0.1) = 2.3$；如果正确类分到的概率是 0.9，损失就是 $-\log(0.9) = 0.105$。模型学会把概率质量集中到正确答案上。

（补充，既有内容保留）

$$\text{CCE}=-\sum_i y_i\log p_i$$

one-hot 标签下只有正确类贡献损失。10 类问题：正确类概率 0.1（瞎猜）→ 损失 −log(0.1)=2.3；概率 0.9 → 0.105。模型学会把概率质量集中到正确答案上。

### 2.4 为什么 MSE 在分类上失灵

原文用一张图把 MSE 与交叉熵在分类上的数值和梯度行为并排对比：

```mermaid
flowchart TD
    subgraph MSEBox["MSE 用于分类"]
        P1["对类别 1 预测 0.5<br/>MSE ＝ 0.25"]
        P2["对类别 1 预测 0.9<br/>MSE ＝ 0.01"]
        P3["对类别 1 预测 0.1<br/>MSE ＝ 0.81"]
    end
    subgraph CEBox["交叉熵用于分类"]
        C1["对类别 1 预测 0.5<br/>CE ＝ 0.693"]
        C2["对类别 1 预测 0.9<br/>CE ＝ 0.105"]
        C3["对类别 1 预测 0.1<br/>CE ＝ 2.303"]
    end
    P3 -->|"MSE 梯度在<br/>饱和区趋平"| Slow["修正缓慢"]
    C3 -->|"CE 梯度在错误<br/>答案附近爆发"| Fast["修正迅速"]
    classDef mseFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef ceFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class P1,P2,P3 mseFill
    class C1,C2,C3 ceFill
    class Slow,Fast outFill
```

（对应原文 mermaid 图翻译重画：黄色＝MSE 在不同预测值下的损失情形，蓝色＝交叉熵在同样预测值下的损失情形，绿色＝面对自信错误时的修正结果。）读图两句：同样把真值 1 错预测成 0.1，MSE 的损失只是 0.81 且梯度在 sigmoid 饱和区被压扁，导致修正缓慢；交叉熵的损失飙到 2.303 且梯度在错误答案附近爆发，带来迅速修正。

原文：当预测值接近 0 或 1 时，MSE 的梯度会变平（由于 sigmoid 饱和）。交叉熵的梯度弥补了这一点——$-\log$ 抵消了 sigmoid 的平坦区，恰好在最需要的地方给出强劲的梯度。

（补充，既有内容保留）

两个原因叠加。第一（0.3 节的“0.5 惨案”）：MSE 允许躺平解。第二：MSE 梯度经过 sigmoid 时还要乘一次 sigmoid 导数，而 sigmoid 在输出接近 0 或 1 时饱和（导数趋 0），错误越自信、修正信号反而越弱。交叉熵的 −log 恰好抵消 sigmoid 的平坦区：p 趋 0 时 −log 的 1/p 发散盖过饱和，梯度该大的时候就是大。原课的表述：MSE 的梯度在饱和区变平 → 修正慢；CE 的梯度在错误答案附近爆发 → 修正快。

### 2.5 标签平滑：不许过度自信

原文导语：标准的独热标签声称“这 100% 是第 3 类，0% 是其他所有类”。这是一个很强硬的断言。标签平滑（label smoothing）把它软化：

$$\text{smooth\_label} = (1 - \alpha) \cdot \text{one\_hot} + \frac{\alpha}{\text{num\_classes}}$$

公式解读：$\alpha \in (0, 1)$ 是平滑系数，$\text{one\_hot}$ 是原始硬标签向量，$\text{num\_classes}$ 是总类别数。公式把总概率质量中的 $1-\alpha$ 留给原标签，把抽出来的 $\alpha$ 均匀撒给所有类别（包括正确类自身），让目标分布既保留主峰又不出现极端的 0 和 1。

原文：取 $\alpha = 0.1$、10 个类时：目标不再是 `[0, 0, 1, 0, ...]`，而变成 `[0.01, 0.01, 0.91, 0.01, ...]`。模型瞄准的是 0.91 而不是 1.0。

原文：为什么这有效：一个试图经由 softmax 输出恰好 1.0 的模型，必须把 logit 推向无穷大。这会导致过度自信、伤害泛化，并让模型在面对分布偏移（distribution shift）时变得脆弱。（补充：分布偏移指线上真实数据的统计分布与训练数据不再一致，过度自信的模型在偏移样本上往往给出接近 1.0 的错误概率。）标签平滑（在 $\alpha = 0.1$ 时）把目标封顶在 0.9 左右（补充核对：原文写 0.9，10 类时精确值为 $1 - 0.1 + 0.01 = 0.91$，类别数很大时趋近 $1 - \alpha = 0.9$），使 logit 保持在合理范围内。GPT 以及大多数现代模型都在使用标签平滑或其等价物。

（补充，既有内容保留）

$$\text{smooth}=(1-\alpha)\cdot\text{one\_hot}+\frac{\alpha}{K}$$

硬标签要求“这是 100% 的第 3 类”。要经 softmax 输出恰好 1.0，logit 必须推向无穷——导致过度自信、泛化差、对分布偏移脆。α=0.1、10 类时目标变成“正确类 0.91、其余各 0.01”，logit 被封在合理范围。GPT 等现代模型都在用等价机制（原课陈述）。

### 2.6 对比损失：没有标签时的学习信号

原文导语：没有标签，没有类别。只有成对的输入以及一个问题：它们是相似还是不同？

原文：**SimCLR 风格的对比损失（NT-Xent / InfoNCE）：**

原文：取一张图像，为它造出两个数据增强视图（裁剪、旋转、色彩抖动）。它们构成“正对”（positive pair）——应当拥有相似的嵌入向量。同一个 batch 里的其他每一张图都与它构成“负对”（negative pair）——应当拥有不同的嵌入向量。

$$L = -\log \frac{\exp(\text{sim}(z_i, z_j) / \tau)}{\sum \exp(\text{sim}(z_i, z_k) / \tau)}$$

公式解读：$z_i, z_j$ 是正对的嵌入向量，$z_k$ 遍历分母中的对比候选（正对与批内负对），$\text{sim}(\cdot,\cdot)$ 是余弦相似度（补充：两向量夹角的余弦值，取值 $[-1, 1]$，只看方向不看长度），$\tau$ 是温度超参数。整个分式就是“在缩放后的相似度上做一次 softmax”，再套 $-\log$——因此 InfoNCE 本质上就是把对比学习伪装成了“从一堆候选里把唯一正对挑出来”的多分类交叉熵。

原文：其中 `sim()` 是余弦相似度，$z_i$ 与 $z_j$ 是正对，求和覆盖所有负例（补充核对：在标准 InfoNCE/NT-Xent 以及本课 Step 5 代码中，分母包含正对本身与所有负例，使分式处于 $(0,1]$ 内构成合法概率），$\tau$（温度，temperature）控制分布的尖锐程度。更低的温度 = 更难的负例 = 更激进的分离。

原文：看一组真实数字：batch size 为 256 意味着每个正对配有 255 个负例。温度 $\tau = 0.07$（SimCLR 默认值）。这个损失看起来就像在相似度上做 softmax——它希望正对的相似度在全部 256 个选项中排第一。

原文：**三元组损失（Triplet Loss）：**

原文：接收三个输入：锚点（anchor）、正例（positive，同类）、负例（negative，异类）。

$$L = \max\left(0,\ d(\text{anchor}, \text{positive}) - d(\text{anchor}, \text{negative}) + \text{margin}\right)$$

公式解读：$d(\cdot,\cdot)$ 是嵌入空间中的距离函数（如欧氏距离），$\text{margin} > 0$ 是要求留出的最小安全间隔。只有当负例离锚点还不够远——即 $d(a,n) < d(a,p) + \text{margin}$——括号内才大于 0、产生正损失和梯度；一旦负例已经被推得足够远，$\max(0, \cdot)$ 直接截断为 0。

原文：间隔（margin，典型值 0.2–1.0）强制要求正例距离与负例距离之间至少保持一个最小差距。如果负例已经足够远，损失就是 0——没有梯度，没有更新。这让训练很高效，但也需要仔细的三元组挖掘（triplet mining，挑选靠近锚点的难负例）。

（补充，既有内容保留）

自监督学习没有标签，只有“这两个视图来自同一张图”（正对）与“其他都算负对”。SimCLR 式 InfoNCE：

$$L=-\log\frac{\exp(\text{sim}(z_i,z_j)/\tau)}{\sum_k\exp(\text{sim}(z_i,z_k)/\tau)}$$

sim 是余弦相似度、τ 是温度（SimCLR 默认 0.07）、分母对批内所有负对求和（批 256 → 255 个负对）。形式上就是“在相似度上做 softmax 交叉熵”：让正对的相似度在 256 个选项里拿第一。温度越小，分布越尖锐，负对被推得越狠。triplet 损失是另一个路线：

$$L=\max\left(0,\ d(a,p)-d(a,n)+\text{margin}\right)$$

margin（典型 0.2—1.0）规定正例必须比负例至少近多少；负例已经够远时损失为 0、无梯度——高效，但需要仔细的三元组挖掘（triplet mining，挑“难负例”）。

### 2.7 焦点损失：类别不平衡的解

原文导语：针对不平衡数据集。标准交叉熵平等对待所有分类正确的样本。焦点损失（Focal Loss）会调低简单样本的权重：

$$\text{FL} = -\alpha (1 - p_t)^\gamma \log(p_t)$$

公式解读：$p_t$ 是模型给真实类别预测出的概率，$-\log(p_t)$ 是标准交叉熵，前面乘上的 $(1-p_t)^\gamma$ 叫调制因子（$\gamma \ge 0$ 控制聚焦力度），$\alpha$ 是类别平衡系数。直觉上，模型已经很有把握答对的样本（$p_t$ 接近 1），$(1-p_t)^\gamma$ 变得极小，几乎不贡献损失；答错或犹豫的难样本（$p_t$ 很小），调制因子接近 1，保留全部梯度。

原文：其中 $p_t$ 是真实类别的预测概率，$\gamma$ 控制聚焦程度。当 $\gamma = 0$ 时，它就是标准交叉熵。当 $\gamma = 2$（默认值）时：

- 简单样本（$p_t = 0.9$）：权重 $= (0.1)^2 = 0.01$，几乎被忽略。
- 困难样本（$p_t = 0.1$）：权重 $= (0.9)^2 = 0.81$，保留完整梯度信号。

原文：焦点损失由 Lin 等人针对目标检测提出——在目标检测中 99% 的候选区域都是背景（简单负例）。没有焦点损失，模型会淹没在海量简单的背景样本里，永远学不会检测目标；有了它，模型就能把容量集中到真正重要的困难、模糊案例上。

（补充，既有内容保留）

$$\text{FL}=-\alpha(1-p_t)^\gamma\log p_t$$

$p_t$ 是正确类的预测概率。γ=0 退化为普通交叉熵；γ=2（默认）时：简单样本 $p_t=0.9$ → 权重 $(0.1)^2=0.01$（近乎忽略）；困难样本 $p_t=0.1$ → 权重 $(0.9)^2=0.81$（全力学习）。Lin 等为目标检测提出：99% 候选区域是背景（简单负例），不用焦点损失模型会淹死在简单样本里。

### 2.8 选择速查（原课决策树的表格化，补充排版）

原文 `Loss Function Decision Tree` 一节给出一张按任务类型分叉的决策树（Mermaid 翻译重画）：

```mermaid
flowchart TD
    Start["你的任务是什么？"] --> Reg{"回归？"}
    Start --> Cls{"分类？"}
    Start --> Emb{"学习嵌入？"}

    Reg -->|"是"| Outliers{"对离群点敏感？"}
    Outliers -->|"是，惩罚离群点"| MSE["使用 MSE"]
    Outliers -->|"否，对离群点鲁棒"| MAE["使用 MAE / Huber"]

    Cls -->|"二分类"| BCE["使用二元交叉熵（BCE）"]
    Cls -->|"多分类"| CCE["使用分类交叉熵（CCE）"]
    Cls -->|"类别不平衡"| FL["使用焦点损失（Focal Loss）"]
    CCE -->|"过度自信？"| LS["加上标签平滑"]

    Emb -->|"成对数据"| CL["使用对比损失"]
    Emb -->|"有三元组"| TL["使用三元组损失"]
    Emb -->|"大批量自监督"| NCE["使用 InfoNCE"]

    classDef gateFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef midFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class Start,Reg,Cls,Emb,Outliers gateFill
    class CCE midFill
    class MSE,MAE,BCE,FL,LS,CL,TL,NCE outFill
```

（对应原文 mermaid 图翻译重画：黄色＝入口与任务判断节点，蓝色＝可继续叠加补丁的中间选择，绿色＝最终推荐的损失函数。）读图两句：从顶部的任务类型分成回归、分类、嵌入学习三条主干；回归看要不要抗离群点，分类按类别数与是否不平衡落位（多分类若过度自信可再叠一层标签平滑），嵌入学习则按数据组织形式（成对／三元组／大批量自监督）选对应对比损失。

（补充，既有内容保留）

| 任务 | 首选 | 备注 |
|---|---|---|
| 回归、要罚离群点 | MSE | 平方放大大误差 |
| 回归、要抗离群点 | MAE / Huber | 线性/混合惩罚 |
| 二分类 | BCE | 配 sigmoid 输出 |
| 多分类 | CCE | 配 softmax，one-hot |
| 多分类+过度自信 | CCE + 标签平滑 | α=0.1 起步 |
| 类别不平衡 | Focal Loss | γ=2 起步 |
| 成对数据学嵌入 | 对比损失 | InfoNCE/NT-Xent |
| 有三元组 | Triplet | 注意难例挖掘 |
| 大批自监督 | InfoNCE | 温度是关键旋钮 |

### 2.9 损失地形（Loss Landscape）

原文 `Loss Landscape` 一节用一张对比图概括三类损失曲面的几何特征与适用任务：

```mermaid
flowchart LR
    subgraph Surface["损失曲面形状"]
        MSE_S["MSE<br/>光滑抛物面<br/>单一极小值<br/>易于优化"]
        CE_S["交叉熵<br/>错误答案附近陡峭<br/>正确答案附近平坦<br/>在需要处给出强梯度"]
        CL_S["对比损失<br/>存在多个局部极小值<br/>依赖 batch 组成<br/>温度控制尖锐度"]
    end
    MSE_S -->|"最适合"| Reg2["回归"]
    CE_S -->|"最适合"| Cls2["分类"]
    CL_S -->|"最适合"| Emb2["表征学习"]
    classDef gateFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef surfFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef taskFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class MSE_S,CE_S,CL_S surfFill
    class Reg2,Cls2,Emb2 taskFill
```

（对应原文 mermaid 图翻译重画：蓝色＝三类损失的曲面几何特性，绿色＝各自最适合的任务类型。）读图两句：MSE 的抛物面最规整但只适合连续回归；交叉熵“错处陡、对处平”的地形恰好服务于分类纠错；对比损失地形最复杂、局部极小值多，高度依赖 batch 负例组成与温度调节，专门用来做表征学习。

原文此处配有 `cross-entropy-loss` 插图（本笔记未收录原图），演示交叉熵损失随正确类预测概率 $p$ 变化的曲线：预测接近 1 时损失趋近 0，预测接近 0 时 $-\log(p)$ 急剧拉升，直观展示“自信答错代价极高”的惩罚形态。

## 三、操作前准备

Build It 全程只用 Python 标准库（math、random），无第三方依赖；Use It 需要 PyTorch：

~~~bash
python -m pip install torch
~~~

先激活你已有的 Python 虚拟环境；下文安装命令只供按需执行，本次没有替你安装或运行任何训练。各步函数相互独立定义，Step 6 依赖 Step 内部定义的 sigmoid 与数据生成器。

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：MSE 及其梯度

~~~python
# 本块中文说明：MSE 与逐预测的梯度。
def mse(predictions, targets):
    n = len(predictions)
    total = 0.0
    for p, t in zip(predictions, targets):
        total += (p - t) ** 2
    return total / n

def mse_gradient(predictions, targets):
    n = len(predictions)
    grads = []
    for p, t in zip(predictions, targets):
        grads.append(2.0 * (p - t) / n)  # d/dp：误差的线性函数
    return grads
~~~

用 0.3 节的两条数据手算：mse([0.9, 0.3], [1.0, 0.0])=0.05，梯度 [−0.1, 0.3]。

### 4.2 第 2 步：二元交叉熵

原文导语：`log(0)` 问题是真实存在的。如果模型对一个正样本预测出恰好为 0，`log(0)` 就是负无穷。数值裁剪（clipping）可以防止这种情况发生。

（补充，既有导读保留）

log(0) 问题是真实的：正样本被预测成恰好 0 时 log(0)=−∞。裁剪防住它。

~~~python
# 本块中文说明：BCE 与逐预测的梯度，含 eps 裁剪。
import math

def binary_cross_entropy(predictions, targets, eps=1e-15):
    n = len(predictions)
    total = 0.0
    for p, t in zip(predictions, targets):
        p_clipped = max(eps, min(1 - eps, p))  # 夹进 [eps, 1-eps]
        total += -(t * math.log(p_clipped) + (1 - t) * math.log(1 - p_clipped))
    return total / n

def bce_gradient(predictions, targets, eps=1e-15):
    grads = []
    for p, t in zip(predictions, targets):
        p_clipped = max(eps, min(1 - eps, p))
        grads.append(-(t / p_clipped) + (1 - t) / (1 - p_clipped))
    return grads
~~~

手算对照：bce([0.9, 0.3], [1.0, 0.0]) ≈ 0.231，梯度 ≈ [−1.111, 1.429]。

### 4.3 第 3 步：softmax + 分类交叉熵

原文导语：Softmax 把原始 logit 转成概率，然后我们对着独热目标计算交叉熵。

（补充，既有导读保留）

先 softmax 把 logit 变概率，再对 one-hot 目标算交叉熵。注意那个著名的化简。

~~~python
# 本块中文说明：softmax + CCE，以及“梯度=概率-one_hot”的化简。
def softmax(logits):
    max_val = max(logits)
    exps = [math.exp(x - max_val) for x in logits]  # 减最大值防溢出
    total = sum(exps)
    return [e / total for e in exps]

def categorical_cross_entropy(logits, target_index, eps=1e-15):
    probs = softmax(logits)
    p = max(eps, probs[target_index])
    return -math.log(p)

def cce_gradient(logits, target_index):
    probs = softmax(logits)
    grads = list(probs)
    grads[target_index] -= 1.0  # softmax+CE 联合求导后只剩这个
    return grads
~~~

原文：softmax 加交叉熵的梯度化简得非常漂亮：对真实类别而言就是“预测概率减 1”，对其他所有类别而言就是“预测概率”本身。这种优雅的化简并非巧合——正是 softmax 与交叉熵总是成对使用的原因。

（补充，既有手算对照保留）

手算对照：logit [2,0,0]、目标 0 类 → 概率 ≈ [0.787, 0.107, 0.107]，损失 ≈ 0.239，梯度 ≈ [−0.213, 0.107, 0.107]。这个化简不是巧合——正是 softmax 与交叉熵总是配对的原因。

### 4.4 第 4 步：标签平滑

~~~python
# 本块中文说明：标签平滑版 CCE：正确类目标是 1-α+α/K，其余 α/K。
def label_smoothed_cce(logits, target_index, num_classes, alpha=0.1, eps=1e-15):
    probs = softmax(logits)
    loss = 0.0
    for i in range(num_classes):
        if i == target_index:
            smooth_target = 1.0 - alpha + alpha / num_classes
        else:
            smooth_target = alpha / num_classes
        p = max(eps, probs[i])
        loss += -smooth_target * math.log(p)
    return loss
~~~

（核对：目标分布的总和 = (1−α+α/K) + (K−1)·α/K = 1 − α + α·K/K... 展开即 (1−α)·1 + α·(1/K)·K = 1，仍是一个合法分布；10 类 α=0.1 时正确类 0.91、其余各 0.01，与 2.5 节一致。）

### 4.5 第 5 步：简化 InfoNCE 对比损失

~~~python
# 本块中文说明：余弦相似度 + 减最大值的稳定 softmax + InfoNCE。
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return dot / (norm_a * norm_b)

def contrastive_loss(anchor, positive, negatives, temperature=0.07):
    sim_pos = cosine_similarity(anchor, positive) / temperature
    sim_negs = [cosine_similarity(anchor, neg) / temperature for neg in negatives]

    max_sim = max(sim_pos, max(sim_negs)) if sim_negs else sim_pos
    exp_pos = math.exp(sim_pos - max_sim)  # 减最大值防 exp 溢出
    exp_negs = [math.exp(s - max_sim) for s in sim_negs]
    total_exp = exp_pos + sum(exp_negs)

    return -math.log(max(1e-15, exp_pos / total_exp))
~~~

结构上这就是 4.3 的 CCE：把“正对的相似度”当成正确类、批内负对当成其他类，在相似度上做 softmax 交叉熵。温度 τ=0.07 意味着相似度被放大 14 倍后进入 softmax——分布尖锐、惩罚凶狠。

### 4.6 第 6 步：MSE vs 交叉熵训练对比

原文导语：用两种损失函数分别训练第 04 课的同一个网络（圆环数据集），观察交叉熵收敛得更快。

（补充，既有导读保留）

同一个网络（第04课的圆环数据、ReLU 隐藏层、sigmoid 输出）分别用两种损失训练，观察交叉熵收敛更快。

~~~python
# 本块中文说明：同一网络、两种损失的对比实验类。
import random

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


class LossComparisonNetwork:
    def __init__(self, loss_type="bce", hidden_size=8, lr=0.1):
        random.seed(0)
        self.loss_type = loss_type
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
            self.h.append(max(0.0, z))  # 隐藏层用 ReLU

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def backward(self, target):
        if self.loss_type == "mse":
            d_loss = 2.0 * (self.out - target)
        else:
            eps = 1e-15
            p = max(eps, min(1 - eps, self.out))
            d_loss = -(target / p) + (1 - target) / (1 - p)

        d_sigmoid = self.out * (1 - self.out)  # MSE 路线：饱和时这一项拖后腿
        d_out = d_loss * d_sigmoid

        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            d_h = d_out * self.w2[i] * d_relu
            self.w2[i] -= self.lr * d_out * self.h[i]
            for j in range(2):
                self.w1[i][j] -= self.lr * d_h * self.x[j]
            self.b1[i] -= self.lr * d_h
        self.b2 -= self.lr * d_out

    def compute_loss(self, pred, target):
        if self.loss_type == "mse":
            return (pred - target) ** 2
        else:
            eps = 1e-15
            p = max(eps, min(1 - eps, pred))
            return -(target * math.log(p) + (1 - target) * math.log(1 - p))

    def train(self, data, epochs=200):
        losses = []
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            for x, y in data:
                pred = self.forward(x)
                self.backward(y)
                total_loss += self.compute_loss(pred, y)
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            avg_loss = total_loss / len(data)
            accuracy = correct / len(data) * 100
            losses.append((avg_loss, accuracy))
            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f"    Epoch {epoch:3d}: loss={avg_loss:.4f}, accuracy={accuracy:.1f}%")
        return losses
~~~

（核对/补充：原课页面到类定义为止，没有给出运行两种配置的调用代码。仿照第04课 Step 5 的写法，可补一个入口：）

~~~python
# 本块中文说明：（补充）原课未展示的对比运行入口，仿第04课结构补写。
data = make_circle_data()
for loss_type in ["mse", "bce"]:
    print(f"\n=== Training with {loss_type.upper()} ===")
    net = LossComparisonNetwork(loss_type=loss_type, hidden_size=8, lr=0.1)
    net.train(data, epochs=200)
~~~

（补充说明：这个补充入口与原课练习方向一致，但其输出数值未经本机运行，属待验证；原课正文声称的“交叉熵收敛更快”标为原课参考。另注意 BCE 分支里 `d_loss` 乘 `d_sigmoid` 后恰好等于 $(p-t)$——这正是 sigmoid+BCE 的著名化简，而 MSE 分支保留 $2(p-t)\cdot p(1-p)$，饱和时被压扁。）

## 五、把代码运行起来：补充入口与检查

（补充）原课各步按 4.1→4.6 顺序执行即可；4.6 的补充入口依赖前面的类定义。以下最小检查不依赖随机数，全部可手算复核：

~~~python
# 本块中文说明：补充的手算复核入口。
import math

# MSE（0.3 节算例）
assert abs(mse([0.9, 0.3], [1.0, 0.0]) - 0.05) < 1e-12
assert all(abs(a - b) < 1e-9 for a, b in zip(mse_gradient([0.9, 0.3], [1.0, 0.0]), [-0.1, 0.3]))

# BCE（0.3 节算例）
assert abs(binary_cross_entropy([0.9, 0.3], [1.0, 0.0]) - 0.2311) < 1e-3
assert all(abs(a - b) < 1e-3 for a, b in zip(bce_gradient([0.9, 0.3], [1.0, 0.0]), [-1.1111, 1.4286]))

# 裁剪生效：预测恰好 0/1 不产生 inf
assert math.isfinite(binary_cross_entropy([0.0, 1.0], [1.0, 0.0]))

# softmax + CCE（0.3 节算例）
probs = softmax([2.0, 0.0, 0.0])
assert abs(sum(probs) - 1.0) < 1e-12
assert abs(categorical_cross_entropy([2.0, 0.0, 0.0], 0) - 0.2390) < 1e-3
grads = cce_gradient([2.0, 0.0, 0.0], 0)
assert abs(sum(grads)) < 1e-12  # 梯度总和为 0（softmax 的性质）
assert abs(grads[0] - (probs[0] - 1.0)) < 1e-12

# 标签平滑 CCE：3 类、α=0.1、logit [1,0,0]（真实类 0）→ 约 0.618（可手算复核）
assert abs(label_smoothed_cce([1.0, 0.0, 0.0], 0, 3, alpha=0.1) - 0.6181) < 1e-3
print("all loss checks passed")
~~~

补充检查方法：对 4.6 分别记录两种损失的最终准确率与损失曲线（本机未运行，数值属原课参考）；画 loss 曲线时应看到 BCE 在前几十轮下降明显快于 MSE（原课声称）。

## 六、Use It：使用现成工具

原文导语：PyTorch 提供了所有标准损失函数，并内置了数值稳定性处理：

（补充，既有导读保留）

PyTorch 内置全部标准损失且自带数值稳定处理：

~~~python
# 本块中文说明：PyTorch 的标准损失函数。
import torch
import torch.nn as nn
import torch.nn.functional as F

predictions = torch.tensor([0.9, 0.1, 0.7], requires_grad=True)
targets = torch.tensor([1.0, 0.0, 1.0])

mse_loss = F.mse_loss(predictions, targets)
bce_loss = F.binary_cross_entropy(predictions, targets)

logits = torch.randn(4, 10)
labels = torch.tensor([3, 7, 1, 9])
ce_loss = F.cross_entropy(logits, labels)  # 直接吃 logit，内部做 log-softmax
ce_smooth = F.cross_entropy(logits, labels, label_smoothing=0.1)
~~~

原文：请使用 `F.cross_entropy`（不要用 `F.nll_loss` 加上手动 softmax）。它把 log-softmax 与负对数似然（negative log-likelihood）合并成一次数值稳定的运算。（补充：log-softmax 直接在 log 域利用 log-sum-exp 技巧计算对数概率，避免先算大指数再取对数造成的上溢或下溢。）分开先做 softmax 再取对数不够稳定——你会在大指数相减的过程中丢失精度。

原文：对于对比学习，大多数团队会使用自定义实现，或使用 `lightly`、`pytorch-metric-learning` 这类库。核心循环永远一样：计算两两相似度，在正负例上构建 softmax，然后反向传播。

（补充，既有概括保留）

原课的关键工程建议：用 `F.cross_entropy` 而不是“先手动 softmax 再 `F.nll_loss`”。前者把 log-softmax 和负对数似然合成一次数值稳定的运算；分开做会在大指数相减中丢精度。对比学习大多用自定义实现或 lightly、pytorch-metric-learning 这类库，核心循环永远一样：算两两相似度 → 正负对上做 softmax → 反向传播。

## 七、失败模式、原文边界与工程注意

1. 分类任务用 MSE 是本课第一反面教材：躺平解 0.5 + 饱和区梯度被压扁，双重减速。诊断特征：损失早早停在 0.25 附近不动。
2. 忘记 clip：一个 log(0) 让整个训练 NaN。自写损失时 eps=1e-15 是标配。
3. 焦点损失不是免费午餐：γ 调太猛会让模型忽略一切它已经差不多会的样本，训练信号变稀（补充提醒）。
4. 对比损失的温度是敏感旋钮：τ 太小梯度尖峰、训练不稳；太大区分度不足。SimCLR 用 0.07 是在特定 batch size 下调出来的（原课参考）。
5. 嵌入塌缩是对比损失的独特失败模式：所有输出同一个向量，损失技巧性地归零、模型完全无用。InfoNCE 靠批内负对抗塌缩，batch 越小风险越大（补充：这是对比学习偏爱大 batch 的原因之一）。
6. 原文边界：原课说“MSE 梯度在分类上变平”——严格说变平的是 sigmoid 输出层的导数与 MSE 的乘积；纯 MSE 对预测 p 本身梯度仍是线性的。理解时要把“损失对 logit 的梯度”当作完整链条。
7. 标签平滑的 α 也不是越大越好：过大的 α 等于故意教模型出错，会伤最终准确率（补充）。
8. triplet 的 margin 决定“要学到的间隔”：margin=0 时只要正例比负例近一丁点就停；需要鲁棒间隔的场景要显式调大（补充）。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节逐句翻译：本课产出：

- `outputs/prompt-loss-function-selector.md`——一份用于选择正确损失函数的可复用提示词。
- `outputs/prompt-loss-debugger.md`——一份当你的损失曲线看起来不对劲时使用的诊断提示词。

（补充，既有中文检查模板保留）

原课产出两个文件：`outputs/prompt-loss-function-selector.md`（选损失的提示词）与 `outputs/prompt-loss-debugger.md`（损失曲线诊断提示词）。本篇合并改写成自查模板，直接嵌在这里，不另建输出文件：

~~~markdown
检查损失函数选择：说明任务类型与所选损失及理由（回归/二分类/多分类/嵌入学习各对应什么）；是否讨论过 MSE 用于分类的失败模式；概率路径上有没有做 log(0) 防护（clip 或 log-softmax）；类别是否平衡、是否需要 focal loss；是否需要标签平滑及 α 取值；对比学习要说明温度与负对来源。损失曲线异常时：先查数值稳定性（NaN/inf），再查标签编码是否与损失配套（one-hot 对 CCE、0/1 对 BCE），最后才怀疑模型。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 逐题完整翻译（原文未标注难度，以下括号内为自评难度）：

1. （自评难度：Medium）实现 Huber 损失（平滑 L1 损失，smooth L1 loss），它在小误差时表现为 MSE，在大误差时表现为 MAE。在预测 $y = \sin(x)$ 的回归网络上，当 5% 的训练目标被加入随机噪声（离群点）时，对比使用 MSE 与 Huber 损失训练的结果，比较最终测试误差。
2. （自评难度：Medium）把焦点损失加入到二分类训练循环中。构造一个不平衡数据集（90% 为类别 0，10% 为类别 1）。比较训练 200 个 epoch 后标准 BCE 与焦点损失（$\gamma = 2$）在少数类召回率（recall）上的表现。
3. （自评难度：Hard）实现带半难负例挖掘（semi-hard negative mining）的三元组损失。为 5 个类别生成二维嵌入数据。对每个锚点，找出比正例更远但仍是最近的负例（半难负例）。将收敛情况与随机三元组选择进行对比。
4. （自评难度：Medium）运行 MSE 与交叉熵的对比实验，但在训练过程中跟踪每一层的梯度幅值。绘制每个 epoch 的平均梯度范数曲线，验证交叉熵在训练早期（模型最不确定时）会产生更大的梯度。
5. （自评难度：Hard）实现 KL 散度（KL divergence）损失，并验证当真实分布为独热分布时，最小化 $\text{KL}(\text{true} \parallel \text{predicted})$ 会给出与交叉熵相同的梯度。（补充：KL 散度 $\text{KL}(P\parallel Q) = \sum P_i \log(P_i / Q_i) = H(P, Q) - H(P)$，当真实分布 $P$ 固定时其熵 $H(P)$ 为常数，对预测 $Q$ 求导与交叉熵 $H(P, Q)$ 完全一致。）随后尝试软目标（例如知识蒸馏，knowledge distillation），此时“真实”分布来自教师模型的 softmax 输出。

（补充，既有摘要与验收标准保留）

1. 原课：实现 Huber 损失（小误差时 MSE、大误差时 MAE），在 $y=\sin(x)$ 回归上对 5% 加随机噪声的目标比较 MSE 与 Huber 的最终测试误差。验收标准：能展示 Huber 对离群点的损失曲线明显更平、最终测试误差更低（原课预期方向，具体数值以自己运行为准）。
2. 原课：把焦点损失加进二分类训练循环，构造 90%/10% 不平衡数据，比较 BCE 与 focal（γ=2）在 200 轮后的少数类召回率。验收标准：报告少数类 recall 而非总体准确率（总体准确率会被多数类淹没），且能解释 $(1-p_t)^\gamma$ 如何把梯度集中到难样本。
3. 原课：实现带半难负例挖掘（semi-hard negative mining）的 triplet 损失：为 5 个类生成二维嵌入，对每个锚点选“比正例远但最靠近”的负例，与随机选负例比收敛。验收标准：能解释为什么半难负例既不像随机那么松、又不像最难负例那么容易把训练带崩。
4. 原课：重跑 MSE vs 交叉熵对比并逐层记录梯度范数随轮数的变化。验收标准：验证“训练早期（模型最不确定时）交叉熵产生更大梯度”（原课参考结论），画平均梯度范数曲线。
5. 原课：实现 KL 散度损失，验证真分布为 one-hot 时其梯度与交叉熵一致；再试软目标（知识蒸馏：教师模型的 softmax 输出当真值）。验收标准：one-hot 情形两种梯度数值相同（差一个与参数无关的常数项），软目标时能写出 KL 与 CE 的关系式。

## 十、术语与完成标准

原课 Key Terms 表（10 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 损失函数（Loss function） | “模型错得有多离谱” | 将预测与目标映射为单个标量的可微函数，优化器负责最小化它 |
| 均方误差（MSE） | “平均平方误差” | 预测与目标之差平方的平均值；按平方级惩罚大误差 |
| 交叉熵（Cross-entropy） | “分类损失” | 用 $-\log(p)$ 衡量预测概率分布与真实分布之间的散度 |
| 二元交叉熵（Binary cross-entropy） | “BCE” | 两类情形下的交叉熵：$-(y \cdot \log(p) + (1 - y) \cdot \log(1 - p))$ |
| 标签平滑（Label smoothing） | “把目标软化” | 用软值（如 0.1/0.9）替代硬 0/1 目标，以防过度自信并提升泛化 |
| 对比损失（Contrastive loss） | “拉近、推开” | 在嵌入空间中让相似对更近、不相似对更远，从而学习表征的损失 |
| InfoNCE | “CLIP/SimCLR 损失” | 在相似度分数上做的归一化温度缩放交叉熵；把对比学习当成分类问题 |
| 焦点损失（Focal loss） | “不平衡数据的解药” | 乘以 $(1 - p_t)^\gamma$ 加权的交叉熵，调低简单样本权重、聚焦困难样本 |
| 三元组损失（Triplet loss） | “锚点-正例-负例” | 在嵌入空间中把锚点推向正例，使其比负例至少近一个 margin |
| 温度（Temperature） | “尖锐度旋钮” | 除在 logit 或相似度上的标量，控制所得分布的尖锐程度；越低越尖锐 |

（补充，既有术语速览保留）

损失函数：把预测与目标的差映射成一个可导标量的函数，模型唯一真正优化的对象；MSE：误差平方平均，回归默认、离群敏感；BCE：二类交叉熵 $-(y\log p+(1-y)\log(1-p))$；CCE：多类交叉熵 $-\sum y_i\log p_i$；one-hot：只有正确类为 1 的标签编码；logit：归一化前的原始分数；裁剪：把概率限制在 [ε,1−ε] 防 log(0)；标签平滑：把硬目标软化成 0.91/0.01 类分布；对比损失：拉近正对、推开负对；InfoNCE：相似度上的温度化 softmax 交叉熵；温度：控制分布尖锐度的除数；triplet 损失：锚-正-负三元组加 margin 的间隔学习；焦点损失：$(1-p_t)^\gamma$ 加权的交叉熵。

完成检查：

- 能手算两条数据的 MSE 与 BCE 及各自梯度（0.3 节算例）。
- 能解释“为什么 MSE 分类会躺平在 0.5”并算出 0.25 与 0.693 两个数。
- 能写出 softmax+CCE 梯度的化简并验证梯度总和为 0。
- 能算出 10 类 α=0.1 标签平滑后的目标分布。
- 能说出三类任务（回归/分类/嵌入）各自的默认损失和一个进阶选项。
- 能列出至少三个损失函数的失败模式（log(0)、嵌入塌缩、简单样本淹没）。

## 十一、验证范围与来源许可

原课 Build It 共 6 个分段，代码已逐字转录嵌入本篇（仅按本篇格式添加中文说明与注释，未改逻辑）；其中 4.6 的运行入口原课未展示，本篇以（补充）块显式补写并标注。Use It 的 PyTorch 代码同样保留。原课页面未展示运行输出，本篇未虚构“原课参考”数值；第五节“可手算复核”的断言均对应 0.3 节算例。本次未执行训练或下载任何数据/模型。写作完成后，将正文各 python 代码块抽出为临时 .py 文件，用 `python -c "import ast; ast.parse(...)"` 逐一做静态语法检查，结果见下方记录。

本次验证记录（2026-11-06）：
- 抓取课程页一次成功，以原文为准整理；未使用凭记忆的内容。
- 正文 9 个 python 代码块（4.1—4.6 含补充入口、第五、六节）全部通过 `ast.parse` 静态语法检查；第五节手算断言在临时脚本中实际执行复核通过（属玩具断言检查，不构成训练或性能实验）。
- 未做：4.6 的训练对比、不平衡数据实验、KL 散度验证。

2026-12-25 重写记录：按「原文完整翻译＋补充」的新标准重写本篇。补齐为逐句翻译的原文内容：篇首一句话导语与元信息（含仓库 `code/main.jl` 核对注）、一节 The Problem 四段原文与 Learning Objectives 四条、2.1 MSE 与其梯度的逐句说明与房价真实数字示例、2.2 Cross-Entropy 总导语与 BCE 及其梯度原文说明、2.3 CCE 原文说明、2.4 MSE 在分类上失灵的原文说明、2.5 标签平滑原文说明与分布偏移/0.9 封顶核对、2.6 Contrastive Loss 总导语与 SimCLR/InfoNCE（批 256 与 τ=0.07）及 Triplet Loss 原文说明、2.7 Focal Loss 原文说明与简单/困难样本权重示例、2.8 决策树原文结构、2.9 新增 Loss Landscape 小节、四节 Step 2/3/6 的原文导语及 Step 3 代码后关于 softmax+CE 梯度化简的原文段落、六节 Use It 的导语与末尾两段原文（含 `F.cross_entropy` 数值稳定性与对比学习库说明）、八节 Ship It 两个产出文件的逐条翻译、九节五道 Exercises 的完整题面翻译（标为自评难度）与 KL 散度公式补充、十节 10 行三列 Key Terms 完整中译表、十一节四条 Further Reading 文献中译。图：译入原文全部 3 张 mermaid 图（2.4 MSE vs 交叉熵分类对比图、2.8 损失函数决策树、2.9 损失地形对比图，均按本库三色 classDef 与带引号标签规范重画并附读图说明），并在 2.9 以文字提及原文 `cross-entropy-loss` 插图。公式：将原文全部 9 处独立公式转写为 `$$...$$` LaTeX 并紧跟“公式解读：”——2.1 两处（MSE 与梯度）、2.2 两处（BCE 与梯度）、2.3 一处（CCE）、2.5 一处（标签平滑）、2.6 两处（InfoNCE 与 Triplet）、2.7 一处（Focal Loss）。小节重排：保留原有 2.1–2.8 编号不变（与原文顺序一致，零节与四节全部交叉引用 2.4、2.5、2.8 无需改动），末尾新增 2.9 损失地形以补齐原文 `Loss Landscape` 小节。勘误与规范项：1 处（篇首来源行补齐原文一句话导语与元信息；另在 2.5 补注原文“0.9”与 10 类精确值“0.91”的差异，在 2.6 补注分母包含正对与负例的核对）。所有既有代码块（共 12 个围栏块：1 个 bash、9 个 python、1 个 markdown、1 个 text）零改动，既有补充内容零删减；本次未运行代码，历史验证记录（2026-11-06）原样保留。

原文 Further Reading 部分的中译：

- Lin et al., “Focal Loss for Dense Object Detection” (2017)——提出焦点损失，用于处理目标检测（RetinaNet）中的极端类别不平衡问题。
- Chen et al., “A Simple Framework for Contrastive Learning of Visual Representations” (SimCLR, 2020)——用 NT-Xent 损失定义了现代对比学习流水线。
- Szegedy et al., “Rethinking the Inception Architecture” (2016)——将标签平滑作为正则化技术引入，如今已成为多数大模型的标配。
- Hinton et al., “Distilling the Knowledge in a Neural Network” (2015)——利用软目标与 KL 散度进行知识蒸馏，是模型压缩的奠基之作。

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
