# 06：优化器——从SGD到Adam

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/03-deep-learning-core/06-optimizers) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/03-deep-learning-core/06-optimizers/docs/en.md)。原题：Optimizers。原文一句话导语：“梯度下降告诉你往哪个方向走，却没说走多远、走多快。SGD 是指南针，Adam 是带实时路况的 GPS。”原文元信息：类型 Build；语言 Python；前置第 03.05 课（损失函数）；时长约 75 分钟。

## 零、初学者先读：梯度只给方向，优化器决定怎么走

> 2026-11-06 整理的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。[第05课](<05：损失函数——MSE、交叉熵与选择.md>)定义了“错多少”，本课解决“拿到梯度之后怎么走”：走多远、要不要带惯性、要不要给每个参数自己的步长。

### 0.0 最简版先读：本课所有公式只靠两行

> 教学补充：若 $w = w - \text{lr}\cdot g$ 这样的式子读着费劲，先读这节再进正文；读得顺可跳过。定位一句话：优化器就是[第00课](<00：第三阶段深度学习核心学习导航.md>)流程图里 ⑥“更新参数”那个框的全部内容——前面所有机器（前向、损失、反向传播）忙活半天，全是为给这一行准备好三个数；而且从第01课的感知机（w += lr·(t−y)·x）起你就在用它了，本课是给用了五课的老朋友升级变速箱。

**第一行：更新规则（SGD 本体）。** 逐符号拆：w 是一个权重（旋钮）；g 是梯度（gradient），含义是“w 增大一点点，损失大约增加多少”，带符号——g=+6 说明当前在谷底右边（往右更糟），g=−4 说明在左边；lr 是步长缩放旋钮。两个要点：

- **为什么是减号**：梯度指向上坡，我们要下坡（损失变小），所以取反。本机复核：损失 L(w)=(w−2)²、lr=0.3，从右边 w=5 起步，梯度 +6→+2.4→+0.96→…，w 走 5→3.2→2.48→2.19→…，五步到 2.031；从左边 w=0 起步，梯度 −4→−1.6→…，减负得正，w 走 0→1.2→1.68→…，五步到 1.980。**站在谷底哪一边都被往谷底推**，且离谷底越远梯度越大、步子自动越大——这就是“梯度下降”的“下降”。lr=1.1 时反而发散（本机复核）：w 走 5→−1.6→6.3→−3.2，在谷底两边越荡越远、损失 9→13→19→27——“lr 不当是第一死因”的实证。
- **“w = w − …”是赋值不是方程**：拿右边算出的新值覆盖旧 w（像“余额 = 余额 − 100”），每执行一次 w 换一个新值。

**第二行：动量记忆（指数滑动平均，exponential moving average）。**

$$m_t = \beta \cdot m_{t-1} + g$$

读出来：“新记忆 = 旧记忆打个折 + 刚拿到的新梯度。”逐符号拆：t 是步数；g 是本步新算的梯度；m_(t−1) 是截至上一步的记忆；β 是旧记忆的折旧率（0 到 1，本课取 0.9）。它自己不是更新规则——算完 m 还是拿去走第一行（w ← w − lr·m_t，代替 g）。把递归展开一次就看清它在算什么（本机复核）：m₅ = 0.9·m₄ + g₅ 一路代进去等价于

$$m_5 = g_5 + 0.9\,g_4 + 0.81\,g_3 + 0.729\,g_2 + 0.6561\,g_1$$

——**全体历史梯度的一次加权投票**：最新梯度票权 1，越老票权按 β^k 几何衰减（“指数”二字即来源于此）。两个直接推论（均已本机复核）：同向的票累加——梯度恒 0.3 时 m 逐级逼近极限 g/(1−β)=3，即单步最多 10 倍加速；反向的票抵消——+0.2/−0.2 交替时 m₂ = 0.9×0.2−0.2 = −0.02，账本几乎清零。β 就是记忆长度旋钮：β=0 退化成裸 SGD（m_t = g）；记忆长度约 1/(1−β)（0.9 记 10 步、0.999 记 1000 步）；代价是越长对风向变化反应越慢。

**为什么背这两行就够**：本课其余公式全是第二行的变体调用——RMSProp 的 s、Adam 的 v 是把 +g 换成 +(1−β)g² 的平方版（只记大小、不记方向）；Adam 把两种账本相除再加偏差修正；AdamW 把第三样东西（正则）搬出这条通道。一句总纲：**分子管方向，分母管尺度**。

### 0.1 先理解这一课在做什么

梯度下降告诉你“下坡方向是哪边”，但一个裸的更新规则 $w = w - \text{lr}\cdot g$ 有三个实际毛病。第一，震荡：真实损失面常是细长山谷，梯度主要指向“横穿山谷”的陡方向，你在窄方向来回弹跳，在有用的长方向上挪得很慢。第二，一套学习率伺候所有参数是错的：有的权重还在欠拟合需要大步，有的已接近最优需要小步。第三，鞍点与平坦区：高维空间里大片区域梯度近零，裸 SGD 爬得像蜗牛。动量（momentum）治震荡，自适应学习率治“一刀切”，Adam 把两者合起来再加偏差修正（bias correction），成为 80% 问题的默认答案；AdamW 再把权重衰减（weight decay）从梯度通道里解耦出来。本课从零写这四个优化器，让你知道那 20% 失败时该往哪看。

核心概念与推导（第二节）各小节的关系一张图——2.1—2.5 是一条血统（每代继承上一代、加装一个零件、治一种病），2.6、2.8 是两个横切面（注：2.7 为优化器路径对比；下图中“2.7 选型菜单”保留原图编号，对应正文 2.8）：

```mermaid
flowchart TD
    G["本步梯度 g（反向传播算出）"]

    subgraph S21["2.1 SGD：基线（裸机）"]
        SGD["w ← w − lr·g<br/>只用脚下一步的读数"]
    end

    subgraph S22["2.2 动量：加方向记忆"]
        MOM["m ← βm + g（带符号的平均）<br/>w ← w − lr·m"]
    end

    subgraph S23["2.3 RMSProp：加尺度记忆"]
        RMS["s ← βs + (1−β)g²（平方后只记大小）<br/>w ← w − lr·g/√s"]
    end

    subgraph S24["2.4 Adam：两条记忆合体"]
        ADAM["分子 m̂ 管方向、分母 √v̂ 管尺度<br/>w ← w − lr·m̂/√v̂"]
        BC["偏差修正：防头几步超速 3.16 倍"]
    end

    subgraph S25["2.5 AdamW：正则改走直通道"]
        W["Adam 更新后再减 lr·λ·w<br/>衰减不经过自适应通道"]
    end

    B1["病①：山谷震荡（来回弹跳）"]
    B2["病②：一刀切步长（梯度小的参数挨饿）"]
    B4["暗伤：L2 挤进自适应通道<br/>正则强度被放大 1/λ 倍"]

    EMA["同一个部件：指数滑动平均<br/>新值 ← β·旧值 + (1−β)·新东西<br/>m、s、v 全是它，只换了平均的对象"]

    LR["2.6 学习率 lr：喂给以上全部公式的公共旋钮"]
    SEL["2.7 选型菜单：Transformer→AdamW，CNN→SGD+动量，不知选啥→AdamW"]

    G --> SGD
    SGD --> B1 --> MOM
    SGD --> B2 --> RMS
    MOM -->|"方向通道"| ADAM
    RMS -->|"尺度通道"| ADAM
    ADAM --- BC
    ADAM --> B4 --> W
    EMA -.->|"用了三次"| MOM
    EMA -.-> RMS
    EMA -.->|"再加上偏差修正"| ADAM
    LR -.-> SGD
    LR -.-> MOM
    LR -.-> RMS
    LR -.-> ADAM
    LR -.-> W
    SEL -.->|"从任务反查零件"| ADAM
    SEL -.->|"从任务反查零件"| SGD
```

读图三句话：主干是进化链——动量与 RMSProp 是**并行分支**（各治一种病），Adam 不是它们的兄弟而是**合流点**，AdamW 是 Adam 的修正版，五个优化器其实是“裸机→两个单项升级→合体→合体的修正”三代人；2.6 的 lr 是喂给所有公式的公共旋钮（调参第一优先级的由来）、2.8 与主链方向相反（主链“零件→能力”、菜单“任务→零件”）；m、s、v 全是同一个指数滑动平均的三次调用，只换了平均的对象。

### 0.2 本课术语先翻成白话

- 学习率（learning rate，lr）=每步走多远的标量，影响最大的超参数
- SGD（随机梯度下降，Stochastic Gradient Descent）=在小批量上估梯度，沿负方向走一步
- 小批量（mini-batch）=每步用来估计梯度的一小撮样本，带来的噪声既是麻烦也是逃离尖锐极小值的帮手
- 动量（momentum）=历史梯度的指数滑动平均，像速度：同向的累加、反向的抵消
- β（beta）=动量的记忆长度旋钮，0.9 约等于平均最近 10 步（$1/(1-\beta)=10$）
- RMSProp=每个参数除以“自己近期梯度平方的滑动平均的平方根”，各自调速
- 一阶矩 / 二阶矩（first/second moment）=Adam 里梯度的均值估计 m 和未中心化方差估计 v
- 偏差修正（bias correction）=把刚开始被零初始化压小的滑动平均除以 $(1-\beta^t)$ 拉回真实值
- Adam=momentum + RMSProp + 偏差修正
- AdamW=Adam + 解耦权重衰减：衰减直接作用在权重上，不经过自适应缩放
- 权重衰减（weight decay）=每步按比例把权重往 0 缩一点，正则化手段
- 鞍点（saddle point）=一方向上一方向下的平坦点，高维损失面里大量存在
- 学习率调度（learning rate schedule）=训练中调 lr 的方案：warmup 升、cosine 降
- 梯度裁剪（gradient clipping）=梯度范数超过阈值就整体缩小，防爆炸

### 0.3 用小数字走一遍

设 w=1.0，梯度恒为 0.3（假设连续两步都量到 0.3），lr=0.1。

**裸 SGD。** 第一步：w ← 1.0 − 0.1×0.3 = **0.97**。第二步：0.97 − 0.03 = **0.94**。每步固定走 0.03。

**动量（β=0.9）。** 第一步：v₁ = 0.9×0 + 0.3 = 0.3，w = 1 − 0.1×0.3 = 0.97。第二步：v₂ = 0.9×0.3 + 0.3 = **0.57**，w = 0.97 − 0.1×0.57 = **0.913**。方向一致时步子越走越大——这就是动量在“顺着山谷”方向的加速。再看震荡：若梯度交替为 +0.2、−0.2，SGD 每步 ±0.02 来回摆；动量下 v₁=0.2，v₂=0.9×0.2−0.2=**−0.02**——第二个来回几乎清零，震荡被抵消。

**Adam（β₁=0.9，β₂=0.999，lr=0.001）。** 第一步：m₁ = 0.1×0.3 = 0.03（只有真实梯度的十分之一！），v₁ = 0.001×0.09 = 0.00009。偏差修正：m̂ = 0.03/(1−0.9) = **0.3**，v̂ = 0.00009/(1−0.999) = **0.09**。更新量 = lr×m̂/(√v̂+ε) = 0.001×0.3/0.3 = **0.001**，w = 1 − 0.001 = **0.999**。第二步：m₂ = 0.9×0.03+0.1×0.3 = 0.057，修正 m̂ = 0.057/(1−0.81) = 0.057/0.19 = **0.3**；v₂ = 0.999×0.00009+0.001×0.09 = 0.00017991，修正 v̂ = 0.00017991/0.001999 ≈ **0.09**；更新量又 ≈ 0.001。两个要点：有了偏差修正，恒定梯度下 Adam 每步稳定走约 lr（0.001）——步长上限天然封在 lr 附近；没有偏差修正时第一步反而超速（核对 2026-11-26，修正原先“只走 0.00003”的笔误——当年只算了分子 0.001×0.03 就当成了结果，除以 0.00949 被漏掉了）：更新量 = 0.001×0.03/0.00949 ≈ **0.00316**。原因是 m₁ 缩水 10 倍（0.1g）的同时 √v₁ 缩水 31.6 倍（×√0.001），分母缩得比分子更狠，商反而放大 (1−β₁)/√(1−β₂)=3.16 倍。**偏差修正防的是头几步超速，不是防走小**。

**AdamW（λ=0.01）。** 在 Adam 更新后额外减 lr×λ×w = 0.001×0.01×1.0 = 0.00001，w = 0.999 − 0.00001 = **0.99899**。每步都按当前权重值的 0.001% 缩水——权重越大缩得越多，这就是“衰减”。

**动量 10 步累计（本机复核）。** 梯度恒 0.3、lr=0.1 走 10 步：SGD 共挪 0.30；动量共挪 **1.2414**，第 10 步 m=1.954、单步 0.195，是 SGD（0.03）的 6.5 倍，理论极限 m→g/(1−β)=3（即单步 10 倍）——上文“同向累加”的量化版。

**RMSProp 各自调速（本机复核）。** 两个参数：A 梯度恒 10、B 梯度恒 0.1，lr=0.01，走 20 步。SGD：A 挪 2.0、B 只挪 0.02——梯度小的参数挨饿 100 倍。RMSProp（β=0.9）：A、B 每步完全相同（第 1 步都走 0.0316、第 20 步都走 0.0107），20 步各共挪 **0.2857**——分母 √s 把“梯度大小”这个信息约掉了，步长归一到 lr 附近：陡坡自动小步、缓坡自动大步。顺带一提：RMSProp 没有偏差修正，第 1 步超速 3.16 倍，与上文 Adam 无修正时的超速同源。

**AdamW 解耦（本机复核）。** 一个已收敛的参数（任务梯度 0、w=1.0、λ=0.01、lr=0.001）走 50 步：Adam+L2 把 w 拽到 **0.9503**——正则项独占梯度通道后，经 m̂/√v̂ 归一每步走整整 lr，正则强度被自适应通道放大 1/λ=100 倍；AdamW 只轻推到 **0.9995**（每步缩 lr·λ·w=0.00001），且对所有参数一视同仁——“梯度小的参数被正则得多”的实证，也是 0.5 问题3 的数字版。

**优化器速查表（零件系列第三张）。** 04 激活、05 损失之后，优化器是第三个可替换零件。按零件看（与 2.8 的任务优先表互补）：

| 优化器 | 公式一句话 | 治什么病 | 坑 | 用在哪 |
|---|---|---|---|---|
| SGD | w ← w − lr·g | 基线：极简极稳 | 山谷震荡、一刀切步长、鞍点爬行慢 | CNN 阵营泛化常胜 |
| SGD＋动量 | m ← βm+g，再走 lr·m | 震荡（反向票抵消）＋慢（同向票累加至 10 倍） | β 大了对风向变化反应慢 | SGD 的默认搭档 |
| RMSProp | 除以 √(近期 g² 均值) | 一刀切：每个参数自己调速，步长归一 lr | 无偏差修正，头几步超速 3.16 倍 | 多作为 Adam 的零件出现 |
| Adam | m̂/√v̂ ＋偏差修正 | 方向噪声与尺度不均一起治 | 快≠泛化好；lr 仍是第一死因 | 80% 问题的默认答案 |
| AdamW | Adam 后再直接减 lr·λ·w | L2 被自适应通道劫持、正则强度不均 | λ 仍要调 | Transformer 全家默认 |

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按顺序读：Step 1 的 `SGD`（两行核心）；Step 2 的 `SGDMomentum`（多一个 velocities 列表）；Step 3 的 `Adam`（m、v、t 三个状态 + 偏差修正两行）；Step 4 的 `AdamW`（在 Adam 末尾加一行衰减）；Step 5 的 `OptimizerTestNetwork`（把第04/05课的网络改成“扁平参数列表 + 优化器接管更新”的写法——注意 get_params/set_params 的展平与回填）。四个优化器共享同一个 `step(params, grads)` 接口，可互换。

### 0.5 理解检查（含参考答案）

**问题1：**（核对 2026-11-26 修正：原问“为什么无偏差修正时更新会缩水十倍”——方向反了）没有偏差修正时，Adam 第一步实际会怎样？

**参考答案：** m 初始化为 0，第一步 m₁ = (1−β₁)·g = 0.1g，缩水 10 倍；但 v₁ = (1−β₂)·g² 缩水 1000 倍、√v₁ 缩水 31.6 倍——分母缩得比分子更狠，商 m₁/√v₁ 反而放大 (1−β₁)/√(1−β₂)=3.16 倍。所以无修正的第一步走约 0.001×3.16=0.00316（超速），有修正恰好走 lr；偏差修正防的是头几步超速，不是防走小。除以 (1−β₁^t) 后第一步 m̂ 恰好等于 g。约 50 步后修正因子趋近 1，自动失效。

**问题2：** 动量为什么能治震荡？

**参考答案：** 震荡方向的梯度每步换号，在指数平均里互相抵消（0.3 和 −0.3 的平均是 0）；前进方向的梯度号不变，逐步累加放大。于是横向分量被滤掉、纵向分量被加速。

**问题3：** AdamW 与“Adam + L2 正则化”差在哪？

**参考答案：** 把 L2 加进损失后，正则项的梯度会跟任务梯度一起被 Adam 的自适应缩放处理——梯度方差大的参数被正则得少、方差小的被正则得多，不均匀。AdamW 把衰减直接从权重里扣（lr·λ·w），每个参数得到同样的按比例收缩。原课参考：几乎所有任务上 AdamW 收敛到更好的解。

能对上这组小数字后，进入下面的推导与代码。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

你算出了梯度。你知道第 4,721 号权重应该减小 0.003 来降低损失。但 0.003 是按什么单位？按什么尺度缩放？第 1 步和第 1,000 步应该走一样多吗？

裸梯度下降在每一步对每个参数都施加同一个学习率：`w = w - lr * gradient`。这带来了三个问题，让实际训练神经网络变得很痛苦。

第一，震荡（oscillation）。损失曲面很少长成光滑的碗，更像一条细长狭窄的山谷。梯度指向横穿山谷的方向（陡峭方向），而不是顺着山谷的方向（平缓方向）。梯度下降在窄维度上来回弹跳，在有用的方向上只挪动一点点。你肯定见过这种现象：损失很快下降然后停在平台期，不是因为模型收敛了，而是因为它在震荡。

第二，所有参数共用一个学习率是错的。有些权重需要大步更新（它们还在早期欠拟合阶段），另一些只需要微小更新（它们已经接近最优值）。对前者合适的学习率会毁掉后者，反之亦然。

第三，鞍点（saddle points）。在高维空间里，损失曲面存在大片平坦区域，梯度接近于零。裸 SGD 以梯度的速度从中爬过——实际上几乎为零。模型看起来卡住了。它其实没卡住——它只是待在一块平坦区里，另一侧还有有效的下降通道。但 SGD 没有任何机制能冲过去。

Adam 一次性解决这三个问题。它为每个参数维护两个滑动平均——梯度均值（动量，处理震荡）和梯度平方均值（自适应速率，处理不同尺度）。再配合头几步的偏差修正，它给了你一个用默认超参数就能搞定 80% 问题的单一优化器。本课从零把它写出来，让你彻底搞懂它在剩下那 20% 情况下什么时候、为什么会失效。

（补充，既有概括保留；核对：下文原写作“4 号权重”，原文实为“第 4,721 号权重”）

你算出了梯度：4 号权重该减 0.003。可是按什么单位？乘什么尺度？第 1 步和第 1000 步该走一样远吗？裸梯度下降对三个现实病无能为力：山谷震荡、参数共享一个 lr、鞍点爬行。原课的口号：SGD 是指南针，Adam 是带实时路况的 GPS。本课从零实现 SGD → 动量 → Adam → AdamW，理解每一层在修什么、默认超参（lr=0.001, β₁=0.9, β₂=0.999, ε=1e-8）为什么能覆盖 80% 的问题，以及另外 20% 失败时先查什么（先 lr，再 β₂，几乎不动 β₁ 和 ε）。

原课学习目标（Learning Objectives）的翻译：

- 用 Python 从零实现 SGD、带动量的 SGD、Adam 和 AdamW 优化器
- 解释 Adam 的偏差修正如何在训练初期补偿零初始化的矩估计
- 在同一任务上演示为什么 AdamW 比“Adam ＋ L2 正则化”产生更好的泛化能力
- 为 Transformer、CNN、GAN 和微调选择合适的优化器与默认超参数

## 二、核心概念与推导

### 2.1 SGD：基线

原文导语：最简单的优化器。在一个小批量（mini-batch）上计算梯度，然后朝相反方向迈出一步。

$$w = w - \text{lr} \cdot \text{gradient}$$

公式解读：$w$ 是待更新的参数，$\text{gradient}$ 是损失函数对 $w$ 的梯度（指向上坡方向），$\text{lr}$ 是学习率标量；减号表示沿负梯度方向下坡，整条式子把旧权重覆写成新权重。它是后面所有优化器的共同基线，动量、RMSProp、Adam 都是在“如何加工 $\text{gradient}$ 和 $\text{lr}$”上对它做升级。

原文：“随机（stochastic）”意味着你用数据的一个随机子集（小批量）来估计梯度，而不是用整个数据集。这种噪声其实是有用的——它能帮助逃离尖锐的局部极小值。但噪声也会造成震荡。

原文：学习率是唯一的旋钮。太高：损失发散。太低：训练耗到天荒地老。最优取值取决于架构、数据、批量大小以及训练所处的当前阶段。在现代网络上用裸 SGD，典型取值范围是 0.01 到 0.1。但即便在同一次训练过程中，理想的学习率也在不断变化。

（补充，既有内容保留）

$$w = w - \text{lr}\cdot g$$

“随机”指用小批量估计梯度而非全量数据——噪声有助于逃离尖锐极小值，但也造成震荡。现代网络上典型 lr 是 0.01—0.1。唯一的旋钮就是 lr：太大发散、太慢耗时；且同一次训练里理想 lr 也在变（早期要大、后期要小）。

### 2.2 动量：给下坡加惯性

原文导语：小球滚下山的类比虽然用烂了，但很准确。你不再只按当前梯度迈步，而是维护一个累加历史梯度的速度（velocity）。

$$\begin{aligned}
m_t &= \beta \cdot m_{t-1} + \text{gradient} \\
w &= w - \text{lr} \cdot m_t
\end{aligned}$$

公式解读：第一行更新速度（一阶动量）$m_t$，把上一步的记忆 $m_{t-1}$ 乘上衰减系数 $\beta \in [0,1)$ 后加上本步新梯度 $\text{gradient}$；第二行用累加后的 $m_t$ 替代裸梯度来更新权重 $w$。当连续几步梯度方向一致时，$m_t$ 滚雪球般增大实现加速；当梯度左右翻号时，正负在 $m_t$ 里互相抵消从而抑制震荡。

原文：$\beta$（通常取 0.9）控制保留多少历史。当 $\beta = 0.9$ 时，动量大约相当于最近 10 个梯度的平均（$1 / (1 - 0.9) = 10$）。

原文：为什么这能治好震荡：指向同一方向的梯度会累加，来回翻号的梯度会抵消。在那条狭窄山谷里，“横穿山谷”的分量每一步都翻号，因而被压制；“顺着山谷”的分量保持一致，因而被放大。结果就是在有用的方向上平滑加速。

原文：真实数字：在一个病态条件（badly conditioned）的损失曲面上，单独用 SGD 可能需要 10,000 步；同一问题上，带动量的 SGD（$\beta = 0.9$）通常只需 3,000—5,000 步。这种提速绝不是微不足道的零头。（补充：“病态条件”指损失曲面在不同方向上曲率悬殊，有的方向极陡、有的方向极缓，形成细长峡谷。）

（补充，既有内容保留）

$$m_t = \beta m_{t-1} + g,\qquad w = w - \text{lr}\cdot m_t$$

β=0.9 时 m 大约是最近 10 步梯度的平均（$1/(1-\beta)=10$）。同向累加、反向抵消。原课参考的量级：病态损失面上 SGD 要 10000 步的地方，动量 SGD 通常 3000—5000 步——提速不是零头。（补充：这是“标准动量”写法；Nesterov 变体先看前瞻点，原课练习 1。）

### 2.3 RMSProp：每个参数自己调速

原文导语：第一个真正奏效的逐参数自适应学习率方法。由 Hinton 在一节 Coursera 课程里提出（从未正式发表论文）。

$$\begin{aligned}
s_t &= \beta \cdot s_{t-1} + (1 - \beta) \cdot \text{gradient}^2 \\
w &= w - \text{lr} \cdot \frac{\text{gradient}}{\sqrt{s_t} + \epsilon}
\end{aligned}$$

公式解读：第一行用指数滑动平均跟踪近期梯度平方的大小 $s_t$（平方去掉了符号，只记录幅值）；第二行把当前梯度除以 $\sqrt{s_t}+\epsilon$（近似梯度近期均方根 RMS，即“Root Mean Square”名称的由来），再用 $\text{lr}$ 缩放更新权重 $w$。核心机制是把“一刀切”的 $\text{lr}$ 变成每个参数独享的有效学习率 $\text{lr}/(\sqrt{s_t}+\epsilon)$：近期梯度大的参数自动减速，近期梯度小的参数自动提速。

原文：$s_t$ 跟踪梯度平方的滑动平均。梯度持续很大的参数会被一个大数除（有效学习率变小）；梯度很小的参数会被一个小数除（有效学习率变大）。

原文：这解决了“所有参数共用一个学习率”的问题。一个一直在承受大更新的权重很可能已经接近目标——让它慢下来；一个一直只收到微小更新的权重可能训练不足——让它快起来。

原文：$\epsilon$（通常取 `1e-8`）防止某个参数尚未收到更新时发生除以零。

（补充，既有内容保留）

$$s_t = \beta s_{t-1} + (1-\beta)\,g^2,\qquad w = w - \text{lr}\cdot\frac{g}{\sqrt{s_t}+\epsilon}$$

$s_t$ 是近期梯度平方的滑动平均。梯度一直很大的参数除以大数（实际 lr 变小）——“你可能到位了，慢点”；梯度一直很小的参数除以小数（实际 lr 变大）——“你可能没吃饱，快点”。ε（典型 1e-8）防除零。Hinton 在 Coursera 课上提出，从未正式发表论文。

### 2.4 Adam：动量 + RMSProp + 偏差修正

原文导语：Adam 把两种思想合二为一。它为每个参数维护两个指数滑动平均：

$$\begin{aligned}
m_t &= \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot \text{gradient} && \text{（一阶矩：均值）} \\
v_t &= \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot \text{gradient}^2 && \text{（二阶矩：方差）}
\end{aligned}$$

公式解读：$m_t$ 是梯度的指数滑动平均（接过动量的衣钵，负责平滑方向），$v_t$ 是梯度平方的指数滑动平均（接过 RMSProp 的衣钵，负责记录尺度）；$\beta_1$、$\beta_2$ 分别控制两份记忆的衰减速度。（补充：严格来说 $v_t$ 估计的是未减去均值的“二阶原点矩” $\mathbb{E}[g^2]$，原文简称为“方差”。）

原文：**偏差修正（bias correction）**是大多数讲解都会跳过的关键细节。在第 1 步，$m_1 = (1 - \beta_1) \cdot \text{gradient}$。当 $\beta_1 = 0.9$ 时，这就是 $0.1 \cdot \text{gradient}$——小了十倍。滑动平均还没热身起来。偏差修正对此做出补偿：

$$\begin{aligned}
\hat{m} &= \frac{m_t}{1 - \beta_1^t} \\
\hat{v} &= \frac{v_t}{1 - \beta_2^t}
\end{aligned}$$

公式解读：因为 $m_0 = 0$、$v_0 = 0$，在步数 $t$ 很小时，$m_t$ 和 $v_t$ 都会被初始零值严重拉低；除以 $(1-\beta_1^t)$ 和 $(1-\beta_2^t)$ 恰好把这种零初始化偏差抵消掉。随着 $t$ 增大，$\beta^t \to 0$，分母趋近于 1，修正自动淡出。（注：正如 0.3 节算例所示，分子与分母同时缺少修正时，因为 $\beta_2$ 比 $\beta_1$ 更接近 1、分母缩水更狠，实际更新步长反而会在头几步超速 3.16 倍。）

原文：第 1 步且 $\beta_1 = 0.9$ 时：$\hat{m} = m_1 / (1 - 0.9) = m_1 / 0.1 =$ 真实梯度。第 100 步时：$(1 - 0.9^{100})$ 约等于 1.0，修正随之消失。偏差修正对前 ~10 步很重要，在 ~50 步之后就无关紧要了。

原文：更新规则：

$$w = w - \text{lr} \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}$$

公式解读：分子 $\hat{m}$ 给出经过动量平滑且修正过偏差的更新方向，分母 $\sqrt{\hat{v}}+\epsilon$ 按该参数的历史梯度幅值做归一化缩放，再乘上基础学习率 $\text{lr}$。这样一来，不同量级的参数实际单步位移都会被自动规整到 $\text{lr}$ 附近。

原文：Adam 默认值：`lr = 0.001`，`beta1 = 0.9`，`beta2 = 0.999`，`epsilon = 1e-8`。这组默认值能搞定 80% 的问题。当它们不好使时，先改 `lr`，再改 `beta2`，几乎永远不要动 `beta1` 或 `epsilon`。

（补充，既有内容保留）

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)g^2$$

$$\hat{m}=\frac{m_t}{1-\beta_1^t},\qquad \hat{v}=\frac{v_t}{1-\beta_2^t},\qquad w = w - \text{lr}\cdot\frac{\hat{m}}{\sqrt{\hat{v}}+\epsilon}$$

偏差修正（0.3 节算过）：第 1 步把 m̂ 拉回真实梯度；第 100 步 $(1-0.9^{100})≈1$，修正自动消失——它只在前 ~10 步重要、50 步后无关紧要。默认值 lr=0.001、β₁=0.9、β₂=0.999、ε=1e-8 覆盖 80% 的问题；不灵时先调 lr，再 β₂。

### 2.5 AdamW：把权重衰减解耦

原文导语：L2 正则化在损失函数里加上 $\lambda w^2$。在裸 SGD 中，这与权重衰减（每一步从权重里减去 $\lambda w$）是等价的。在 Adam 中，这种等价性被打破了。

原文：Loshchilov & Hutter 的洞察在于：当你把 L2 加进损失再交给 Adam 处理梯度时，自适应学习率也会一并缩放正则项。梯度方差大的参数受到的正则化变少，梯度方差小的参数受到的正则化变多。这不是你想要的——你想要的是无论梯度统计量如何，所有参数都受到均匀一致的正则化。

原文：AdamW 的修法是在 Adam 更新之后，把权重衰减直接作用到权重本身：

$$w = w - \text{lr} \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon} - \text{lr} \cdot \lambda \cdot w$$

公式解读：右边由两项相减组成——第一项 $\text{lr}\cdot\frac{\hat{m}}{\sqrt{\hat{v}}+\epsilon}$ 是标准的自适应梯度更新，第二项 $\text{lr}\cdot\lambda\cdot w$ 是独立的权重衰减项，其中 $\lambda$ 是衰减系数（代码中的 `weight_decay`）。因为衰减项不再塞进梯度里走 $\sqrt{\hat{v}}$ 分母，每个权重每步都只按固定比例 $\text{lr}\cdot\lambda$ 向零收缩，实现了“解耦（decoupled）”。

原文：权重衰减项（$\text{lr} \cdot \lambda \cdot w$）不会被 Adam 的自适应因子缩放。每个参数都获得相同比例的收缩。

原文：这看起来像是个小细节，其实不是。在几乎所有任务上，AdamW 都能收敛到比“Adam ＋ L2 正则化”更好的解。它是 PyTorch 里训练 Transformer、扩散模型（diffusion models）以及大多数现代架构的默认优化器。BERT、GPT、LLaMA、Stable Diffusion——全都是用 AdamW 训练的。（补充：扩散模型是 Stable Diffusion 等图像生成模型背后的主流架构，通过逐步去噪生成样本。）

（补充，既有内容保留）

在 SGD 里，“损失加 $\lambda w^2$”与“每步减 $\lambda w$”等价。在 Adam 里不等价：L2 项进了梯度就会连同任务梯度一起被 $\hat{m}/\sqrt{\hat{v}}$ 缩放，正则强度随参数的梯度统计变化——不是你想要的。AdamW 的修法（Loshchilov & Hutter 2017）：

$$w = w - \text{lr}\cdot\frac{\hat{m}}{\sqrt{\hat{v}}+\epsilon} - \text{lr}\cdot\lambda w$$

衰减项不经过自适应缩放，每个参数获得同样的按比例收缩。原课参考：AdamW 在几乎所有任务上收敛到比 Adam+L2 更好的解，是 BERT、GPT、LLaMA、Stable Diffusion 的训练默认。

### 2.6 学习率：最重要的超参数

原文用一张流程图概括学习率取值对训练结果的影响，以及“恰到好处”时常见的调度策略：

```mermaid
graph TD
    LR["学习率"] --> TooHigh["过高（lr > 0.01）"]
    LR --> JustRight["恰到好处"]
    LR --> TooLow["过低（lr < 0.00001）"]

    TooHigh --> Diverge["损失爆炸<br/>权重变 NaN<br/>训练崩溃"]
    JustRight --> Converge["损失稳步下降<br/>到达好的极小值<br/>泛化良好"]
    TooLow --> Stall["损失下降缓慢<br/>卡在次优极小值<br/>浪费算力"]

    JustRight --> Schedule["通常需要调度"]
    Schedule --> Warmup["预热（Warmup）：从 0 爬升到最大值<br/>训练前 1%—10%"]
    Schedule --> Decay["衰减（Decay）：随时间降低<br/>余弦或线性"]

    classDef inFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef midFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class LR inFill
    class TooHigh,JustRight,TooLow,Schedule midFill
    class Diverge,Converge,Stall,Warmup,Decay outFill
```

（对应原文 mermaid 图翻译重画：黄色＝入口参数、蓝色＝取值区间与调度分支、绿色＝训练结果与具体调度方式。）读图两句：学习率偏高直接发散崩溃、偏低则停滞浪费算力；即便选到了合适的峰值区间，现代训练也常搭配“前 1%—10% 预热 ＋ 后续余弦/线性衰减”的调度方案。

原文：如果你只调一个超参数，就调学习率。学习率差 10 倍带来的影响，大于你会做的任何架构决策。常见默认值：

- SGD：`lr = 0.01` 到 `0.1`
- Adam / AdamW：`lr = 1e-4` 到 `3e-4`
- 微调预训练模型：`lr = 1e-5` 到 `5e-5`
- 学习率预热（warmup）：在前 1%—10% 的训练步里线性爬升

（补充，既有内容保留）

调一个超参就调它——lr 差 10 倍的影响大过多数架构改动。常用默认：SGD 0.01—0.1；Adam/AdamW 1e-4 到 3e-4；微调预训练模型 1e-5 到 5e-5。现代标配是 warmup（前 1—10% 步从 0 线性升到峰值）+ 衰减（cosine 或线性）。细节在[第09课](<09：学习率调度——warmup与衰减策略.md>)展开。

### 2.7 优化器对比

原文用一张横向流程图把四种优化器的演进与路径特征串在一起：

```mermaid
flowchart LR
    subgraph Path["优化路径"]
        SGD_P["SGD<br/>横穿山谷震荡<br/>慢但能找到平坦极小值"]
        Mom_P["SGD ＋ 动量<br/>路径更平滑<br/>比 SGD 快 3 倍"]
        Adam_P["Adam<br/>逐参数自适应<br/>收敛快"]
        AdamW_P["AdamW<br/>Adam ＋ 正确的权重衰减<br/>泛化最好"]
    end
    SGD_P --> Mom_P --> Adam_P --> AdamW_P

    classDef startFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef midFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef endFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class SGD_P startFill
    class Mom_P,Adam_P midFill
    class AdamW_P endFill
```

（对应原文 mermaid 图翻译重画：黄色＝基线起点、蓝色＝演进中的中间版本、绿色＝现代默认终点。）读图两句：从左到右依次叠加“动量平滑 → 逐参数自适应 → 解耦权重衰减”，每一步都修掉了前一代的一个痛点；但最左边的 SGD 并非完全淘汰，它在平坦极小值上的优势让它在特定架构上仍具竞争力。

### 2.8 按架构选优化器（原课决策表）

原文用一张决策流程图给出不同模型类型下的选型与起手超参：

```mermaid
flowchart TD
    Task["你在训练什么？"] --> Type{"模型类型？"}

    Type -->|"Transformer / LLM"| AdamW["AdamW<br/>lr=1e-4，wd=0.01—0.1"]
    Type -->|"CNN / ResNet"| SGD_M["SGD ＋ 动量<br/>lr=0.1，momentum=0.9"]
    Type -->|"GAN"| Adam2["Adam<br/>lr=2e-4，β₁=0.5"]
    Type -->|"微调（Fine-tuning）"| AdamW2["AdamW<br/>lr=2e-5，wd=0.01"]
    Type -->|"还不确定"| Default["从 AdamW 开始<br/>lr=3e-4，wd=0.01"]

    classDef gateFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class Task,Type gateFill
    class AdamW,SGD_M,Adam2,AdamW2,Default outFill
```

（对应原文 mermaid 图翻译重画：黄色＝入口提问与模型类型判断、绿色＝对应的推荐优化器与起手超参。）读图两句：Transformer 与微调清一色首选 AdamW（只是微调的 lr 低一个数量级），CNN 阵营偏向 SGD ＋ 动量，GAN 用更小 $\beta_1=0.5$ 的 Adam 减少震荡；拿不准时直接从 `AdamW(lr=3e-4, wd=0.01)` 起步。

原文此处配有名为 `optimizer-trajectory` 的插图，演示不同优化器在损失曲面上的优化轨迹（本笔记未收录原图）。

（补充，既有决策表与说明保留）

| 在训什么 | 优化器 | 起手超参 |
|---|---|---|
| Transformer / LLM | AdamW | lr=1e-4，wd=0.01—0.1 |
| CNN / ResNet | SGD + momentum | lr=0.1，momentum=0.9 |
| GAN | Adam | lr=2e-4，β₁=0.5 |
| 微调预训练模型 | AdamW | lr=2e-5，wd=0.01 |
| 不知道选什么 | AdamW | lr=3e-4，wd=0.01 |

（补充：CNN 阵营偏爱 SGD 的理由是它常找到更平坦的极小值、泛化更好——平坦与否与泛化的关系详见[第07课](<07：正则化——L2、Dropout与早停.md>)的 BatchNorm 一节。）

## 三、操作前准备

Build It 全程只用 Python 标准库（math、random），无第三方依赖；Use It 需要 PyTorch：

~~~bash
python -m pip install torch
~~~

先激活你已有的 Python 虚拟环境；下文安装命令只供按需执行，本次没有替你安装或运行任何训练。四个优化器类相互独立，Step 5 的网络依赖前面的 sigmoid 定义。

## 四、Build It：原课分步代码与中文讲解

（说明：原文 Build It 的第 1—4 步只有小节标题与代码、没有导语，第 5 步有一句导语；以下各步代码逐字保留既有代码块，正文同时补齐第 5 步原文导语的逐句翻译。）

### 4.1 第 1 步：裸 SGD

~~~python
# 本块中文说明：两行核心的最简优化器。
class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        for i in range(len(params)):
            params[i] -= self.lr * grads[i]
~~~

接口约定：`step(params, grads)` 原地修改参数列表。用 0.3 节的数字：params=[1.0]、grads=[0.3]、lr=0.1 → step 后 params=[0.97]。

### 4.2 第 2 步：动量 SGD

~~~python
# 本块中文说明：维护速度列表，历史梯度指数累加。
class SGDMomentum:
    def __init__(self, lr=0.01, beta=0.9):
        self.lr = lr
        self.beta = beta
        self.velocities = None

    def step(self, params, grads):
        if self.velocities is None:
            self.velocities = [0.0] * len(params)  # 惰性初始化
        for i in range(len(params)):
            self.velocities[i] = self.beta * self.velocities[i] + grads[i]
            params[i] -= self.lr * self.velocities[i]
~~~

手算对照：两步梯度都 0.3 → v 依次 0.3、0.57，对应 0.3 节的 0.97、0.913。

### 4.3 第 3 步：Adam

~~~python
# 本块中文说明：一阶/二阶矩 + 偏差修正 + 自适应步长。
import math

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)

        self.t += 1  # 步数计数器，偏差修正要用

        for i in range(len(params)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grads[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grads[i] ** 2

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)  # 偏差修正
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            params[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.epsilon)
~~~

手算对照：0.3 节算过，恒定梯度 0.3 下第一步 w 从 1.0 到 0.999。（核对 2026-11-26：括号里原写“没有偏差修正只有约 0.00003”是笔误——无修正的第一步实际走约 0.00316、超速 3.16 倍，详见 0.3 的修正说明。）

### 4.4 第 4 步：AdamW

~~~python
# 本块中文说明：Adam 之后追加一行不经过自适应缩放的衰减。
class AdamW:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)

        self.t += 1

        for i in range(len(params)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grads[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grads[i] ** 2

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            params[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.epsilon)
            params[i] -= self.lr * self.weight_decay * params[i]  # 解耦衰减：直接作用于权重
~~~

注意最后一行的顺序：衰减用的是刚更新过的 w。与 Adam 的差异只有这一行（0.3 节：0.999 → 0.99899）。

### 4.5 第 5 步：四种优化器训练对比

原文导语：用全部四种优化器在第 05 课的圆环数据集上训练同一个两层网络，比较收敛表现。

（补充，既有导读保留）

同一两层网络（圆环数据、ReLU 隐藏、sigmoid 输出、BCE 损失）分别用四个优化器训练，比收敛。网络把全部参数展平成一个列表交给优化器，更新后再回填。

~~~python
# 本块中文说明：参数展平/回填 + 优化器接管更新步。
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


class OptimizerTestNetwork:
    def __init__(self, optimizer, hidden_size=8):
        random.seed(0)
        self.hidden_size = hidden_size
        self.optimizer = optimizer

        self.w1 = [[random.gauss(0, 0.5) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0] * hidden_size
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

    def get_params(self):
        params = []
        for row in self.w1:
            params.extend(row)
        params.extend(self.b1)
        params.extend(self.w2)
        params.append(self.b2)
        return params

    def set_params(self, params):
        idx = 0
        for i in range(self.hidden_size):
            for j in range(2):
                self.w1[i][j] = params[idx]
                idx += 1
        for i in range(self.hidden_size):
            self.b1[i] = params[idx]
            idx += 1
        for i in range(self.hidden_size):
            self.w2[i] = params[idx]
            idx += 1
        self.b2 = params[idx]

    def forward(self, x):
        self.x = x
        self.z1 = []
        self.h = []
        for i in range(self.hidden_size):
            z = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            self.z1.append(z)
            self.h.append(max(0.0, z))

        self.z2 = sum(self.w2[i] * self.h[i] for i in range(self.hidden_size)) + self.b2
        self.out = sigmoid(self.z2)
        return self.out

    def compute_grads(self, target):
        eps = 1e-15
        p = max(eps, min(1 - eps, self.out))
        d_loss = -(target / p) + (1 - target) / (1 - p)
        d_sigmoid = self.out * (1 - self.out)
        d_out = d_loss * d_sigmoid

        # 梯度顺序与 get_params 展平顺序一一对应
        grads = [0.0] * (self.hidden_size * 2 + self.hidden_size + self.hidden_size + 1)
        idx = 0
        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            d_h = d_out * self.w2[i] * d_relu
            grads[idx] = d_h * self.x[0]
            grads[idx + 1] = d_h * self.x[1]
            idx += 2

        for i in range(self.hidden_size):
            d_relu = 1.0 if self.z1[i] > 0 else 0.0
            grads[idx] = d_out * self.w2[i] * d_relu
            idx += 1

        for i in range(self.hidden_size):
            grads[idx] = d_out * self.h[i]
            idx += 1

        grads[idx] = d_out
        return grads

    def train(self, data, epochs=300):
        losses = []
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            for x, y in data:
                pred = self.forward(x)
                grads = self.compute_grads(y)
                params = self.get_params()
                self.optimizer.step(params, grads)  # 优化器原地改 params
                self.set_params(params)             # 回填网络

                eps = 1e-15
                p = max(eps, min(1 - eps, pred))
                total_loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
                if (pred >= 0.5) == (y >= 0.5):
                    correct += 1
            avg_loss = total_loss / len(data)
            accuracy = correct / len(data) * 100
            losses.append((avg_loss, accuracy))
            if epoch % 75 == 0 or epoch == epochs - 1:
                print(f"    Epoch {epoch:3d}: loss={avg_loss:.4f}, accuracy={accuracy:.1f}%")
        return losses
~~~

（核对/补充：原课页面到类定义为止，未展示四个优化器的运行调用。仿照前两课结构可补：）

~~~python
# 本块中文说明：（补充）原课未展示的对比运行入口。
data = make_circle_data()
for name, opt in [
    ("SGD", SGD(lr=0.1)),
    ("Momentum", SGDMomentum(lr=0.1, beta=0.9)),
    ("Adam", Adam(lr=0.01)),
    ("AdamW", AdamW(lr=0.01, weight_decay=0.01)),
]:
    print(f"\n=== Training with {name} ===")
    net = OptimizerTestNetwork(opt, hidden_size=8)
    net.train(data, epochs=300)
~~~

（补充说明：该入口的 lr 是本篇给的保守起点、未经原课确认，输出数值未经本机运行。另注意本网络是逐样本更新（batch size 1），Adam 类优化器在单样本噪声下的表现与常规小批量训练不完全相同。）

## 五、把代码运行起来：补充入口与检查

（补充）四个优化器是独立类，先于网络定义即可。以下最小检查不依赖随机数，全部可手算复核：

~~~python
# 本块中文说明：补充的手算复核入口（对应 0.3 节算例）。

# SGD：w=1.0，两步梯度 0.3
opt = SGD(lr=0.1)
p = [1.0]
opt.step(p, [0.3]); assert abs(p[0] - 0.97) < 1e-12
opt.step(p, [0.3]); assert abs(p[0] - 0.94) < 1e-12

# 动量：v1=0.3, v2=0.57
opt = SGDMomentum(lr=0.1, beta=0.9)
p = [1.0]
opt.step(p, [0.3]); assert abs(p[0] - 0.97) < 1e-12
opt.step(p, [0.3]); assert abs(p[0] - 0.913) < 1e-12  # 0.97 - 0.1*0.57

# 动量抵消震荡：+0.2 后 -0.2，第二步只回挪 0.002（v2 = 0.9*0.2-0.2 = -0.02）
opt = SGDMomentum(lr=0.1, beta=0.9)
p = [1.0]
opt.step(p, [0.2])
before = p[0]
opt.step(p, [-0.2])
assert abs(p[0] - before - 0.002) < 1e-9  # 第二步位移 = lr*|v2| = 0.002

# Adam：恒定梯度 0.3，第一步位移 ≈ lr
opt = Adam(lr=0.001)
p = [1.0]
opt.step(p, [0.3])
assert abs(p[0] - 0.999) < 1e-9  # 偏差修正后 m_hat/sqrt(v_hat)=1
opt.step(p, [0.3])
assert abs(p[0] - 0.998) < 1e-9

# AdamW：比 Adam 多缩 0.001*0.01*w
opt = AdamW(lr=0.001, weight_decay=0.01)
p = [1.0]
opt.step(p, [0.3])
assert abs(p[0] - 0.99899) < 1e-6  # 0.999 - 0.001*0.01*0.999 ≈ 0.998990
print("all optimizer checks passed")
~~~

补充检查方法：训练时打印 Adam 内部 `self.t` 与某个参数的 m/v，验证前 10 步偏差修正显著、之后趋近 1（本机未运行 4.5，结论为原课参考）。

## 六、Use It：使用现成工具

原文导语：PyTorch 优化器自带参数组、梯度裁剪与学习率调度：

（补充，既有导读保留）

PyTorch 的优化器自带参数组、梯度裁剪接口与调度器：

~~~python
# 本块中文说明：PyTorch 标准训练循环的骨架。
import torch
import torch.optim as optim

model = torch.nn.Sequential(
    torch.nn.Linear(784, 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 10),
)

optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

for epoch in range(100):
    optimizer.zero_grad()                                  # 1. 清梯度
    output = model(torch.randn(32, 784))                   # 2. 前向
    loss = torch.nn.functional.cross_entropy(output, torch.randint(0, 10, (32,)))  # 3. 损失
    loss.backward()                                        # 4. 反向
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 5. 裁剪（可选）
    optimizer.step()                                       # 6. 更新
    scheduler.step()                                       # 7. 调度（可选）
~~~

原文：这个模式永远是：`zero_grad`、`forward`、`loss`、`backward`、（`clip`）、`step`、（`schedule`）。把顺序背下来。搞错顺序（例如在 `optimizer.step()` 之前调用 `scheduler.step()`）是隐蔽 bug 的常见来源。

原文：对于 CNN，许多实践者仍然更偏爱带动量的 SGD（`lr=0.1`、`momentum=0.9`、`weight_decay=1e-4`）配合阶梯（step）或余弦（cosine）调度。SGD 能找到更平坦的极小值，往往泛化更好。对于 Transformer 和 LLM，AdamW 配上预热（warmup）＋余弦衰减是普遍默认。没有经过实测的理由，不要跟这一共识对着干。

（补充，既有概括保留）

顺序要背下来：zero_grad、forward、loss、backward、(clip)、step、(schedule)。调错顺序（比如 scheduler.step() 先于 optimizer.step()）是经典的隐蔽 bug。原课的实践建议：CNN 用 SGD+momentum（lr=0.1, momentum=0.9, wd=1e-4）配 step/cosine 调度；transformer/LLM 用 AdamW + warmup + cosine 衰减；没有测量过的理由，不要跟这些共识对着干。

## 七、失败模式、原文边界与工程注意

1. lr 不当仍是第一死因：Adam 也会发散，只是更宽容。损失 NaN/暴涨 → 先降 10 倍 lr；配合梯度裁剪（max_norm=1.0）可以救高 lr 训练（原课练习 4 的方向）。
2. Adam 不是总更快到“更好”：它收敛快，但泛化上 SGD+momentum 在 CNN 上常反超（平坦极小值假说）。别用“前 100 轮谁快”下结论。
3. 偏差修正写错（忘了 `self.t += 1` 或用了错误的幂）不报错，只是前几步更新异常小/大——0.3 节的手算就是抓这个的。
4. 4.5 的展平/回填是教学写法，真实框架里参数是引用共享的；自己复刻时若 get_params 返回的是拷贝，务必记得 set_params 回填（核对：原课正是这么做的）。
5. Adam 的 ε 不是可随便调的“安全余量”：ε 过大等价于给所有参数加同一个下限步长缩放，会破坏自适应（补充）。
6. 原文边界：原课说动量提速“3 倍量级（10000 步 vs 3000—5000 步）”——这是特定病态问题上的参考值，不是普适常数。
7. 逐样本（batch size 1）更新时二阶矩估计噪声很大，本课网络如此、真实训练很少如此（补充：把 4.5 改成小批量是很好的练习）。
8. 调参优先级牢记：lr → β₂ → （几乎从不动）β₁、ε。把力气花在刀刃上。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节说明：本课产出 `outputs/prompt-optimizer-selector.md`——一个为任意架构选择合适优化器与学习率的决策提示词。

原课产出 `outputs/prompt-optimizer-selector.md`（为任意架构选优化器与学习率的决策提示词）。本篇改写成自查模板，直接嵌在这里，不另建输出文件：

~~~markdown
检查优化器选择：说明模型类型对应的优化器与起手超参（Transformer→AdamW、CNN→SGD+momentum、GAN→Adam β₁=0.5）；学习率是多少、依据什么选定；是否有 warmup/衰减调度及其配置；是否启用梯度裁剪及阈值；训练循环顺序是否为 zero_grad→forward→loss→backward→(clip)→step→(schedule)；损失发散时先做什么（降 lr、加裁剪）写进预案。所有未实际运行的数值标为参考。
~~~

## 九、Exercises：保留原课练习与验收方法

原文题面逐句翻译（原课未标注难度）：

1. 实现 Nesterov 动量：在“前瞻点（lookahead）”（$w - \text{lr} \cdot \beta \cdot v$）而非当前位置计算梯度。在圆环数据集上将其收敛表现与标准动量进行比较。
2. 实现学习率预热（warmup）调度：在前 10% 的训练步里从 0 线性爬升到 `max_lr`，然后按余弦衰减（cosine decay）降到 0。对比使用“Adam ＋ 预热”与不带预热的 Adam 训练，测量在圆环数据集上达到 90% 准确率需要多少轮（epochs）。
3. 在 Adam 训练过程中跟踪每个参数的有效学习率（effective learning rate），其定义为 $\text{lr} \cdot \hat{m} / (\sqrt{\hat{v}} + \epsilon)$。绘制第 10、50 和 200 步之后有效学习率的分布图。所有参数都在以同样的速度更新吗？
4. 实现梯度裁剪（按全局范数裁剪，clip by global norm），将最大梯度范数设为 1.0。使用高学习率（Adam 取 `lr=0.01`）对比带裁剪与不带裁剪的训练，在 10 个随机种子上统计各自有多少次运行发生发散（损失变成 `NaN`）。
5. 在一个大权重网络上对比 Adam 与 AdamW：把所有权重初始化为 $[-5, 5]$ 内的随机值（远大于正常初始化范围），以 `weight_decay=0.1` 训练 200 轮，绘制两种优化器在训练过程中权重 L2 范数的变化曲线。AdamW 应当展现出更快的权重收缩。

（补充，既有概括与验收标准保留）

1. 原课：实现 Nesterov 动量——在“前瞻点”$w - \text{lr}\cdot\beta v$ 而非当前位置求梯度，与标准动量比收敛。验收标准：能解释“先看前方的坡”与“先走再修正”的区别，并在圆环数据上给出两者的损失曲线对比。
2. 原课：实现 warmup 调度——前 10% 步线性升到 max_lr、之后 cosine 衰减到 0；对比 Adam 加与不加 warmup 到达 90% 准确率所需的轮数。验收标准：报告“到达 90% 的轮数”这一单一指标，并解释为什么初期大 lr 会伤害刚初始化的二阶矩估计。
3. 原课：跟踪 Adam 训练中每个参数的有效学习率 $\text{lr}\cdot\hat{m}/(\sqrt{\hat{v}}+\epsilon)$，画 10、50、200 步后的分布。验收标准：能回答“所有参数在以同样速度更新吗”——预期答案是否定的，并解释 m 与 v 的比值如何造成差异（原课参考方向）。
4. 原课：实现按全局范数的梯度裁剪（max_norm=1.0），用高学习率（Adam lr=0.01）在 10 个随机种子上数“多少次发散（损失变 NaN）”。验收标准：能展示裁剪显著降低发散次数（原课参考结论），并解释裁剪不改变梯度方向、只缩放幅度。
5. 原课：在权重初始化为 [−5, 5] 均匀分布的大权重网络上对比 Adam vs AdamW（weight_decay=0.1，200 轮），画权重 L2 范数随训练的变化。验收标准：能展示 AdamW 的权重范数下降更快（原课预期），并说明为什么 Adam 里的 L2 会被自适应缩放削弱。

## 十、术语与完成标准

原课 Key Terms 表（10 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 学习率（Learning rate） | “步长” | 乘在梯度更新上的标量因子；训练中影响力最大的单一超参数 |
| SGD | “基础梯度下降” | 随机梯度下降：在小批量上计算梯度，通过减去 $\text{lr} \cdot \text{gradient}$ 更新权重 |
| 动量（Momentum） | “滚球类比” | 历史梯度的指数滑动平均；抑制震荡并加速方向一致的分量 |
| RMSProp | “自适应学习率” | 将每个参数的梯度除以近期梯度的滑动均方根（RMS），使各参数学习率趋于均衡 |
| Adam | “默认优化器” | 结合动量（一阶矩）与 RMSProp（二阶矩），并对初始步施加偏差修正 |
| AdamW | “做对的 Adam” | 带解耦权重衰减的 Adam；将正则化直接作用在权重上而非经过梯度通道 |
| 偏差修正（Bias correction） | “滑动平均的预热” | 除以 $(1 - \beta^t)$，以补偿 Adam 矩估计零初始化带来的初始偏差 |
| 权重衰减（Weight decay） | “把权重缩一缩” | 每一步减去权重值的一定比例；一种惩罚大权重的正则化手段 |
| 学习率调度（Learning rate schedule） | “随时间调整 lr” | 在训练过程中动态调整学习率的函数；预热（warmup）＋余弦衰减是现代默认 |
| 梯度裁剪（Gradient clipping） | “给梯度范数封顶” | 当梯度向量范数超过阈值时按比例缩小它；防止梯度爆炸导致的过大更新 |

（补充，既有速记段保留）

学习率：更新步长的标量倍数，最重要的超参数；SGD：小批量梯度上 $w \leftarrow w-\text{lr}\cdot g$；动量：梯度的指数滑动平均，同向加速、反向抵消；RMSProp：按梯度平方滑动平均给每个参数调速；Adam：一阶矩+二阶矩+偏差修正；AdamW：衰减不经过自适应缩放的 Adam；偏差修正：除以 $(1-\beta^t)$ 补偿零初始化；权重衰减：每步按比例向 0 缩权重；学习率调度：warmup+cosine 是现代默认；梯度裁剪：范数超阈值时整体缩小；鞍点：高维损失面的大片平坦区。

完成检查：

- 能手算 SGD/动量/Adam/AdamW 各走两步（0.3 节算例）。
- 能写出偏差修正公式并算出“第一步 m̂ 恰好等于 g”。
- 能解释动量为什么抵消震荡方向、放大一致方向（并算出 +0.2/−0.2 的例子）。
- 能说出 Adam 与 AdamW 那一行差异及其后果。
- 能背出按架构选优化器的表格与训练循环的固定顺序。
- 知道调参优先级：lr → β₂ → 其他。

## 十一、验证范围与来源许可

原课 Build It 共 5 个分段，代码已逐字转录嵌入本篇（仅按本篇格式添加中文说明与注释，未改逻辑）；其中 4.5 的运行调用原课未展示，本篇以（补充）块显式补写并标注。Use It 的 PyTorch 代码同样保留。原课页面未展示运行输出，本篇未虚构“原课参考”数值；第五节“可手算复核”的断言均对应 0.3 节算例。本次未执行训练或下载任何数据/模型。写作完成后，将正文各 python 代码块抽出为临时 .py 文件，用 `python -c "import ast; ast.parse(...)"` 逐一做静态语法检查，结果见下方记录。

本次验证记录（2026-11-06）：
- 抓取课程页一次成功，以原文为准整理；未使用凭记忆的内容。
- 正文 8 个 python 代码块（4.1—4.5 含补充入口、第五、六节）全部通过 `ast.parse` 静态语法检查；第五节手算断言（SGD 0.97/0.94、动量 0.97/0.913、Adam 0.999/0.998、AdamW 0.99899）在临时脚本中实际执行复核通过（属玩具断言检查，不构成训练或性能实验）。
- 未做：4.5 的四优化器训练对比、warmup 实验、梯度裁剪种子实验。

2026-12-25 重写记录：按『原文完整翻译＋补充』的新标准重写本篇。补齐为逐句翻译的原文内容：篇首来源行补入原文一句话导语（弯引号）与元信息（类型 Build、语言 Python、前置第 03.05 课、时长约 75 分钟）；一节补齐 The Problem 全部六段与 Learning Objectives 四条；二节 2.1—2.6、2.8 补齐各小节全部原文段落，新增 2.7（优化器对比）以对齐原文 Optimizer Comparison 小节，并在 2.8 文字提及原文 `optimizer-trajectory` 插图；四节 4.5 补入原文 Step 5 导语；六节 Use It 补齐首尾三段逐句翻译；八节 Ship It 补齐产出说明；九节 Exercises 补齐五道题完整题面逐句翻译（原课未标注难度）；十节补齐 10 行原课 Key Terms 三列表格；十一节补齐 Further Reading 四篇文献中译。图：按本库 Mermaid 三色规范译入原文全部 3 张 mermaid 图（2.6 学习率影响与调度图、2.7 优化器演进对比图、2.8 按架构选优化器决策图），每张图均附颜色含义与读图说明；0.1 既有总览 mermaid 图逐字保留（一字未改）。公式：原文 7 处独立公式全部转写为 LaTeX（2.1 一处、2.2 一处、2.3 一处、2.4 三处、2.5 一处），每处紧跟“公式解读：”，并保留全部既有紧凑公式与补充概念解释（病态条件、二阶原点矩、扩散模型）。小节重排与交叉引用更新：因插入 2.7（优化器对比），原 2.7（按架构选优化器）重编号为 2.8，同步更新 0.1 正文两处与 0.3 速查表一处对 2.7 的交叉引用（0.1 mermaid 图块内原样保留“2.7 选型菜单”并在图前括注说明）。勘误核对 1 处：一节既有概括原写作“4 号权重”，核对原文实为“第 4,721 号权重”，在译文准确译出并在既有概括前加核对注（既有句原样保留）。代码块零改动、既有补充零删减；本次未运行代码，历史验证记录（2026-11-06）原样保留。

原文 Further Reading 部分的中译：

- Kingma & Ba，《Adam: A Method for Stochastic Optimization》（2014）——Adam 的原始论文，包含收敛性分析与偏差修正推导
- Loshchilov & Hutter，《Decoupled Weight Decay Regularization》（2017）——证明了 L2 正则化与权重衰减在 Adam 中并不等价，并提出了 AdamW
- Smith，《Cyclical Learning Rates for Training Neural Networks》（2017）——引入了学习率范围测试（LR range test）和周期性学习率调度，省去微调固定学习率的麻烦
- Ruder，《An Overview of Gradient Descent Optimization Algorithms》（2016）——涵盖各类优化器变体的最佳单篇综述，对比与直觉清晰明了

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
