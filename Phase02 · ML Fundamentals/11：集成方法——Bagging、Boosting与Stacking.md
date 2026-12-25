# 11：集成方法——Bagging、Boosting与Stacking

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/02-ml-fundamentals/11-ensemble-methods) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/02-ml-fundamentals/11-ensemble-methods/docs/en.md)。原题：Ensemble Methods。前置：[第10课偏差与方差](<10：偏差与方差——误差分解、学习曲线与欠过拟合.md>)、[第04课决策树与随机森林](<04：决策树与随机森林.md>)。原文一句话导语：“一群弱学习器，组合得当就成了强学习器——这不是比喻，是定理。”原文元信息：类型 Build；语言 Python；前置第二阶段第 10 课（偏差-方差权衡）；时长约 120 分钟。

## 零、初学者先读：一堆“不太行”的模型，凭什么合起来变强

> 2026-11-04 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。

### 0.1 先理解这一课在做什么

看病时找一个医生可能误诊，找五个医生分别诊断再投票，多数意见往往更可靠——前提是五个医生别都犯同一种错。集成方法（ensemble methods）就是这件事的工程版：训练多个“各自都不完美”的模型，用平均或投票把它们合并。有效的关键不是模型多，而是它们**犯的错不一样**。

### 0.2 本课术语先翻成白话

- 集成（ensemble）=多个模型组合成的一个“大模型”
- 基学习器/弱学习器（base/weak learner）=集成里的单个成员模型
- bagging=并行训练多份、各自用不同的抽样数据、最后平均或投票
- bootstrap=有放回地抽 n 次凑成一份新训练集
- OOB（out-of-bag）袋外样本=某棵树这次没抽到的约36.8%样本，可当免费验证集
- boosting=串行训练，每个新模型专门纠正前面模型犯的错
- 决策桩（decision stump）=只有一次分裂的深度1树
- AdaBoost=用“调样本权重”实现纠错的经典boosting算法
- 残差（residual）=真实值−当前预测值，回归里“还没解释掉的误差”
- 学习率/收缩（shrinkage）=每棵新树的贡献打几折再加进模型
- stacking=把几个不同模型的预测当新特征，再训练一个“元模型”
- 多样性（diversity）=成员模型错误互不相关的程度，集成的命根子

### 0.3 用小数字走一遍

三个独立医生，每人准确率0.6。多数投票（至少2人对）正确的概率：

$$3\times0.6^2\times0.4+0.6^3=0.432+0.216=0.648$$

比单人的0.6高。但如果三人总是犯一样的错（完全相关），投票结果还是0.6——这就是“多样性”为什么关键。

AdaBoost小算例：某轮加权错误率 err=0.3，则该模型权重 $\alpha=0.5\ln(0.7/0.3)\approx0.42$。分错的样本权重乘 $e^{0.42}\approx1.53$ 变大，分对的乘 $1/1.53\approx0.65$ 变小——下一轮的模型就会更在意分错的那些点。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按顺序读：`DecisionStump`（会找“一次分裂里加权错误最小”的那刀）→ `AdaBoostScratch`（循环：训练桩→算err→算α→调权重）→ `SimpleRegressionTree`（原文缺失，第五节补充）→ `GradientBoostingScratch`（循环：算残差→用树拟合残差→小步累加）。核心数据结构：AdaBoost 存两张表 `stumps`（桩列表）和 `alphas`（对应权重）；GB 存 `trees` 列表加一个常数 `initial_pred`。

### 0.5 理解检查（含参考答案）

**问题1：** bagging 和 boosting 分别主要压低误差的哪一项？

**参考答案：** bagging 主要降方差（各自过拟合的方向不同，平均后抵消）；boosting 主要降偏差（每个新模型专门补前面的系统性错误）。

**问题2：** 两个准确率0.6的模型，什么时候集成后还是0.6？

**参考答案：** 两者错误完全相关（总是同时错在同一批样本）时，投票不改变任何预测，集成无效。

**问题3：** AdaBoost里 α 什么时候大？它控制什么？

**参考答案：** err 越小 α 越大（α=0.5·ln((1−err)/err)），α 是这个模型在最终加权投票里的“话语权”；err≥0.5时α≤0，比瞎猜还差的模型话语权为零或为负。

能解释“多样性、α、残差”这三个小例后，进入正文。

---

## 一、这一课解决什么问题？

单个决策树好训练、好解释，但容易过拟合；单个线性模型在复杂边界上欠拟合。与其花几天设计“完美模型”，不如把一堆不完美模型组合起来。原文 The Problem 一段的完整翻译：单棵决策树训练快、容易解释，但它会过拟合；单个线性模型在复杂边界上会欠拟合；你可以花好几天去工程化一个完美的模型架构——也可以把一堆不完美的模型组合起来，得到比任何一个单独使用都更好的东西。

集成方法做的就是这件事。它们是在表格数据上赢 Kaggle 竞赛最可靠的技术，驱动着多数生产 ML 系统，并且把偏差-方差权衡活生生演示出来。Bagging 降方差，Boosting 降偏差，Stacking 学习在哪些输入上该信任哪些模型。原课的动机：集成是表格数据竞赛中最可靠的技术，也是多数生产ML系统的核心；同时它把[第10课](<10：偏差与方差——误差分解、学习曲线与欠过拟合.md>)的偏差-方差权衡变成了看得见的操作——bagging压方差、boosting压偏差、stacking学“什么输入该信哪个模型”。

原课学习目标（Learning Objectives）的翻译：

- 从零实现 AdaBoost 与梯度提升，并解释 boosting 如何串行地降低偏差。
- 搭建一个 bagging 集成，演示“对去相关的模型取平均”如何在不增加偏差的情况下降低方差。
- 从“各自瞄准误差的哪个分量”的角度比较 bagging、boosting 与 stacking。
- 评估集成多样性，并解释为什么弱学习器越独立、数量越多，多数投票的准确率越高。

## 二、核心概念与推导

### 2.1 多数投票为什么有效（Why Ensembles Work）

原文导语：假设你有 N 个**相互独立**的分类器，每个准确率均为 p>0.5，多数投票的准确率：

$$P(\text{多数正确})=\sum_{k>N/2}\binom{N}{k}p^k(1-p)^{N-k}$$

公式解读：这是二项分布的“过半尾部求和”——$\binom{N}{k}$ 是 N 个模型里恰好 k 个答对的组合数，$p^k(1-p)^{N-k}$ 是某个具体组合出现的概率，把所有 k>N/2 的情况加起来就是“多数正确”的概率。单个模型只比瞎猜略好（p 略大于 0.5），但 N 个独立模型答对的个数集中在 Np 附近——只要 Np 明显超过 N/2，多数一侧就几乎总是对的，且 N 越大越稳。

原文接着给数值：21 个准确率 60% 的分类器，多数投票准确率约 74%；101 个分类器时升到 84%。模型犯的错各不相同时，错误会相互抵消。核对（补充）：按上式逐项求和（可手算）：N=21、p=0.6 时约 **0.83**；N=101、p=0.6 时约 **0.98**（正态近似）。原课这两个数值与其自己给出的公式不符（核对），但结论方向——模型越多、独立时投票越准——不受影响。另注意：公式假设独立，真实模型高度相关，实际提升远低于理论值。

关键要求是**多样性**（diversity）。如果所有模型犯同样的错，组合它们毫无帮助。集成有效，是因为它靠以下手段制造多样的模型：

- 不同训练子集（bagging）
- 不同特征子集（随机森林）
- 串行纠错（boosting）
- 不同模型家族（stacking）

### 2.2 Bagging（Bootstrap Aggregating）与随机森林

原文导语：bagging 靠“让每个模型在训练数据的不同 bootstrap 样本上训练”来制造多样性。

```mermaid
flowchart TD
    D["训练数据"] --> B1["Bootstrap 样本 1"]
    D --> B2["Bootstrap 样本 2"]
    D --> B3["Bootstrap 样本 3"]
    D --> BN["Bootstrap 样本 N"]
    B1 --> M1["模型 1"]
    B2 --> M2["模型 2"]
    B3 --> M3["模型 3"]
    BN --> MN["模型 N"]
    M1 --> V["平均或多数投票"]
    M2 --> V
    M3 --> V
    MN --> V
    V --> P["最终预测"]
    classDef dataFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef modelFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef coreFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class D dataFill
    class B1,B2,B3,BN,M1,M2,M3,MN modelFill
    class V,P coreFill
```

（对应原文 mermaid 图翻译重画：蓝色＝训练数据，黄色＝各 bootstrap 样本与在各自样本上训出的模型，绿色＝聚合与最终预测。）读图：同一份训练数据有放回地抽出 N 份不同的 bootstrap 样本，各自训练一个模型；预测时把 N 个模型的结果平均或投票得到最终预测——并行训练、最后聚合。

bagging 对每个成员用一份 bootstrap 样本（有放回抽 n 次，与原数据同大小）。约63.2%的不同样本会出现在每份里，剩下36.8%是袋外（OOB）样本，可当免费验证集（[第04课](<04：决策树与随机森林.md>)有 bootstrap 手算）。bagging 在不明显增加偏差的前提下降低方差：每棵树各自过拟合自己的 bootstrap 样本，但每棵树的过拟合各不相同，平均后噪声抵消——方差降、偏差几乎不变。随机森林（random forest）=bagging＋每次分裂只考虑随机特征子集，这迫使树之间更加多样。候选特征数的典型取值：分类用 `sqrt(n_features)`，回归用 `n_features/3`（是惯例不是定律）。

### 2.3 Boosting（串行纠错）

原文导语：boosting 串行地训练模型，每个新模型专注于前面模型搞错的那些样本。

```mermaid
flowchart LR
    D["带权重的数据"] --> M1["模型 1"]
    M1 --> E1["找出错误"]
    E1 --> W1["提高错误样本的权重"]
    W1 --> M2["模型 2"]
    M2 --> E2["找出错误"]
    E2 --> W2["提高错误样本的权重"]
    W2 --> M3["模型 3"]
    M3 --> F["所有模型的加权和"]
    classDef stepFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef modelFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef coreFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class D,E1,W1,E2,W2 stepFill
    class M1,M2,M3 modelFill
    class F coreFill
```

（对应原文 mermaid 图翻译重画：黄色＝串行训练的模型，蓝色＝数据与“找错误、调权重”的中间步骤，绿色＝最终的加权合成。）读图：数据带着权重进入模型 1，找出错误、提高错样本的权重后交给模型 2，如此接力；最后一格是所有模型的加权和——每一步都依赖上一步的输出，所以是串行，与 bagging 的并行相反。

boosting 降低偏差：每个新模型纠正当前集成至今的系统性错误，最终预测是所有模型的加权求和，越好的模型权重越高。代价：轮数太多会过拟合——它不停拟合“难”样本，而难样本里可能有噪声（原文：boosting 跑太多轮会过拟合，因为它不停去拟合更难的样本，其中一些可能是噪声）。

### 2.4 AdaBoost

原文导语：AdaBoost（Adaptive Boosting，自适应提升）是第一个实用的 boosting 算法。它可与任何基学习器搭配，典型选择是决策桩（decision stump，深度 1 的树）。AdaBoost 用“样本权重”实现，算法：

1. 初始权重 $w_i=1/N$；
2. 每轮训练弱学习器 $h_t$（通常决策桩），算加权错误率 $err_t=\sum w_i\,\mathbb{I}(h_t(x_i)\neq y_i)/\sum w_i$；
3. 模型权重 $\alpha_t=0.5\ln\frac{1-err_t}{err_t}$；
4. 权重更新 $w_i\leftarrow w_i\,\exp(-\alpha_t\,y_i\,h_t(x_i))$ 再归一化（分错的样本 $y_ih_t(x_i)=-1$，权重变大）；
5. 最终 $H(x)=\mathrm{sign}\left(\sum_t\alpha_t h_t(x)\right)$。

公式解读：$err_t$ 是按样本权重加权的错误率——权重大的样本“错不起”，对 err 的贡献更大。$\alpha_t=0.5\ln\frac{1-err_t}{err_t}$ 是这个模型在最终加权投票里的话语权：err 越小 α 越大；err=0.5（与瞎猜相当）时 α=0；err 更大时 α 为负。权重更新式的机关在 $y_ih_t(x_i)$ 的符号：分对为 ＋1，权重乘 $e^{-\alpha}$ 缩小；分错为 −1，权重乘 $e^{\alpha}$ 放大——下一轮的弱学习器被迫更关注这些点（数值小例见 0.3 节）。

原文：错误率更低的模型得到更高的 α；被错分的样本获得更高的权重，使下一个模型聚焦于它们。

### 2.5 梯度提升（Gradient Boosting）

原文导语：梯度提升把 boosting 推广到任意损失函数。它不靠给样本重新加权，而是让每个新模型去拟合当前集成的残差（损失函数的负梯度）。原文算法框（逐行翻译）：

~~~text
梯度提升算法（原文算法框的翻译）：

1. 初始化：F_0(x) = argmin_c sum(L(y_i, c))

2. 对 t = 1 到 T：
   a. 计算伪残差：
      r_i = -dL(y_i, F_{t-1}(x_i)) / dF_{t-1}(x_i)
   b. 用一棵树 h_t 拟合残差 r_i
   c. 找最优步长：
      gamma_t = argmin_gamma sum(L(y_i, F_{t-1}(x_i) + gamma * h_t(x_i)))
   d. 更新：
      F_t(x) = F_{t-1}(x) + learning_rate * gamma_t * h_t(x)

3. 最终预测：F_T(x)
~~~

（既有表述保留）梯度提升把 boosting 推广到任意可导损失：每个新模型拟合当前集成的**负梯度**（伪残差）：

$$r_i=-\frac{\partial L(y_i,F_{t-1}(x_i))}{\partial F_{t-1}(x_i)},\qquad F_t=F_{t-1}+\text{lr}\cdot\gamma_t\cdot h_t$$

公式解读：左式回答“第 t 轮该学什么”——在当前预测 $F_{t-1}(x_i)$ 处对损失求导并取负，得到“朝哪个方向修改预测能让损失降得最快”；对平方误差它恰好就是普通残差。右式回答“学到之后加多少”——新树 $h_t$ 的输出先乘最优步长 $\gamma_t$（算法框第 c 步对每棵树单独做一维搜索得到），再乘学习率（收缩），小步累加，不让任何一棵树独揽话语权。

对平方误差损失，伪残差就是普通残差 $r_i=y_i-F_{t-1}(x_i)$——每棵树 literally 在拟合前面所有人的误差。学习率（shrinkage，收缩）控制每棵树贡献多少：更小lr要更多树但通常泛化更好，典型0.01～0.3。

### 2.6 XGBoost：为什么它统治表格数据

原文导语：XGBoost（eXtreme Gradient Boosting，极端梯度提升）是加了工程优化的梯度提升，这些优化让它快、准、且抗过拟合：

- **正则化目标**：对叶子权重的 L1 与 L2 惩罚，防止单棵树过于自信。
- **二阶近似**：同时使用损失的一阶与二阶导数，给出更好的分裂决策。
- **稀疏感知分裂**：原生处理缺失值——在每个分裂处学习缺失数据的最佳走向。
- **列抽样**：像随机森林那样在每次分裂时对特征抽样，换取多样性。
- **加权分位草图（weighted quantile sketch）**：在分布式数据上高效寻找连续特征的分裂点。
- **缓存友好的分块结构**：针对 CPU 缓存行优化的内存布局。

（既有概括保留）XGBoost = 梯度提升 ＋ 工程优化：叶子权重的 L1/L2 正则；目标函数用一阶＋二阶导数（分裂决策更准）；原生处理缺失值（每个分裂学一个缺省方向）；列抽样；加权分位草图；缓存友好的存储结构。原课断言“表格数据上 XGBoost/LightGBM 一贯优于神经网络，且短期内不会改变”——这是经验性倾向而非定理，第七节第 3 条再讨论边界。原文还有一句：如果你的数据能装进一张行列表格，就从梯度提升开始。

### 2.7 Stacking（元学习）

原文导语：stacking 把多个基模型的预测当作元学习器（meta-learner）的输入特征。

```mermaid
flowchart TD
    D["训练数据"] --> M1["模型 1：随机森林"]
    D --> M2["模型 2：SVM"]
    D --> M3["模型 3：逻辑回归"]
    M1 --> P1["预测 1"]
    M2 --> P2["预测 2"]
    M3 --> P3["预测 3"]
    P1 --> META["元学习器"]
    P2 --> META
    P3 --> META
    META --> F["最终预测"]
    classDef dataFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef modelFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef coreFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class D dataFill
    class M1,M2,M3,P1,P2,P3 modelFill
    class META,F coreFill
```

（对应原文 mermaid 图翻译重画：蓝色＝训练数据，黄色＝三个异构基模型与它们的预测，绿色＝元学习器与最终预测。）读图：三个不同家族的基模型各自对数据产生预测，三份预测作为元特征交给元学习器，由它输出最终预测——基模型之间没有先后依赖，与 boosting 恰好相反。

stacking 把基模型（随机森林、SVM、逻辑回归……）的预测当作元学习器的输入特征，元学习器学会“哪个区域信谁”：如果随机森林在某些区域更好、SVM 在另一些区域更好，元学习器会学会相应地分配信任（原文）。关键纪律：基模型的元特征必须由**训练集上的交叉验证**产生，绝不能用训练数据既训基模型又产元特征——原文强调，为避免数据泄漏，基模型预测必须经训练集上的交叉验证产生，从不在同一批数据上既训练基模型又生成元特征。

### 2.8 投票（Voting）

原文导语：最简单的集成——直接把预测组合起来。

- **硬投票（hard voting）**：对类别标签做多数投票。
- **软投票（soft voting）**：平均预测概率，选平均概率最高的类；通常更好，因为它用上了置信度信息。

原文此处配有名为 f3-ensemble-average 的插图（本笔记未收录原图）。

### 2.9 用一个小例子把概念串起来（补充）

三类方法各演一遍（补充）：bagging——5棵树每棵只见63%的样本，错得不重样，平均后方差变小；boosting——第1棵桩把一半样本分错，它们的权重翻倍，第2棵桩被迫切开那块区域，如此接力；stacking——森林在密集区准、线性模型在外围稳，元模型在密集区听森林、外围听线性。共同前提始终是成员的错误别完全相关。

## 三、操作前准备

需要 NumPy；对比 sklearn 时需要 scikit-learn；XGBoost/LightGBM 仅在你想跑原课 Use It 延伸时才需要安装。

~~~bash
python -m pip install numpy scikit-learn
~~~

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 4 段。第1段实现决策桩，第2段 AdaBoost，第3段梯度提升，第4段（与 sklearn 对比）原文只描述未给代码。注意：第3段用到的 `SimpleRegressionTree` 在原课文档中未定义——原文缺 `SimpleRegressionTree`，第五节补充。

### 4.1 决策桩：只有一个分裂的基学习器

原文导语：“`code/ensembles.py` 里的代码全部从零实现。我们从决策桩开始：一棵只有一次分裂的树。”桩在“每个特征的每个候选阈值×两个极性”里暴力搜索，找加权错误最小的那次分裂。标签必须是 {−1, +1}（AdaBoost 的权重更新公式依赖这个约定）。`fit` 不返回 self，与 sklearn 风格不同，教学代码如此，照抄即可。

~~~python
# 本块中文说明：决策桩=深度1的树，枚举所有(特征,阈值,极性)找加权错误最小的分裂。
class DecisionStump:
    def __init__(self):
        self.feature_idx = None   # 选中的特征编号
        self.threshold = None    # 分裂阈值
        self.polarity = 1        # 方向：1表示小于阈值判-1；-1表示大于阈值判-1
        self.alpha = None        # 由 AdaBoost 填写的模型权重

    def fit(self, X, y, weights):
        n_samples, n_features = X.shape
        best_error = float("inf")

        for f in range(n_features):               # 逐特征
            thresholds = np.unique(X[:, f])       # 用实际取值当候选阈值
            for thresh in thresholds:              # 逐阈值
                for polarity in [1, -1]:           # 两个方向都试
                    pred = np.ones(n_samples)
                    pred[polarity * X[:, f] < polarity * thresh] = -1
                    error = np.sum(weights[pred != y])  # 加权错误率
                    if error < best_error:
                        best_error = error
                        self.feature_idx = f
                        self.threshold = thresh
                        self.polarity = polarity

    def predict(self, X):
        n = X.shape[0]
        pred = np.ones(n)
        idx = self.polarity * X[:, self.feature_idx] < self.polarity * self.threshold
        pred[idx] = -1
        return pred
~~~

### 4.2 AdaBoost：串行调权重

每轮：训练桩→算加权err（clip 避免除零和 log(0)）→算 α→按 α 放大分错样本的权重→归一化。最终预测是所有桩的 α 加权和再取符号。

~~~python
# 本块中文说明：AdaBoost 主循环——训练弱学习器、计算α、更新样本权重。
class AdaBoostScratch:
    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.stumps = []
        self.alphas = []

    def fit(self, X, y):
        n = X.shape[0]
        weights = np.full(n, 1 / n)          # 初始均匀权重

        for _ in range(self.n_estimators):
            stump = DecisionStump()
            stump.fit(X, y, weights)
            pred = stump.predict(X)

            err = np.sum(weights[pred != y])            # 加权错误率
            err = np.clip(err, 1e-10, 1 - 1e-10)        # 数值保护

            alpha = 0.5 * np.log((1 - err) / err)       # 模型话语权
            weights *= np.exp(-alpha * y * pred)        # 分错的样本权重变大
            weights /= weights.sum()                    # 归一化

            stump.alpha = alpha
            self.stumps.append(stump)
            self.alphas.append(alpha)

    def predict(self, X):
        total = sum(a * s.predict(X) for a, s in zip(self.alphas, self.stumps))
        return np.sign(total)                # 加权和的符号即最终类别
~~~

### 4.3 梯度提升：逐棵拟合残差

从“全体均值”这个最粗的预测出发，每轮算残差、用回归树拟合残差、乘学习率后累加。预测时把初始均值和所有树的小步贡献加起来。

~~~python
# 本块中文说明：梯度提升(平方误差)——每棵新树拟合当前残差，小步累加。
class GradientBoostingScratch:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.lr = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.initial_pred = None

    def fit(self, X, y):
        self.initial_pred = np.mean(y)               # 第0步：常数预测=均值
        current_pred = np.full(len(y), self.initial_pred)

        for _ in range(self.n_estimators):
            residuals = y - current_pred            # 平方损失下负梯度=残差
            tree = SimpleRegressionTree(max_depth=self.max_depth)
            tree.fit(X, residuals)
            update = tree.predict(X)
            current_pred += self.lr * update        # 收缩后累加
            self.trees.append(tree)

    def predict(self, X):
        pred = np.full(X.shape[0], self.initial_pred)
        for tree in self.trees:
            pred += self.lr * tree.predict(X)
        return pred
~~~

### 4.4 与 sklearn 对比（原文仅描述）

原文导语（第 4 步）：“代码验证我们的从零实现与 sklearn 的 `AdaBoostClassifier` 和 `GradientBoostingClassifier` 准确率相近，并把所有方法并排比较。”原课说仓库代码会验证自实现与 `AdaBoostClassifier`、`GradientBoostingClassifier` 的准确率相近，并把所有方法并排比较。该段在文档中没有代码，本文不转录；第六节给出 sklearn 等价用法。

## 五、把代码运行起来：补充入口与检查

（补充）原文缺 `SimpleRegressionTree`，这里补一个最小实现——方差减少选分裂的浅层回归树，接口（`fit(X, y)`/`predict(X)`）与 `GradientBoostingScratch` 的调用对齐：

~~~python
# 本块中文说明：补充的最小回归树——按方差减少量贪心选分裂，供梯度提升调用。
class SimpleRegressionTree:
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = 0.0                    # 叶子输出：该节点目标均值

    def fit(self, X, y):
        self.value = float(np.mean(y))
        if self.max_depth <= 0 or np.all(y == y[0]):
            return self                     # 停止条件：深度用尽或已纯净
        best_gain, best_f, best_t = 0.0, None, None
        n, parent_var = len(y), np.var(y)
        for f in range(X.shape[1]):
            for t in np.unique(X[:, f])[:-1]:
                mask = X[:, f] <= t
                nl = int(mask.sum())
                if nl == 0 or nl == n:
                    continue
                gain = parent_var - (nl / n) * np.var(y[mask]) \
                       - ((n - nl) / n) * np.var(y[~mask])   # 加权方差减少
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, f, t
        if best_f is None:
            return self                     # 没有任何分裂能改善
        self.feature, self.threshold = best_f, best_t
        mask = X[:, self.feature] <= self.threshold
        self.left = SimpleRegressionTree(self.max_depth - 1).fit(X[mask], y[mask])
        self.right = SimpleRegressionTree(self.max_depth - 1).fit(X[~mask], y[~mask])
        return self

    def predict_one(self, x):
        node = self
        while node.feature is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])
~~~

（补充）最小运行入口，本次未执行训练，仅给出结构：

~~~python
# 本块中文说明：补充的最小入口——生成小数据集，验证AdaBoost与梯度提升可跑通。
rng = np.random.RandomState(0)

# 分类：标签必须是{-1, +1}
X_cls = rng.randn(200, 2)
y_cls = np.where(X_cls[:, 0] + X_cls[:, 1] > 0, 1, -1)
ada = AdaBoostScratch(n_estimators=20)
ada.fit(X_cls, y_cls)
assert set(np.unique(ada.predict(X_cls))).issubset({-1.0, 1.0})

# 回归：正弦加噪
X_reg = rng.uniform(-2, 2, size=(100, 1))
y_reg = np.sin(X_reg[:, 0]) + 0.05 * rng.randn(100)
gb = GradientBoostingScratch(n_estimators=50, learning_rate=0.1, max_depth=3)
gb.fit(X_reg, y_reg)
assert gb.predict(X_reg).shape == (100,)
~~~

结构检查（可手算预期）：桩在单特征 `[1,2,3,4]`、标签 `[1,1,-1,-1]` 时应选阈值 2.5 附近使错误为 0；GB 第一轮拟合的是 `y − mean(y)`。

## 六、Use It：使用现成工具

原文 Use It 分“何时用哪种方法”与“表格数据的生产栈”两小节。原课的方法选择表（中文翻译，“主要降低”一列是方法的主要倾向，不是保证）：

| 方法 | 主要降低 | 适用 | 注意 |
|---|---|---|---|
| Bagging/随机森林 | 方差 | 噪声大、特征多 | 对偏差没帮助 |
| AdaBoost | 偏差 | 干净数据、简单基学习器 | 对离群点和噪声敏感 |
| 梯度提升 | 偏差 | 表格数据、竞赛 | 训练慢、不调参易过拟合 |
| XGBoost/LightGBM | 两者 | 生产表格ML | 超参数很多 |
| Stacking | 两者 | 榨取最后1～2% | 复杂、元学习器易过拟合 |
| Voting | 方差 | 快速组合多样模型 | 模型不多样就没用 |

原课的表格数据生产顺序（原文：对多数表格预测问题，按这个顺序尝试）：

1. 默认参数的 LightGBM 或 XGBoost；
2. 调 n_estimators、learning_rate、max_depth、min_child_weight；
3. 还差最后 0.5% 时，用 3～5 个多样的模型搭 stacking 集成；
4. 全程使用交叉验证。

原文断言：表格数据上神经网络几乎总是不如梯度提升，尽管研究不断尝试；TabNet、NODE 及类似架构偶尔打平、很少真正击败调好的 XGBoost（此说法的边界见第七节第 3 条）。sklearn 等价入口（补充）：

~~~python
# 本块中文说明：sklearn 的 AdaBoost 与梯度提升对应接口。
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier

ada = AdaBoostClassifier(n_estimators=50, random_state=42)
gbt = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                 max_depth=3, random_state=42)
~~~

## 七、失败模式、原文边界与工程注意

1. 多样性不达标时集成无效：成员错误高度相关（同一数据、同一特征、同一种子）时，加模型只是加计算量。
2. boosting 轮数过多会拟合噪声“难样本”，验证集不涨就该停；early stopping 交给[第12课](<12：超参数调优——网格、随机与贝叶斯搜索.md>)。
3. 原课“神经网络在表格数据上几乎总是不如梯度提升、短期不会改变”过于绝对。梯度提升是强默认选项，但 TabNet、NODE 等偶有打平；具体数据、具体评估说了算。
4. “21个0.6→约74%”“101个→约84%”与其公式不符（核对，见2.1）；且公式本身假设独立，真实收益低于理论。
5. stacking 的元特征必须由训练集内的交叉验证产生，否则元学习器看到基模型背下来的答案，验证分数虚高。
6. `DecisionStump` 用 `np.unique` 的实际取值当阈值、三重循环暴力搜索，特征多或取值多时非常慢——教学实现，不是性能参考（补充）。
7. 原课 `SimpleRegressionTree` 未在文档中给出，本文第五节补充；若与仓库 `code/ensembles.py` 的实现不同，以仓库为准。
8. AdaBoost 标签约定 {−1,+1}；换成 {0,1} 后 `exp(-alpha*y*pred)` 的权重更新就不再是“分错变大”（核对，可从公式直接验证）。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It：产出 `outputs/prompt-ensemble-selector.md`（帮你为给定数据集选对集成方法的提示词——描述你的数据（规模、特征类型、噪声水平、类别平衡）与要解决的问题，提示词会走一遍决策清单、推荐方法、给起步超参、并警告该方法的常见错误）与 `outputs/skill-ensemble-builder.md`（完整选型指南技能）。下面是中文学习版自查模板：

~~~markdown
集成方案检查：说明数据规模、特征类型、噪声水平与类别平衡；列出候选方法（bagging/boosting/stacking/voting）及各自针对的误差成分；说明多样性来源（数据/特征/序列/模型家族）；给出成员数量、学习率与早停策略；报告交叉验证分数与单独最优成员的对比——集成没赢过最优单模型时说明多样性不足；所有未实际运行的数值标注为参考。
~~~

## 九、Exercises：保留原课练习与验收方法

1. （自评难度：Easy）给 AdaBoost 加“每轮记录训练准确率”，画准确率-轮数曲线，找收敛点。验收：曲线可复现（固定种子），能指出何时不再明显改善；不要求精确收敛轮数。
2. （自评难度：Medium）给回归树加随机特征子采样，实现随机森林：100棵树、`max_features=sqrt(n_features)`，平均预测，对比单树方差。验收：多次划分数据重跑，报告方差变化方向；不预设固定降幅。
3. （自评难度：Medium）给梯度提升加 early stopping：验证损失10轮不改善即停。验收：报告实际用掉的树数与验证曲线；“多少棵够”以你的曲线为准。
4. （自评难度：Medium-Hard）三基模型（逻辑回归、决策树、KNN）+逻辑回归元学习器的 stacking，用5折CV产元特征。验收：能展示元特征构造过程无泄漏（基模型从不接触自己产出元特征的同折数据），并与单模型比较。
5. （自评难度：Easy）默认参数 XGBoost 对比自实现梯度提升，并计时。验收：报告准确率差与时间差；速度差取决于环境，不预设倍数。

## 十、术语与完成标准

原课 Key Terms 表（9 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| Bagging | “随机子集各自训” | bootstrap 聚合：在 bootstrap 样本上训练多个模型、平均预测以降方差 |
| Boosting | “盯住难的样本” | 串行训练，每个模型纠正当前集成的错误以降偏差 |
| AdaBoost | “给数据重新加权” | 靠样本权重更新的 boosting：错分点在下一个学习器里权重更高 |
| 梯度提升（gradient boosting） | “拟合残差” | 每个新模型拟合损失函数负梯度的 boosting |
| XGBoost | “Kaggle 神器” | 带正则化、二阶优化与系统级加速的梯度提升 |
| Stacking | “模型摞模型” | 用基模型的预测当输入特征，训练一个元学习器 |
| 随机森林（random forest） | “一堆随机化的树” | 决策树做 bagging，每个节点再随机抽特征子集增加多样性 |
| 集成多样性（ensemble diversity） | “犯不同的错” | 各模型的误差不相关，集成才能优于个体 |
| 袋外误差（out-of-bag error） | “免费验证” | 没被 bootstrap 抽中的样本（约 36.8%）天然充当验证集 |

完成检查：

- 能手算三个0.6独立模型的多数投票准确率（0.648）。
- 能算 err=0.3 时的 α 和分错样本权重的放大倍数（≈1.53）。
- 能解释平方损失下“拟合残差”与“拟合负梯度”是同一件事。
- 能说出 stacking 元特征为什么必须用 CV 产生。
- 能指出 bagging 与 boosting 各自的过拟合风险长什么样。

## 十一、验证范围与来源许可

原课 Build It 共 4 个分段：第1~3段代码逐字转录并加中文注释（逻辑未改），第4段原文仅文字描述未转录；Use It 的方法表转述为中文。原文缺失的 `SimpleRegressionTree` 与最小入口在第五节明确标为补充。本次验证：把正文 python 代码块抽出存临时 .py 文件，逐块做了 ast.parse 静态语法检查（2026-11-04，Python 3.12，临时脚本逐块解析），全部通过；未运行任何训练或模型，正文所有性能数值均为原课参考或可手算预期。数值核对（多数投票概率）由公式手工求和完成。

2026-12-25 重写记录：按“原文完整翻译＋补充”的新标准重写本篇。补充的原文内容（按节）：一节补 The Problem 全段逐句翻译与 Learning Objectives 四条（放一节末尾，参照 05 课写法）；2.1 补“关键要求是多样性、犯同样的错则组合无益”与多样性来源四条列表，新增公式解读；2.2 补小节导语句，插入原文 bagging mermaid 图（翻译重画、按本库三色规范上色）；2.3 补 boosting mermaid 图与“降低偏差、更好模型权重更高”句；2.4 补 AdaBoost 出处句（第一个实用 boosting 算法、任意基学习器、决策桩）与“错误更低的模型 α 更高”句，新增公式解读；2.5 补原文算法框的 ~~~text 逐行翻译（含 F_0 初始化、γ_t 最优步长与最终预测 F_T(x)——原笔记此前缺这三步），新增公式解读；2.6 补六项工程优化的逐条翻译与“数据装得进表格就从梯度提升开始”句；2.7 补 stacking mermaid 图与“森林某些区域更好、SVM 其他区域更好”的路由句；2.8 投票按原文独立成小节，补“最简单的集成”导语、硬/软投票双语标注，并收录原文 f3-ensemble-average 插图的提及；六节补 Use It 两小节的原文结构、生产顺序的逐条列表与“神经网络几乎总是不如梯度提升”整句；九节为五道练习补（自评难度）标签（原课本身无难度标签）；十节 Key Terms 表保持 9 条全译。公式处理：原文 math 围栏公式 1 处（2.1 多数投票）保持 LaTeX 结构原样粘贴并核对该笔记既有版本与原文一致，新增“公式解读”3 处（2.1、2.4、2.5）。二节小节按原文 Concept 顺序重排为 2.1～2.9：原 2.3 拆为 2.3（Boosting）与 2.4（AdaBoost），原 2.6 拆为 2.7（Stacking）与 2.8（投票），原补充小例 2.7 顺移为 2.9 并保留（补充）标注；全文交叉引用同步检查（“见 2.1”仍指多数投票一节，无失效引用；零节无编号引用）。勘误两处：十节 Key Terms 计数由 11 改为 9（原表实为 9 个术语）；篇首元信息补“语言 Python”。python 代码块经脚本与改前版本逐块比对，逐字一致；本次未做任何代码运行验证，历史验证记录（2026-11-04）原样保留。

原文 Further Reading 部分的中译：

- [Schapire & Freund: Boosting: Foundations and Algorithms](https://mitpress.mit.edu/9780262526036/)——AdaBoost 两位提出者所写的 boosting 专著。
- [Friedman: Greedy Function Approximation: A Gradient Boosting Machine (2001)](https://doi.org/10.1214/aos/1013203451)——梯度提升的原始论文。
- [Chen & Guestrin: XGBoost (2016)](https://arxiv.org/abs/1603.02754)——XGBoost 论文。
- [Wolpert: Stacked Generalization (1992)](https://www.sciencedirect.com/science/article/abs/pii/S0893608005800231)——stacking 的原始论文。
- [scikit-learn Ensemble Methods](https://scikit-learn.org/stable/modules/ensemble.html)——实用参考。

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
