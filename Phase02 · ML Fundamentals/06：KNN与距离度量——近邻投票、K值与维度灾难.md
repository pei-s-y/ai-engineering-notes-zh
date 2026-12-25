# 06：KNN与距离度量——近邻投票、K值与维度灾难

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/02-ml-fundamentals/06-knn-and-distances) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/02-ml-fundamentals/06-knn-and-distances/docs/en.md)。原题：K-Nearest Neighbors and Distances。原文一句话导语：“存下一切；预测时看看邻居——最简单却真正管用的算法。”原文元信息：类型 Build；语言 Python、TypeScript；前置第一阶段第 14 课（范数与距离）；时长约 90 分钟。

## 零、初学者先读：新来的家伙，问问他邻居是谁

> 2026-11-04 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。距离与范数的直觉对应 Phase 1 第 14 课；分类的评估指标见[第03课](<03：逻辑回归——sigmoid、交叉熵与决策边界.md>)。

### 0.1 先理解这一课在做什么

想判断一个新住户的收入水平？看他住的那栋楼里离他最近的几户人家。KNN（K 最近邻）就是这个思路：不学任何参数，把训练数据整个存起来；预测时算新点到所有训练点的距离，取最近的 K 个，分类就让他们投票、回归就取平均。它“懒”到没有训练阶段，却在中小数据集上出奇地好用——而且它就是今天向量数据库、RAG 检索的算法内核，只是名字换了。

### 0.2 本课术语先翻成白话

- K=投票时请几个邻居，唯一的超参数
- 训练阶段=KNN 没有训练阶段，只是把数据存起来
- 惰性学习（lazy learning）=先不干活，预测时才算（KNN）
- 急切学习（eager learning）=训练时就学好紧凑模型（线性回归、SVM 等）
- L2 / 欧氏距离=直线距离，平时说的“距离”
- L1 / 曼哈顿距离=横平竖直走的距离，对离群点更稳
- 余弦距离=只看向量夹角不看长度，文本/词向量的标配
- Minkowski 距离=带参数 p 的一族距离：p=1 是 L1，p=2 是 L2，p→∞ 是切比雪夫（最大坐标差）
- 距离加权（weighted KNN）=近的邻居票更重，权重取 1/(距离＋ε)
- 维度灾难（curse of dimensionality）=维度一高所有点距离趋同，“最近”失去意义
- KD 树=按特征轴反复对半切空间的二叉树，低维时查询快
- 球树=用嵌套超球面切空间的树，中维度更好
- 近似最近邻（ANN）=亿级规模的工程方案（HNSW、IVF 等），牺牲精确换速度
- 特征缩放=距离类方法的前提，否则大数值特征独占“远近”

### 0.3 用小数字走一遍

一维训练点：A(0)、B(1)、C(4)，A、B 是类 0（回归值 1、3），C 是类 1（回归值 10）。查询点 q=0.9。

距离：到 A 是 0.9，到 B 是 0.1，到 C 是 3.1。

- K=1 分类：最近是 B → 判类 0。
- K=3 分类：三票里类 0 拿两票 → 还是类 0。
- K=2 回归（不加权）：平均值 (3＋1)/2=2。
- K=2 回归（加权）：权重 1/0.1=10、1/0.9≈1.11，加权平均 (10×3＋1.11×1)/11.11≈2.8——离得近的 B 把预测拉向自己的 3。

再感受一下距离族：a=(1,0)、b=(0,1)：L2=√2≈1.414，L1=2，余弦距离=1−0=1；而 a=(1,1)、b=(2,2)：L2=√2，余弦距离=0（方向相同）——选哪种“距离”直接决定谁是谁的邻居。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按顺序读：四个距离函数（纯数学，无状态）→ `KNN` 类（fit 只存数据，predict 调 `_predict_one`——这个方法原文没给，第五节补齐）→ `KDTree`（原课只给骨架，完整版在仓库 `code/knn.py`，第五节给简化实现）→ `standardize`。核心数据结构：`X_train`/`y_train` 两个平行列表，第 i 个样本 = (X_train[i], y_train[i])；`distance_fn` 作为参数传入，函数本身当值用。

### 0.5 理解检查（含参考答案）

**问题1：** K=1 和 K=N（样本总数）各是什么极端？

**参考答案：** K=1 时边界贴着每个点走，训练误差为零、方差极大（过拟合）；K=N 时永远输出全局多数类，偏差最大（欠拟合）。K 是偏差与方差的旋钮。

**问题2：** 为什么文本要用余弦距离而不是 L2？

**参考答案：** 文本向量的长度往往只反映文档长短或词频总量，方向才携带“讲什么”的信息；余弦忽略长度只看方向。此外高维下 L2 受维度灾难影响更重。

**问题3：** 为什么 KNN 必须标准化特征？

**参考答案：** 距离把各维差异直接相加：0～1000 的特征会把 0～1 的特征完全淹没，“最近邻”实际由那一个大数值特征决定。

三问都清楚了就进正文。

---

## 一、这一课解决什么问题？

你有一份数据集。一个新的数据点来了，你需要给它分类或预测它的值。与从数据里学参数的做法（比如线性回归或 SVM）不同，你只是找到离新点最近的 K 个训练点，让他们投票。

这就是 K 近邻。没有训练阶段，没有要学的参数，没有要最小化的损失函数。你存下整个训练集，预测时才计算距离。

听起来简单得不像能用的算法。但 KNN 在很多问题上出奇地有竞争力，尤其是中小规模数据集；深入理解它还会带出几个基础概念：距离度量的选择（衔接第一阶段第 14 课）、维度灾难、惰性与急切学习之分。

KNN 还在现代 AI 里无处不在，只是换了名字。向量数据库（vector database）就是在嵌入上做 KNN 检索；检索增强生成（RAG，retrieval-augmented generation）找的就是 K 个最近的文档块；推荐系统找相似的用户或物品。算法是同一个，规模和数据结构不同。

原课学习目标（Learning Objectives）的翻译：

- 从零实现 KNN 分类与回归，支持可配置的 K 与距离加权投票。
- 比较 L1、L2、余弦、Minkowski 距离度量，并为给定的数据类型选出合适的一种。
- 解释维度灾难，并演示 KNN 为什么在高维空间中退化。
- 构建一棵用于高效近邻搜索的 KD 树，分析它何时胜过暴力搜索。

本课从零实现 KNN（四种距离、分类与回归、KD 树骨架、特征标准化），并理解维度灾难为什么是它的高维天敌。

## 二、核心概念与推导

### 2.1 KNN 的工作流程

给定一组带标签的数据点和一个新的查询点：

1. 计算查询点到数据集中每个点的距离
2. 按距离排序
3. 取最近的 K 个点
4. 分类：K 个邻居之间多数投票
5. 回归：K 个邻居取值的平均（或加权平均）

```mermaid
flowchart TD
    Q["查询点 ?"] --> D["对全部训练点<br/>计算距离"]
    D --> S["按距离排序"]
    S --> K["取最近的 K 个"]
    K --> C{"分类<br/>还是回归？"}
    C -->|"分类"| V["多数投票"]
    C -->|"回归"| A["取平均"]
    V --> P["预测结果"]
    A --> P
    classDef queryFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef stepFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class Q queryFill
    class D,S,K,C stepFill
    class V,A,P outFill
```

（对应原文 mermaid 图翻译重画：蓝色＝查询点与任务分岔，黄色＝中间步骤，绿色＝输出。）读图说明：全部计算都发生在预测时——算距离、排序、取 K、按任务聚合；所谓“训练”只是把数据存好，这正是 2.8 节要讲的“惰性”。

这就是全部算法。没有拟合，没有梯度下降，没有轮数（epoch）。

~~~text
查询点 ? ──▶ 对全部训练点算距离 ──▶ 排序 ──▶ 取 K 个
                                                  ├── 分类：多数投票 ──▶ 预测
                                                  └── 回归：平均 ─────▶ 预测
（补充：原课流程图的文字版）
~~~

### 2.2 K 的选择：唯一的超参数

K 是唯一的超参数。它控制的是偏差与方差的权衡（bias-variance trade-off）：

| K | 行为 |
|---|---|
| K=1 | 边界贴每个点走，训练误差为零，高方差，过拟合 |
| 小 K（3–5） | 对局部结构敏感，能抓复杂边界 |
| 大 K | 边界更平滑，抗噪，但可能欠拟合 |
| K=N | 处处预测多数类，偏差最大 |

对 N 个点的数据集，常见的起步选择是 $K=\sqrt{N}$；二分类用奇数 K 避免平票（原课建议，非硬规则）。

```mermaid
flowchart LR
    subgraph S1["K＝1（过拟合）"]
        A["锯齿状边界<br/>贴着每个点走"]
    end
    subgraph S2["K＝15（合适）"]
        B["平滑边界<br/>捕捉真实模式"]
    end
    subgraph S3["K＝N（欠拟合）"]
        C["平坦边界<br/>处处预测多数类"]
    end
    A -->|"增大 K"| B
    B -->|"增大 K"| C
    classDef overFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef goodFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    classDef underFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    class A overFill
    class B goodFill
    class C underFill
```

（对应原文 mermaid 图翻译重画：黄色＝K=1 过拟合、绿色＝K=15 合适、蓝色＝K=N 欠拟合。）读图说明：K 是从过拟合拧向欠拟合的旋钮——K=1 边界锯齿、K=15 平滑、K=N 平坦到只剩多数类，与上表逐行对应。

### 2.3 距离度量：定义什么叫“近”

距离函数定义了什么叫“近”。不同的度量会产生不同的邻居、不同的预测。

**L2（欧氏）** 是默认：直线距离（原文公式，仅译注）。

$$d(a, b) = \sqrt{\sum_i (a_i - b_i)^2}$$

公式解读：$\sum_i (a_i-b_i)^2$ 把每一维的差先平方再相加——平方既保证正负差不互相抵消，也会放大大的差异；开根号把结果拉回与原坐标相同的量纲。它就是勾股定理在 d 维的推广。命门在对特征尺度敏感：数值范围大的那一维的平方项会吞掉其他维的贡献，所以原课叮嘱“永远先标准化”。

对特征尺度敏感。在 KNN 里用 L2 之前永远要先标准化特征。

**L1（曼哈顿）** 对绝对差求和。因为不把差异平方，它比 L2 对离群点更稳健（原文公式，仅译注）。

$$d(a, b) = \sum_i \lvert a_i - b_i \rvert$$

公式解读：每一维差的绝对值直接相加——像在棋盘街上只能横平竖直地走，总路程就是各段之和。不平方，所以一个很大的差不会被二次放大，这正是“对离群点比 L2 稳健”的来源；代价是与几何上的“直线远近”略有出入。

**余弦距离** 度量向量之间的夹角，忽略长度。文本与嵌入数据的必需品（原文公式，仅译注）。

$$d(a, b) = 1 - \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}$$

公式解读：分式 $\frac{a\cdot b}{\|a\|\,\|b\|}$ 是余弦相似度——分子是点积，分母把两个向量的长度约掉，只剩夹角信息；用 1 减它变成“距离”：方向相同为 0、正交为 1、反向为 2。文本与嵌入数据里长度常只反映文档长短（噪声），方向才是语义，所以它是标配。

**Minkowski** 用参数 p 推广 L1 与 L2（原文公式，仅译注）。

$$\begin{aligned}
& d(a, b) = \left( \sum_i \lvert a_i - b_i \rvert^p \right)^{1/p} \\[6pt]
& p=1\text{：曼哈顿} \\
& p=2\text{：欧氏} \\
& p \to \infty\text{：切比雪夫（最大绝对差）}
\end{aligned}$$

公式解读：一族距离的统一写法——p 是“怎么罚大差异”的旋钮：指数 p 越大，大的那一维差在求和里话语权越重；p=1 退化为 L1，p=2 退化为 L2，p→∞ 时只剩最大的那一个绝对差（切比雪夫）。工程价值是一个参数就能在 L1 与 L2 之间连续滑动。

用哪种度量取决于数据（原课表格的完整中译）：

| 数据类型 | 最佳度量 | 原因 |
|---|---|---|
| 数值特征，尺度相近 | L2（欧氏） | 默认选择，适合空间数据 |
| 数值特征，有离群点 | L1（曼哈顿） | 稳健，不放大大的差异 |
| 文本嵌入 | 余弦 | 长度是噪声，方向是语义 |
| 高维稀疏 | 余弦或 L1 | L2 受维度灾难之苦 |
| 混合类型 | 自定义距离 | 按特征类型组合各度量 |

速记（补充）：数值特征同量纲用 L2；有离群点用 L1；文本/嵌入用余弦；高维稀疏用余弦或 L1；混合类型自造组合距离。

### 2.4 距离加权 KNN

标准 KNN 给全部 K 个邻居同等的权重。但距离 0.1 处的邻居理应比距离 5.0 处的更重要——等权投票让两者话语权相同，并不合理（补充强调）。

**距离加权 KNN** 把每个邻居的权重取为距离的倒数（原文公式，仅译注）：

$$\begin{aligned}
& \text{weight}_i = \frac{1}{\text{distance}_i + \epsilon} \\[6pt]
& \text{分类：加权计票} \\
& \text{回归：加权平均} = \frac{\sum_i w_i y_i}{\sum_i w_i}
\end{aligned}$$

公式解读：权重是距离的倒数——距离 0.1 的邻居权重约是距离 5.0 的邻居的 50 倍，话语权随距离线性衰减。分母里的 ε 防除零：查询点与某个训练点完全重合时距离为 0，权重会爆成无穷；加 ε 后该邻居权重极大，效果等于“直接采用它的答案”。回归的加权平均 $\frac{\sum_i w_i y_i}{\sum_i w_i}$ 是把预测放在邻居值的权重重心上。

ε 防止查询点与某个训练点完全重合时除零。

加权 KNN 对 K 的选择不那么敏感，因为远邻居无论怎样贡献都很少。

### 2.5 维度灾难：KNN 的天敌

KNN 的性能在高维下退化。这不是模糊的担忧，而是数学事实。三个表现：

**问题 1：距离趋同。** 随着维度增加，最大距离与最小距离之比趋于 1——所有点变得与查询点同样“远”。

~~~text
d 维空间中，对随机均匀分布的点：

d=2：    max_dist / min_dist ＝ 波动很大
d=100：  max_dist / min_dist ~ 1.01
d=1000： max_dist / min_dist ~ 1.001

当所有距离几乎相等时，“最近”就失去了意义。
~~~

（原课示意块的中译；数值为原文参考值：d=100 时约 1.01，d=1000 时约 1.001。）

**问题 2：体积爆炸。** 要按数据的一个固定比例圈住 K 个邻居，你必须把搜索半径扩大到覆盖特征空间大得多的一块；高维中的“邻域”囊括了空间的大部分。

**问题 3：角落主导。** 在 d 维的单位超立方体中，大部分体积集中在角落而不是中心；内切于立方体的球所占的体积比例随 d 增大趋于零。

实践后果（原课）：KNN 在大约 20–50 个特征以内表现良好。超出这个范围，要么先降维（PCA、UMAP、t-SNE）再上 KNN，要么改用能利用数据内在低维结构的树形搜索结构。

### 2.6 KD 树：快的近邻搜索

暴力 KNN 要计算查询点到每个训练点的距离，单次查询 $O(n\cdot d)$；对大数据集来说这太慢了。

KD 树沿特征轴递归地切分空间：每一层沿一个维度、在该维取中位数（median）处切一刀。

```mermaid
flowchart TD
    R["按 x1 在 5.0 处切分"] -->|"x1 ≤ 5.0"| L["按 x2 在 3.0 处切分"]
    R -->|"x1 ＞ 5.0"| RR["按 x2 在 7.0 处切分"]
    L -->|"x2 ≤ 3.0"| LL["叶子：3 个点"]
    L -->|"x2 ＞ 3.0"| LR["叶子：4 个点"]
    RR -->|"x2 ≤ 7.0"| RL["叶子：2 个点"]
    RR -->|"x2 ＞ 7.0"| RRR["叶子：5 个点"]
    classDef splitFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef leafFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class R,L,RR splitFill
    class LL,LR,RL,RRR leafFill
```

（对应原文 mermaid 图翻译重画：蓝色＝内部切分节点，绿色＝叶子。）读图说明：第一层按 x1＝5.0 把全体数据一分为二，两支再各自按 x2 继续切，直到每个叶子只剩几个点；查询时不必碰所有叶子。

找最近邻时：先下到包含查询点的叶子，再回溯——只检查那些可能装着更近点的相邻分区（“对面分支有没有可能更近”），多数分支可以剪掉。平均查询时间在低维是 $O(\log n)$；但在高维（d>20）KD 树退化到 $O(n)$，因为回溯能剪掉的分支越来越少。

### 2.7 球树与近似最近邻

球树把数据切分成嵌套的超球面而不是轴对齐的盒子：每个节点定义一个球（球心＋半径），装下该子树的全部点。

相对 KD 树的优点（原课）：

- 在中等维度（约 50 维以内）表现更好
- 能处理非轴对齐的结构
- 更紧的包围体意味着搜索时能剪掉更多分支

KD 树与球树都是精确算法。真正的超大规模检索（百万级点、数百维）改用近似最近邻方法（HNSW、IVF、乘积量化）——这些在第一阶段第 14 课展开。

### 2.8 惰性学习 vs 急切学习

KNN 是惰性学习器：训练时不做任何工作，全部工作都在预测时做。多数其他算法（线性回归、SVM、神经网络）是急切学习器：训练时做重计算、构建一个紧凑的模型，之后预测很快。

| 维度 | 惰性（KNN） | 急切（SVM、神经网络） |
|---|---|---|
| 训练时间 | $O(1)$，只存数据 | $O(n\times\text{epochs})$ |
| 预测时间 | 每次查询 $O(n\cdot d)$ | $O(d)$ 或 $O(\text{参数量})$ |
| 预测时内存 | 存整个训练集 | 只存模型参数 |
| 新数据 | 加点即用 | 要重训 |
| 决策边界 | 隐式，查询时现算 | 显式，训练后固定 |

惰性学习在以下情形理想（原课）：

- 数据集频繁变化（无需重训就能增删点）
- 只需要对极少的查询做预测
- 想要零训练时间
- 数据集小到暴力搜索也够快

### 2.9 KNN 回归

不是多数投票，KNN 回归对 K 个邻居的目标值取平均（原文公式，仅译注）：

$$\begin{aligned}
& \text{prediction} = \frac{1}{K} \sum_{i \in K \text{ 个最近邻}} y_i \\[6pt]
& \text{或用距离加权：} \\
& \text{prediction} = \frac{\sum_i w_i y_i}{\sum_i w_i} \quad \text{其中 } w_i = \frac{1}{\text{distance}_i + \epsilon}
\end{aligned}$$

公式解读：第一行是简单平均——K 个最近邻居的目标值一视同仁；第二行换成加权平均，每个邻居先按 1/(距离＋ε) 称重，近的邻居把预测拉向自己。“不能外推”的根源就在公式里：预测永远是邻居取值的（加权）平均，而平均不可能超出被平均数的最小值与最大值。

KNN 回归产生分段常数的预测（加权时分段平滑），且**不能外推** 到训练数据的取值范围之外：如果训练目标都在 0～100 之间，KNN 永远不会预测出 200——预测值总落在邻居取值范围内（核对：平均不超出被平均的数的最小最大值）。

原文此处配有名为 knn-smoothness 的插图（本笔记未收录原图）。

### 2.10 用一个小例子把概念串起来（补充）

用 0.3 节的 A(0)、B(1)、C(4)：q=0.9 的三个距离是 0.9、0.1、3.1。K=1 判类 0（跟 B 走）；K=3 投票 2:1 仍是类 0，但 C 的一票已把边界拉宽——这就是“K 越大越平滑”。回归 K=2：不加权 2，加权 2.8（近邻 B 权重 10 倍于 A）。再把 C 挪到 4→400：L2 距离变 399.1，但“谁最近”不变；可若把 A 的第一个坐标改成另一个取值 0～1000 的特征，L2 立刻被它主导——这提示标准化不是可选项。最后把点放到 100 维：随机均匀采样时各点到 q 的距离几乎一样（2.5 的趋同现象），K=1 的选择近乎随机。

## 三、操作前准备

Build It 用 Python 标准库（math）；Use It 需要 scikit-learn，FAISS 示例需另装 faiss-cpu：

~~~bash
python -m pip install scikit-learn
python -m pip install faiss-cpu  # 仅 Use It 的 FAISS 示例需要
~~~

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 4 个分段；第 2 步的 `KNN` 类不完整（缺 `_predict_one`），第 3 步的 `KDTree` 只给骨架，完整实现原课指向仓库 `code/knn.py`。缺的部分在第五节补齐。

### 4.1 第 1 步：距离函数

原文导语：“实现 L1、L2、余弦与 Minkowski 距离。它们与第一阶段第 14 课直接相连。”四个纯函数。注意余弦距离在任一向量为零时返回 1.0（约定值）；Minkowski 对 p=∞ 特判为最大坐标差。

~~~python
# 本块中文说明：L1、L2、余弦、Minkowski 四个距离函数。
import math

def l2_distance(a, b):
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))

def l1_distance(a, b):
    return sum(abs(ai - bi) for ai, bi in zip(a, b))

def cosine_distance(a, b):
    dot_val = sum(ai * bi for ai, bi in zip(a, b))
    norm_a = math.sqrt(sum(ai ** 2 for ai in a))
    norm_b = math.sqrt(sum(bi ** 2 for bi in b))
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - dot_val / (norm_a * norm_b)

def minkowski_distance(a, b, p=2):
    if p == float('inf'):
        return max(abs(ai - bi) for ai, bi in zip(a, b))
    return sum(abs(ai - bi) ** p for ai, bi in zip(a, b)) ** (1 / p)
~~~

### 4.2 第 2 步：KNN 分类器与回归器（类框架）

原文导语：“构建完整的 KNN：可配置的 K、距离度量与可选的距离加权。”`fit` 只是把数据存进属性——这就是“惰性”。`predict` 对每个查询点调 `_predict_one`（原文未给出其实现，见第五节补充）。`distance_fn` 和 `weighted`、`task` 都是构造参数，一套类同时覆盖分类与回归。

~~~python
# 本块中文说明：KNN 类框架（fit 存数据，predict 逐点预测）。
class KNN:
    def __init__(self, k=5, distance_fn=l2_distance, weighted=False,
                 task="classification"):
        self.k = k
        self.distance_fn = distance_fn
        self.weighted = weighted
        self.task = task
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        return [self._predict_one(x) for x in X]
~~~

### 4.3 第 3 步：KD 树（骨架）

原文导语：“从零构建一棵 KD 树，递归地在每个维度的中位数处切分。”原课只给出结构骨架（省略号处为未展示的实现），说明思路：按当前深度轮换轴、在 median 处切分；查询先下到叶子、再回溯检查兄弟分支。完整实现（含全部辅助方法与演示）见仓库 `code/knn.py`，本课程页面未展示；`code/knn.ts` 是相同函数与演示的 TypeScript 移植版，用 `npx tsx code/knn.ts` 运行。

~~~python
# 本块中文说明：原课给出的 KD 树骨架（省略号为未展示的实现）。
class KDTree:
    def __init__(self, X, indices=None, depth=0):
        # Recursively partition the data
        self.axis = depth % len(X[0])
        # Split on median of the current axis
        ...

    def query(self, point, k=1):
        # Traverse to leaf, then backtrack
        ...
~~~

### 4.4 第 4 步：特征标准化

原文导语：“KNN 需要特征缩放，因为距离对特征量级敏感：一个 0～1000 范围的特征会压过 0～1 范围的特征。”对每列减均值、除标准差；标准差下限 1e-10 防除零（零方差列全部映射为 0 附近的值）。注意本函数统计量在整份数据上算，严格流程应在训练集上拟合（见第七节）。

~~~python
# 本块中文说明：按列标准化（均值 0、标准差 1）。
def standardize(X):
    n = len(X)
    d = len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    stds = [
        max(1e-10, (sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n) ** 0.5)
        for j in range(d)
    ]
    return [[((X[i][j] - means[j]) / stds[j]) for j in range(d)] for i in range(n)], means, stds
~~~

## 五、把代码运行起来：补充入口与检查

（补充）原文缺 `KNN._predict_one` 与 KD 树完整实现。以下补齐 `_predict_one`——分类多数投票（可选加权），回归（加权）平均；K 超过样本数时取全部：

~~~python
# 本块中文说明：补充原文缺失的 _predict_one 实现。
def _predict_one(self, x):
    dists = [(self.distance_fn(x, xi), yi)
             for xi, yi in zip(self.X_train, self.y_train)]
    dists.sort(key=lambda t: t[0])
    neighbors = dists[:min(self.k, len(dists))]
    if self.task == "regression":
        if self.weighted:
            total_w = sum(1.0 / (d + 1e-9) for d, _ in neighbors)
            return sum((1.0 / (d + 1e-9)) * yv for d, yv in neighbors) / total_w
        return sum(yv for _, yv in neighbors) / len(neighbors)
    if self.weighted:
        votes = {}
        for d, yv in neighbors:
            votes[yv] = votes.get(yv, 0.0) + 1.0 / (d + 1e-9)
    else:
        votes = {}
        for _, yv in neighbors:
            votes[yv] = votes.get(yv, 0) + 1
    return max(votes.items(), key=lambda t: t[1])[0]

KNN._predict_one = _predict_one
~~~

（补充）KD 树给出一个可运行的最小实现（每层轮换轴、中位数切分、回溯剪枝），与原课 `code/knn.py` 的完整版相比是简化版：

~~~python
# 本块中文说明：补充的最小可运行 KD 树（简化版）。
class SimpleKDTree:
    def __init__(self, points, indices=None, depth=0):
        self.points = points
        if indices is None:
            indices = list(range(len(points)))
        self.axis = depth % len(points[0])
        indices.sort(key=lambda i: points[i][self.axis])
        m = len(indices) // 2
        self.idx = indices[m]                     # 本节点的样本下标
        self.left = SimpleKDTree(points, indices[:m], depth + 1) if m > 0 else None
        self.right = SimpleKDTree(points, indices[m + 1:], depth + 1) if m + 1 < len(indices) else None

    def query(self, q, k=1):
        best = []                                 # [(距离, 样本下标)]，保持升序

        def visit(node):
            if node is None:
                return
            d = l2_distance(q, self.points[node.idx])
            best.append((d, node.idx))
            best.sort()
            del best[k:]
            diff = q[node.axis] - self.points[node.idx][node.axis]
            near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
            visit(near)
            if len(best) < k or abs(diff) < best[-1][0]:
                visit(far)                        # 对面才可能有更近的点

        visit(self)
        return best
~~~

补充的最小检查（全部可手算预期，对照 0.3 节）：

~~~python
# 本块中文说明：补充的手算断言入口。
X = [[0.0], [1.0], [4.0]]

knn_c = KNN(k=1, task="classification")
knn_c.fit(X, [0, 0, 1])
assert knn_c.predict([[0.9]]) == [0]            # 最近邻是 B(1)，类 0

knn_r = KNN(k=2, task="regression")
knn_r.fit(X, [1, 3, 10])
assert abs(knn_r.predict([[0.9]])[0] - 2.0) < 1e-12      # (3+1)/2

knn_w = KNN(k=2, task="regression", weighted=True)
knn_w.fit(X, [1, 3, 10])
assert abs(knn_w.predict([[0.9]])[0] - 2.8) < 0.01       # 权重 10 : 1.11

assert abs(l2_distance([1, 0], [0, 1]) - math.sqrt(2)) < 1e-12
assert l1_distance([1, 0], [0, 1]) == 2
assert abs(cosine_distance([1, 0], [0, 1]) - 1.0) < 1e-12
assert abs(cosine_distance([1, 1], [2, 2])) < 1e-12        # 同向 → 0
assert minkowski_distance([1, 2], [4, 6], p=float('inf')) == 4

tree = SimpleKDTree([[0.0], [1.0], [4.0], [9.0]])
best = tree.query([0.9], k=2)
assert best[0][1] == 1 and best[1][1] == 0       # 最近是 B，次近是 A
~~~

补充检查方法：对同一查询比较 KD 树与暴力排序的前 k 个是否一致（随机小数据上抽查多组）。

## 六、Use It：使用现成工具

配合 scikit-learn：

~~~python
# 本块中文说明：sklearn 的 KNN 管道（原文示例）。
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
])
clf.fit(X_train, y_train)
print(f"Accuracy: {clf.score(X_test, y_test):.4f}")
~~~

数据集足够大、维度足够低时，scikit-learn 会自动改用 KD 树或球树；高维数据则退回暴力搜索。你可以用 `algorithm` 参数控制这一行为。

大规模最近邻检索（百万级向量）请用 FAISS、Annoy 或向量数据库：

~~~python
# 本块中文说明：FAISS 亿级向量近邻检索（原文示例，需先安装）。
import faiss

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
distances, indices = index.search(query_vectors, k=5)
~~~

核对：两个示例的 `X_train, y_train, embeddings` 等变量原课未定义，运行需自备数据（原文边界，补充声明）。

## 七、失败模式、原文边界与工程注意

1. 不标准化就跑 KNN 是最常见事故：大数值特征独占距离，其余特征等于没参与（原课强调）。
2. 数据频繁变化时 KNN 的“免重训”是真优势，但预测成本 $O(n\cdot d)$ 会在数据增长后反噬；查询多、数据大时要上树结构或 ANN。
3. 高维下先降维再 KNN：原课“20–50 个特征以内好用”是经验区间，不是硬阈值；正确做法是用实验确认距离是否已趋同。
4. KD 树在 d>20 左右退化到接近暴力搜索；中高维考虑球树，更大规模上 ANN——精确性换速度是有代价的选择（补充）。
5. KNN 回归不能外推：目标范围外的值永远预测不出来（原文已指出）；趋势外推的任务应回归参数模型（[第02课](<02：线性回归——最小二乘、梯度下降与正规方程.md>)）。
6. 4.4 的 `standardize` 在全部数据上算均值方差：严格流程应只在训练集上拟合统计量，测试集只变换，否则测试信息泄漏（补充；与[第03课](<03：逻辑回归——sigmoid、交叉熵与决策边界.md>)Use It 的正确示范对比）。
7. 平票问题：偶数 K 的二分类可能 2:2 平票；本篇补充实现用 `max` 按先到先得打破平局，更稳的做法是加权或奇数 K（补充）。
8. 类别不平衡时多数投票偏向多数类：可考虑加权投票或重采样（补充，呼应[第03课](<03：逻辑回归——sigmoid、交叉熵与决策边界.md>)的不平衡讨论）。
9. 原文“K=√N 起步”“用奇数 K”是经验法则，不是理论最优；K 应由交叉验证选（补充）。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 未给出独立产出，本模板按本课要点整理（补充）：

~~~markdown
检查 KNN：说明特征是否标准化、标准化器是否只在训练集拟合；说明 K 与距离度量的选择依据（交叉验证或实验）；类别不平衡时报告精确率/召回率而不只准确率；高维数据说明是否降维、距离是否趋同（抽查最大/最小距离之比）；数据量大时说明用了暴力、树结构还是 ANN 及理由；所有未实际运行的数值标为参考。
~~~

## 九、Exercises：保留原课练习与验收方法

1. （自评难度：Easy）在二维三分类数据集上实现 KNN 分类。画出 $K=1$、$K=5$、$K=15$ 和 $K=N$ 的决策边界，观察从过拟合到欠拟合的过渡。验收标准：能展示从锯齿状过拟合到平坦欠拟合的过渡，并解释各图差异。
2. （自评难度：Medium）在 2、5、10、50、100、500 维各生成 1000 个随机点，对每个维度计算两两距离的最大值与最小值之比，画出比值随维度变化的图，把维度灾难可视化。验收标准：比值随维度上升趋近 1，与 2.5 节的趋同现象一致。
3. （自评难度：Medium）在文本分类问题（用 TF-IDF 向量）上比较 L1、L2 与余弦距离的 KNN：哪个度量准确率最高？为什么余弦倾向在文本上获胜？验收标准：能报告三者的验证集准确率并解释余弦为何倾向占优（方向携带语义、长度是噪声）。
4. （自评难度：Hard）实现一棵 KD 树，在 2D、10D、50D 下对 1k、10k、100k 点的数据集测量查询时间并与暴力搜索比较：到哪个维度 KD 树不再比暴力快？验收标准：能找到 KD 树失去优势的维度拐点，并解释剪枝失效的原因。
5. （自评难度：Hard）为 $y=\sin(x)+\text{noise}$ 构建加权 KNN 回归器，在 $K=3, 10, 30$ 上与不加权 KNN 比较，展示加权产生更平滑的预测（尤其在大 K 时）。验收标准：能展示加权在大 K 时预测更平滑（近邻主导），并说明为何（远邻居权重自动衰减）。

## 十、术语与完成标准

原课 Key Terms 表（12 个术语）的完整中译：

| 术语 | 实际含义 |
|---|---|
| K 近邻（KNN） | 找离查询最近的 K 个训练点来做预测的非参数算法 |
| 惰性学习（lazy learning） | 训练时不计算，全部工作推迟到预测时，KNN 是典型 |
| 急切学习（eager learning） | 训练时重计算以构建紧凑模型，多数 ML 算法都是 |
| 维度灾难 | 高维下距离趋同、邻域膨胀到覆盖大部分空间，KNN 失效 |
| KD 树 | 沿特征轴递归切分空间的二叉树，低维查询 O(log n) |
| 球树（ball tree） | 嵌套超球组成的树，在中等维度（约 50 维以内）优于 KD 树 |
| 加权 KNN（weighted KNN） | 邻居按距离的倒数加权，越近的邻居话语权越大 |
| 特征缩放（feature scaling） | 把特征归一到可比范围，KNN 这类基于距离的方法必需 |
| 多数投票（majority vote） | 数 K 个邻居里哪类最多就判哪类 |
| 暴力搜索（brute force） | 对每个训练点都算距离，单次查询 O(n·d)，精确但慢 |
| 近似最近邻（ANN） | HNSW、LSH、IVF 等算法，比精确搜索快得多地找到近似最近点 |
| Voronoi 图 | 空间划分：每个区域包含离某个训练点比其他点更近的所有点；K=1 的 KNN 产生 Voronoi 边界 |

完成检查：

- 能手算一个查询点的 K=1/3 分类与 K=2 加权回归（0.3 节算例）。
- 能写出 L1、L2、余弦公式并各举一个适用场景。
- 能解释维度灾难的三个表现及应对。
- 能说出惰性与急切学习在训练/预测成本上的差别。
- 能说明 KD 树为什么在高维失效。
- 能指出 KNN 回归不能外推的原因。

## 十一、验证范围与来源许可

原课 Build It 共 4 个分段，已逐字转录嵌入本篇（仅添加中文说明与注释，未改逻辑）。原文缺 `KNN._predict_one` 实现与 KD 树完整实现（原课指向仓库 `code/knn.py`，本篇未抓取该文件），已在第五节标注“原文缺 X，第五节补充”并给出补充实现（KD 树为声明的简化版）。原课未展示运行输出，本篇未虚构数值。写作完成后，正文 python 代码块逐一抽出为临时 .py 文件，用 `python -c "import ast; ast.parse(...)"` 做静态语法检查，结果见下。

本次验证记录（2026-11-04）：
- raw 文档 502 失败后改用课程页 URL 成功获取原文，以原文为准整理。
- 正文 9 个 python 代码块全部通过 `ast.parse` 静态语法检查（含第五节补充实现）；第五节“可手算预期”断言（KNN 分类/加权回归、四个距离、补充 KD 树查询）另在临时脚本中实际执行复核通过；sklearn/FAISS 的 Use It 示例未执行。
- 未做：真实数据实验、FAISS 安装与运行、与 sklearn 的数值比对、`code/knn.py` 的核对。

2026-12-25 重写记录：按『原文完整翻译＋补充』的新标准重写本篇。原文内容补齐为逐句翻译的：Learning Objectives（一节末）、The Problem 全部四段（含“存下整个训练集、预测时才算距离”与“向量数据库/RAG/推荐系统是同一个算法、只是规模与数据结构不同”两句）、2.1 的五步编号流程与“没有拟合、没有梯度下降、没有轮数”、2.2 的“K 控制偏差与方差的权衡”导语、2.3 的四种距离完整公式（原文 LaTeX 展示式）与按数据类型选度量的五列表、2.4 的加权公式与“ε 防除零”“对 K 不敏感”两句、2.5 的导语与三个问题的完整表述及距离趋同示意块（~~~text 中译）、2.6 的导语与查询/回溯/复杂度各句、2.7 的球树定义与三条优点及 ANN 句、2.8 的导语与适用情形四条、2.9 的回归公式与“永远不会预测出 200”句及 knn-smoothness 插图提及、四节四个步骤的原文导语（含第 3 步的 `code/knn.ts` 与 `npx tsx code/knn.ts` 说明）、六节 Use It 的 `algorithm` 参数句与“FAISS、Annoy 或向量数据库”句、九节练习的完整翻译。原文三张 mermaid 图（KNN 流程图、K=1/15/N 三态对比图、KD 树切分图）翻译并插入对应小节，均配三色 classDef、规范格式的边标签与读图说明；原文三图均无跨子图虚线，未做实线化改动。公式按『直接粘贴原文 LaTeX、仅翻译注释文字、每个公式后附一段公式解读』的标准处理——2.3 的 L2、L1、余弦、Minkowski 四处与 2.4 加权、2.9 回归两处，共 6 处，公式结构保持原文原样。既有补充全部保留：零节、2.1 的文字版流程图、2.10 串联小例、三节准备、五节补齐实现与手算断言、七节九条、八节模板、九节验收标准、十节完成检查；小节编号 2.1～2.10 与原文 Concept 小节顺序一致（重写前已一致，全部交叉引用核查后无需变更）。两处勘误：十节 Key Terms 计数 14→12（原课实为 12 个术语）；九节练习难度标签“原课 Easy/Medium/Hard”改为“（自评难度：…）”（原课未标注难度）。代码块未改动；本次未做代码运行验证，历史验证记录（2026-11-04）保持原样。

原文 Further Reading 部分的中译：

- [Cover & Hart: Nearest Neighbor Pattern Classification (1967)](https://ieeexplore.ieee.org/document/1053964)——KNN 的奠基论文，证明其错误率至多是贝叶斯最优的两倍。
- [Friedman, Bentley, Finkel: An Algorithm for Finding Best Matches in Logarithmic Expected Time (1977)](https://dl.acm.org/doi/10.1145/355744.355745)——KD 树的原始论文。
- [Beyer et al.: When Is “Nearest Neighbor” Meaningful? (1999)](https://link.springer.com/chapter/10.1007/3-540-49257-7_15)——对最近邻意义下维度灾难的形式化分析。
- [scikit-learn Nearest Neighbors documentation](https://scikit-learn.org/stable/modules/neighbors.html)——带算法选择指引的实用指南。
- [FAISS: A Library for Efficient Similarity Search](https://github.com/facebookresearch/faiss)——Meta 的十亿级近似最近邻检索库。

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
