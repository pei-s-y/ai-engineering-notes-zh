# 14：信息检索——BM25、稠密向量、RRF与重排

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。
> 2026-11-06 增补「零、初学者先读」与正文概念补充（BM25三因子拆解、bi/cross编码器对照、RRF与指标白话）；当日与原课网页版核对。零节手算例（BM25、余弦、RRF）已用本机Python标准库复核。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/05-nlp-foundations-to-advanced/14-information-retrieval-search) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/14-information-retrieval-search/docs/en.md)。原题：Information Retrieval and Search。原课原文一句话导语：“BM25 精确但脆弱。稠密检索撒网很宽，却会漏掉关键词。混合检索是 2026 年的默认做法，其余都是调参。”原文元信息：类型 Build；语言 Python；前置第五阶段第 02 课（词袋 + TF-IDF）、第五阶段第 04 课（GloVe、FastText、子词）；时长约 75 分钟。

## 零、初学者先读：RAG 的地基——把“找证据”拆成一条流水线

> 2026-11-06 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。[第13课](<13：问答系统——抽取式、检索增强与拒答评估.md>)把“检索+阅读”合在问答流程里讲，本课单独把“检索”那一半拆开吃透；后续[第22课](<22：现代Embedding——稠密、稀疏、多向量与降维评估.md>)与[第23课](<23：RAG切块——固定、递归、语义、父子与上下文增强.md>)都回指这里。

### 0.1 先理解这一课在做什么

用户问“欺骗他人获取财物触犯哪条法律”，正确答案是“第420条 IPC”——两句话没有任何词面重叠，关键词检索抓瞎。反过来，用户搜错误码“ERR_CONN_0x2F”，一个字符都不能差，语义检索反而可能输。**词面相同和语义相近是两种不同的线索**，本课把四件工具接成流水线让它们互相补台：

| 环节 | 工具 | 擅长 | 抓不住 |
|---|---|---|---|
| 第一棒 | BM25（稀疏检索） | 错误码、法条编号、人名等精确匹配 | 换个说法就失效 |
| 第二棒 | 稠密检索（bi-encoder） | 同义改写、语义相近 | 差一个字母的编号可能漏 |
| 接力 | RRF 融合 | 不校准直接合并两份排名 | 两路都没找到的救不回 |
| 裁判 | cross-encoder 重排 | 细粒度相关性最准 | 慢，只能用在小候选池上 |

类比：BM25 像图书馆的卡片目录——书名对得上才找得到；稠密检索像懂意思的管理员——你说“讲猫打盹的书”，他能领你去《小憩的宠物》；RRF 把两位管理员各自开的清单合成一张；重排是最后请资深馆员把三十本候选快速翻一遍，只留最好的五本。这条流水线就是 RAG 系统的地基：阅读器再聪明，证据没捞回来也答不上来。

### 0.2 本课术语先翻成白话

- 检索（retrieval）=给定查询，从文档堆里找出最相关的一小撮
- 稀疏表示（sparse）=向量里绝大多数位置是0；BM25背后就是“数词”的稀疏统计
- 稠密检索（dense retrieval）=把查询和文档都编码成稠密向量再比相似度
- BM25=Okapi BM25，打分=IDF×词频饱和×长度校正三因子
- 词频饱和（term-frequency saturation）=词重复出现的收益递减：出现10次得不了出现1次的10倍分
- IDF（inverse document frequency）=越稀有的词越值钱
- bi-encoder=查询和文档**各自**编码成向量再比相似度；文档向量可离线预存
- cross-encoder=把(查询,文档)**拼在一起**送进模型打一个相关分；准但慢
- RRF（reciprocal rank fusion）=按名次倒数融合多份排名
- 重排（rerank）=对候选池用更准但更慢的模型重新打分
- Recall@k=前k个结果里含相关文档的查询比例
- MRR（mean reciprocal rank）=首个相关文档排得越靠前分越高
- nDCG=考虑“相关程度分级”的排名指标
- 候选池（pool）与重排池=先粗筛一批候选，再在其中精排，两个数量词

### 0.3 用小数字走一遍

**BM25：一个查询词×两篇文档。** 语料只有两篇：D0=`cat cat cat dog`、D1=`cat dog dog dog`（各4词，所以平均长度 avg_dl=4；k1=1.5、b=0.75 用原课默认值）。查询=`cat`。

第一步算 IDF：cat 在两篇都出现，df=2、N=2，IDF(cat)=ln(1+(2−2+0.5)/(2+0.5))=ln(1.2)≈0.182。

第二步逐篇算词频项。两篇长度正好等于平均值，长度校正因子化简为1，分母就是 f+k1：

~~~text
D0（cat 出现3次）：  3×(1.5+1)/(3+1.5) = 7.5/4.5 ≈ 1.667 → 0.182×1.667 ≈ 0.304
D1（cat 出现1次）：  1×(1.5+1)/(1+1.5) = 2.5/2.5 = 1.000 → 0.182×1.000 ≈ 0.182
~~~

D0 胜出——但注意：cat 出现次数是3倍，词频项只有约1.67倍。这就是**词频饱和**。把 f 从1一路加大（长度因子=1时）：

~~~text
f=1 → 1.00    f=2 → 1.43    f=3 → 1.67    f=10 → 2.17    f→∞ → 2.5（=k1+1，天花板）
~~~

十倍的出现次数只换来约2.2倍得分，收益迅速递减；不管堆多少次，这一项永远到不了2.5。没有饱和的话，垃圾文档把关键词抄一百遍就能霸榜。两个旋钮顺带手算：**长度校正**——若把 D0 拉长到8词（cat 仍3次，avg_dl 仍4），分母变 3+1.5×(1−0.75+0.75×8/4)=5.625，词频项从1.667掉到约1.333：长文档被压价，防止“什么都装”的大杂烩靠堆词取胜。**IDF**——若语料扩到3篇、fish 只在其中1篇出现，IDF(fish)=ln(1+2.5/1.5)≈0.981；3篇都有的词只有 ln(1+0.5/3.5)≈0.134，稀有词贵约7倍。

**余弦相似度：稠密检索那一棒。** 设查询向量 q=[0.8, 0.6]（单位向量），两篇文档 d1=[0.6, 0.8]、d2=[−0.8, 0.6]（也都是单位向量）：

~~~text
cos(q, d1) = (0.8×0.6 + 0.6×0.8)/(1×1) = 0.96    → 方向很近
cos(q, d2) = (0.8×(−0.8) + 0.6×0.6)/(1×1) = −0.28  → 基本背向
~~~

向量都归一化后点积=余弦——这正是正文 build_dense_index 里 normalize_embeddings=True 的原因。稠密检索的关键本事：查询“小猫打盹”与文档“年幼的猫在睡觉”**一个词都不重叠**，BM25 给0分，余弦却能给出高分。

**RRF 一分钟版：** 两份排名[文档0,文档1]与[文档1,文档2]、k=60 时，文档1得 1/62+1/61≈0.0325，超过只出现一次的文档0或2——只用名次、不碰原始分数尺度。完整推导见第二节2.7。

以上是用于理解的算例，不是新增的检索或性能实测。读下面的公式时，把每个符号先对应回这里的对象。

### 0.4 怎样连接到正文代码

四个 Build It 分段正好对应流水线四棒，按顺序读：BM25 类（tokenize 切词→__init__ 统计 df 与 avg_dl→idf→score 逐词累加→rank 暴力扫描排序，0.3 的手算就是 score 的逐步展开）；build_dense_index + dense_search（编码、归一化、点积，与0.3的余弦手算同型）；reciprocal_rank_fusion（0.3 的 RRF 就是它跑两份排名）；hybrid_search + CrossEncoder（注意 pool_size=30 与 top_k=5 的分工——粗筛池大小和最终答案数是两个量）。第五节的标准库入口不装任何模型就能先跑 BM25 和 RRF。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么 cat 出现10次的文档，BM25 得分不到出现1次文档的3倍？

**参考答案：** 词频饱和：分子含 f、分母也含 f，该项随 f 递增但上限是 k1+1=2.5；f=10 时约2.17、f=1 时为1.0。设计目的就是让堆关键词的收益递减。

**问题2：** RRF 为什么用名次而不用原始分数相加？

**参考答案：** BM25 分数与余弦相似度是两套互不可比的尺度（一个可以远大于1、一个在[−1,1]之间），直接相加等于拿米和厘米直接做加法；RRF 只取排名位置，天然免校准。代价是丢掉了分差大小信息。

**问题3：** 正确文档在 BM25 和稠密两路的前30名都没出现，重排器能救回来吗？

**参考答案：** 不能。重排只对已进候选池的文档重新打分；两路都没召回的证据，任何重排都无米下锅，应先解决召回（换编码器、改切块、加第三路检索）。

能解释这个小例后，继续阅读下文“核心概念与推导”。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

用户输入“如果有人撒谎来骗钱，会怎么样？”，期待找到真正管这件事的法条：“印度刑法典（IPC）第 420 条”。关键词检索会完全漏掉它（没有共享词汇）。语义检索如果其嵌入不是在法律文本上训练的，也会漏掉它。真正的搜索必须同时处理这两种情况。

信息检索（Information Retrieval，IR）是每一个 RAG 系统、每一个搜索框、每一个文档站的模糊查找之下的那套流水线。2026 年在生产环境里有效的架构不是单一方法。它是一条互补方法的链，每一种方法接住前一种方法的失败。

本课把每一块都搭起来，并点名每一块接住的是哪类失败。

（补充，既有概括保留）

词面相同和语义相近是两种不同线索。本课将BM25、独立向量编码、排名融合、交叉编码重排接成候选流水线。原文法律条文例子仅是检索文本示意，不应当作现行法律说明。

## 二、核心概念与推导

（原文插图：`retrieval.svg`——混合检索：BM25 + 稠密 + RRF + cross-encoder 重排。）

原文导语：四层。按需要挑选。

### 2.1 稀疏检索（BM25）

原文导语：**稀疏检索（BM25）。** 快，在精确匹配上精确，在语义上很差。跑在倒排索引上。在数百万篇文档上每次查询不到 10 毫秒（原课参考）。能把法条引用、产品编码、错误消息、命名实体找对。

$$\text{IDF}(t) = \log\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)$$

$$\text{score}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t,d)\,(k_1 + 1)}{f(t,d) + k_1\left(1 - b + b\,\frac{|d|}{\text{avg\_dl}}\right)}$$

公式解读：原课在 Build It 第 1 步的代码里给出了这两个式子，原课这一节本身只作文字描述。第一式是代码中 `idf(term)` 的写法：$N$ 是文档总数（代码里的 `n_docs`），$n_t$ 是包含词 $t$ 的文档数（代码里的文档频数 `df`），加 $0.5$ 的平滑避免除零并压低极端值。第二式对查询 $q$ 中每个词 $t$ 求和：$f(t,d)$ 是词 $t$ 在文档 $d$ 中的出现次数；$k_1$（默认 1.5）控制词频饱和——越高越看重复次数；$b$（默认 0.75）控制长度归一化——0 忽略文档长度、1 完全归一化；$|d|$ 是文档长度，$\text{avg\_dl}$ 是平均文档长度。代码中 $f(t,d)=0$ 的词直接跳过，所以查询里文档没出现的词不贡献分数。原文说这两个默认值是 Robertson 在原论文中的推荐，很少需要调。

（补充，既有概括保留）

BM25为query中每项累加IDF×词频饱和×长度校正。k1调重复次数饱和速度；b调文档长度影响。本代码IDF=ln(1+(N−df+0.5)/(df+0.5))。与上一课TF-IDF公式不同，不可直接混数值。

（补充，既有内容保留）

（补充 2026-11-06）把“IDF×词频饱和×长度校正”三个因子各自翻译成一句话：**IDF**回答“这个词稀有吗”（稀有=贵，0.3 里有0.981对0.134的对比）；**词频饱和**回答“文档里出现了几次”（收益递减，上限k1+1，0.3 有饱和表）；**长度校正**回答“这篇是不是靠篇幅堆出来的”（长文档压价）。三者相乘再对查询里的每个词求和，就是score。与[第02课](<02：词袋模型、TF-IDF与文本表示.md>)的TF-IDF对照，差别主要在后两个因子：TF-IDF的TF随次数线性增长，也没有显式的文档长度分母；BM25的k1=1.5、b=0.75是Robertson原论文的推荐值，实践中很少需要调。

（补充，既有内容保留）

（补充 2026-11-06）一张“什么查询谁赢”的对照表：

| 查询类型 | BM25 | 稠密 | 原因 |
|---|---|---|---|
| 错误码、法条编号、产品SKU | 赢 | 可能漏 | 精确串，差一个字符就变义 |
| 同义改写（“骗钱”vs“欺诈获取财物”） | 漏 | 赢 | 零词面重叠、语义相同 |
| 换拼写、大小写、单复数 | 脆 | 稳 | tokenize后精确匹配失败 |
| 预训练语料没覆盖的领域黑话 | 稳 | 可能弱 | 编码器没学过该领域 |

### 2.2 稠密检索（Dense）

原文导语：**稠密检索（Dense retrieval）。** 把查询和文档编码成向量。做最近邻搜索。能捕捉同义改写和语义相似度。会漏掉只差一个字符的精确关键词匹配。用 FAISS 或向量数据库时每次查询 50–200 毫秒（原课参考）。

$$\cos(q, d) = \frac{q \cdot d}{\|q\|\,\|d\|}$$

公式解读：$q$ 和 $d$ 分别是查询向量与文档向量，$q\cdot d$ 是点积，$\|q\|$、$\|d\|$ 是各自的 L2 范数；除以范数乘积就把相似度归一到余弦，只看方向不看长度。原课在 Build It 第 2 步说明“对嵌入做 L2 归一化，这样点积就等于余弦相似度”：当 $\|q\|=\|d\|=1$ 时上式分母为 1，点积直接等于余弦，所以代码里用 `embeddings @ q_emb.T` 做矩阵乘法即可排序（0.3 节有手算例）。原课没有在这个位置写出公式，此式与第 1 步的 BM25 公式同属从原课步骤说明与代码转写的关键式。

（补充，既有内容保留）

bi-encoder独立编码文档，可离线预存；cross-encoder把(query,doc)放一起打相关分，适合较小候选池。原课dense_search是全矩阵点积，不是FAISS近似索引。

### 2.3 融合（RRF）

原文导语：**融合（Fusion）。** 把稀疏和稠密两份排名列表合并。倒数排名融合（Reciprocal Rank Fusion，RRF）是省事的默认做法，因为它忽略原始分数（这些分数处于不同尺度），只使用排名位置。当你知道某个信号在你的领域占主导时，加权融合也是一种选择。

$$\text{RRF}(d) = \sum_{r} \frac{1}{k + \operatorname{rank}_r(d)}$$

公式解读：这就是原课 Key Terms 表里写的“通过累加 `1/(k + rank)` 合并两份排名”。对每个候选文档 $d$，在每一份排名列表 $r$ 中找到它的名次 $\operatorname{rank}_r(d)$，把 $1/(k+\text{名次})$ 加起来；原课代码用 `enumerate` 从 0 枚举，所以分母写成 `k + rank + 1`，即名次从 1 开始。常数 $k=60$ 来自 RRF 原论文：$k$ 越大，不同名次之间的贡献差被抹得越平；$k$ 越小，头部名次越占主导；60 是论文发表的默认值，很少需要调。因为只用名次、不碰 BM25 与余弦各自的原始分数量纲，所以免校准。

（补充，既有内容保留）

RRF忽略原分数尺度：
$$score(d)=\sum_{\text{list }l}\frac1{k+rank_l(d)}$$
源代码rank从0枚举，故分母用k+rank+1。k=60是平滑常数，不是检索条数。融合不能召回两个列表都没找到的证据。

（补充，既有内容保留）

（补充 2026-11-06）k=60的直觉：名次第1贡献1/61、第2贡献1/62……相邻名次的差距本来就小；k越大，各名次贡献越被抹平，头部名次的优势越弱；k越小越奖励霸榜。60是RRF原论文（Cormack et al., 2009）的经验默认值。另一个易错点：融合对象是**名次列表**，同一文档在一份列表里只应出现一次，重复出现会把1/(k+rank)重复累加。

### 2.4 交叉编码器重排（Cross-encoder rerank）

原文导语：**交叉编码器重排（Cross-encoder rerank）。** 从融合结果里取前 30（top-30）。跑一个交叉编码器（把查询 + 文档放在一起，给每一对打分）。保留前 5（top-5）。交叉编码器逐对处理比双编码器慢，但准确得多。只对 top-30 运行，就把成本摊薄了。

（补充，既有内容保留）

（补充 2026-11-06）两种编码器用招聘类比最直观：bi-encoder像**简历入库**——每份简历（文档）提前独立打好标签存进柜子，来了岗位（查询）也独立打标签，再按标签匹配；快、能撑百万文档，但打标签的两头从没见过对方，细粒度匹配会漏。cross-encoder像**面试**——把岗位需求和简历放在一起逐条对照打分，准得多，但每对都耗时，只请得起前30名面试。这就是“召回靠bi、精排靠cross”的分工：贵的方法只花在小池子上。hybrid_search里 pool_size=30、top_k=5 正是这个预算分配。

### 2.5 三路检索与两路取舍

原文导语：三路检索（BM25 + 稠密 + 学习型稀疏检索，如 SPLADE）在 2026 年的基准上优于两路，但需要为学习型稀疏索引搭建基础设施。对大多数团队来说，两路加交叉编码器重排是最佳平衡点。

（原文插图 `gx-hybrid-retrieval`：BM25 稀疏列表与稠密列表经 RRF 融合成一份排名，再由 cross-encoder 重排。）

### 2.6 评估指标与排错（补充）

（补充，既有内容保留）

单相关文档时query命中率@k与常见Recall@k一致；多相关文档时真正Recall应按找回相关数/总相关数计算。MRR只看首个相关位置，nDCG考虑分级相关性。

（补充，既有内容保留）

（补充 2026-11-06）三个指标的白话版：**Recall@k**——“该找到的在前k里找到了吗”，是RAG里检索器的第一指标，阅读器救不回没召回的证据（[第13课](<13：问答系统——抽取式、检索增强与拒答评估.md>)的拒答评估接的正是这里）；**MRR**——第一个相关结果排第几，排第3得1/3、没找到得0，对所有查询取平均；**nDCG@k**——相关也分三六九等时用，“完全命中”比“沾边”权重高，还按位置打折。评估前先建gold（哪些文档对哪些查询相关）——没有gold的检索评估只是自我感觉良好。

（补充，既有内容保留）

（补充 2026-11-06）排错小技巧（原课 Debugging 建议）：对失败查询，把 BM25 和稠密两份排名并排 diff。一路找到、另一路没找到，说明是词表失配（补另一路）或语义歧义（换更好的编码器或加重排）。

### 2.7 用一个小例子把概念串起来（补充）

（补充，既有内容保留）

两份排名分别[文档0,文档1]、[文档1,文档2]，k=60时文档1得1/62+1/61≈0.03252，超过只出现一次的0或2。RRF用名次不混分数尺度，但也丢掉了原分差大小。如果正确文档两路都没出现，任何重排都救不回来，应先提高候选召回。

## 三、操作前准备

原文 Build It 直接进入第 1 步，没有额外的前置说明；以下保留旧笔记的准备事项。

BM25和RRF只需标准库。dense/rerank需要：
~~~bash
python -m pip install sentence-transformers numpy
~~~
会下载bi-encoder和CrossEncoder；原文reranker在顶层初始化，执行那段定义就可能开始下载。只测BM25时不必运行外部模型片段。

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：从零实现 BM25（从零实现BM25）

原文导语：原文这一步在标题之后直接给出代码，没有代码前的说明文字。

~~~python
import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")


# 教学正则只匹配小写ASCII字母与数字，中文需另定规则。
def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        if not corpus:
            raise ValueError("corpus must not be empty")
        self.corpus = [tokenize(d) for d in corpus]
        self.k1 = k1
        self.b = b
        self.n_docs = len(self.corpus)
        self.avg_dl = sum(len(d) for d in self.corpus) / self.n_docs
        self.df = Counter()
        for doc in self.corpus:
            for term in set(doc):
                self.df[term] += 1

    # 本课BM25的IDF，不是上一课TF-IDF公式。
    def idf(self, term):
        n = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    # 逐词累加BM25，返回相关分数而非概率。
    def score(self, query, doc_idx):
        q_tokens = tokenize(query)
        doc = self.corpus[doc_idx]
        dl = len(doc)
        freq = Counter(doc)
        score = 0.0
        for term in q_tokens:
            f = freq.get(term, 0)
            if f == 0:
                continue
            numerator = f * (self.k1 + 1)
            denominator = f + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
            score += self.idf(term) * numerator / denominator
        return score

    # 暴力扫描所有文档，不能据此承诺百万文档低延迟。
    def rank(self, query, top_k=10):
        scored = [(self.score(query, i), i) for i in range(self.n_docs)]
        scored.sort(reverse=True)
        return scored[:top_k]
~~~

原文：有两个参数值得知道。`k1=1.5` 控制词频饱和；越高，词重复的权重越大。`b=0.75` 控制长度归一化；0 表示忽略文档长度，1 表示完全归一化。这些默认值来自 Robertson 在原论文中的推荐，很少需要调。

（补充，既有内容保留）

先按小写字母数字正则切分，统计长度和文档频数。score逐词计分，rank为每个文档重新计数排序，属于教学暴力扫描，不是倒排索引性能实现。query中的重复token会重复贡献。空corpus会显式报错；全空文档只得到无意义的并列零分。

### 4.2 第 2 步：用双编码器做稠密检索（独立编码的稠密检索）

原文导语：原文这一步在标题之后直接给出代码，没有代码前的说明文字。

~~~python
from sentence_transformers import SentenceTransformer
import numpy as np


def build_dense_index(corpus, model_id="sentence-transformers/all-MiniLM-L6-v2"):
    encoder = SentenceTransformer(model_id)
    embeddings = encoder.encode(corpus, normalize_embeddings=True)
    return encoder, embeddings


def dense_search(encoder, embeddings, query, top_k=10):
    q_emb = encoder.encode([query], normalize_embeddings=True)
    sims = (embeddings @ q_emb.T).flatten()
    order = np.argsort(-sims)[:top_k]
    return [(float(sims[i]), int(i)) for i in order]
~~~

原文：对嵌入做 L2 归一化，这样点积就等于余弦相似度。`all-MiniLM-L6-v2` 是 384 维、速度快，对大多数英文检索已经足够强。多语言任务用 `paraphrase-multilingual-MiniLM-L12-v2`。追求最高准确率，用 `bge-large-en-v1.5` 或 `e5-large-v2`。

（补充，既有内容保留）

建立(N,D)归一化向量表，query编码(1,D)后点积得到N个余弦。model_id必须匹配语言与任务；embedding模型变化后旧索引也要重建。这里返回(score,doc_idx)列表，后面RRF依赖同一文档编号。

### 4.3 第 3 步：倒数排名融合（RRF）（排名融合）

原文导语：原文这一步在标题之后直接给出代码，没有代码前的说明文字。

~~~python
# 分母用常数k+从1开始的名次，不混合原始分数。
def reciprocal_rank_fusion(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, (_, doc_idx) in enumerate(ranking):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(score, doc_idx) for doc_idx, score in fused]
~~~

原文：常数 `k=60` 来自 RRF 原论文。`k` 越高，不同名次之间的贡献差被抹得越平；`k` 越低，头部名次越占主导。60 是论文发表的默认值，很少需要调。

（补充，既有内容保留）

每条排名中同一文档应至多一次；遍历时只使用排名位置，不使用元组中的原始分数。不要把BM25分数与cosine直接相加，也别把RRF分数当概率。

### 4.4 第 4 步：混合检索 + 重排（重排融合候选）

原文导语：原文这一步在标题之后直接给出代码，没有代码前的说明文字。

~~~python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


# 融合候选后重排，无法找回两路都未召回的文档。
def hybrid_search(query, bm25, encoder, dense_embeddings, corpus, top_k=5, pool_size=30, reranker=reranker):
    sparse_ranking = bm25.rank(query, top_k=pool_size)
    dense_ranking = dense_search(encoder, dense_embeddings, query, top_k=pool_size)
    fused = reciprocal_rank_fusion([sparse_ranking, dense_ranking])[:pool_size]

    pairs = [(query, corpus[doc_idx]) for _, doc_idx in fused]
    scores = reranker.predict(pairs)
    reranked = sorted(zip(scores, [doc_idx for _, doc_idx in fused]), reverse=True)
    return reranked[:top_k]
~~~

原文：三个阶段组合在一起。BM25 找词面匹配。稠密检索找语义匹配。RRF 合并两份排名，不需要分数校准。交叉编码器用（查询，文档）成对重新给 top-30 打分，捕捉双编码器漏掉的细粒度相关性。保留 top-5。

（补充，既有内容保留）

先两路取候选并融合，再构造(query,原文)对，让CrossEncoder重新打分。pool_size与top_k分别是候选池与最终返回数。重排无法修复未进候选池的文档，重复块和同父文档也需要去重策略。

### 4.5 第 5 步：评估（检索评估）

原文导语：原文这一步用一张三行指标表说明评估指标，并在表后给出面向 RAG 的重点与排错提示。

| 指标 | 含义 |
|--------|---------|
| Recall@k | 在正确文档确实存在的那些查询中，它出现在 top-k 的频率是多少？ |
| MRR（Mean Reciprocal Rank，平均倒数排名） | 首个相关文档的 1/rank 的平均值。 |
| nDCG@k | 考虑相关度的分级，而不只是二元的相关 / 不相关。 |

$$\text{Recall@}k = \frac{1}{|Q|}\sum_{q \in Q} \mathbb{1}\left[\text{relevant\_doc}(q) \in \text{top-}k(q)\right]$$

公式解读：原文表里的定义是“在正确文档存在的查询中，它有多常出现在 top-k”。上式把这个文字定义写成查询集合上的平均：$Q$ 是正确文档存在的那批查询，$\text{relevant\_doc}(q)$ 是查询 $q$ 的正确文档，$\text{top-}k(q)$ 是检索器返回的前 $k$ 篇，指示函数 $\mathbb{1}[\cdot]$ 在条件成立时取 1、否则取 0。它只问“有没有召回”，不问排第几。原文强调对 RAG 来说检索器的 Recall@k 是最重要的数字：正确段落不在检索集合里，阅读器就答不了。原文没有写求和式，上式是表内文字定义的标准形式；多相关文档时的口径差异见 2.6 节旧概括。

$$\text{MRR} = \frac{1}{|Q|}\sum_{q=1}^{|Q|} \frac{1}{\operatorname{rank}_q}$$

公式解读：原文表里的定义是“首个相关文档的 1/rank 的平均值”。$|Q|$ 是查询数，$\operatorname{rank}_q$ 是第 $q$ 个查询的首个相关文档在排名中的名次（从 1 开始），排第 1 得 1、排第 2 得 1/2，再对所有查询取平均。它与 Recall@k 的区别是：Recall@k 只看是否在 top-k 里，MRR 还把“第一个相关结果排得多靠前”折算成分数。原文未写出求和式，上式是表内文字定义的标准形式。

原文：具体到 RAG，检索器的 **Recall@k** 是最重要的数字。如果正确的段落不在检索到的集合里，你的阅读器就无法回答。

原文：排错提示：对失败的查询，把稀疏和稠密两份排名并排做差（diff）。如果一份找到了正确文档、另一份没找到，那么你面对的是词表失配（修法：补上缺的那一路）或语义歧义（修法：换更好的嵌入或加重排器）。

（补充，既有内容保留）

建立查询与相关文档集合的gold，先测retrieval再测回答；Recall、MRR、nDCG用途不同。原文没有给完整实现或gold，不能只凭几条搜索结果宣布完成评估。

## 五、把代码运行起来：补充入口与检查

标准库可先测两路模拟排名与融合：
~~~python
corpus = [
    "cat sat on mat",
    "dog ran outside",
    "cat and dog need water",
]
bm25 = BM25(corpus)
print(bm25.rank("cat", top_k=3))
rank_a = [(10.0, 0), (2.0, 1)]
rank_b = [(0.9, 1), (0.8, 2)]
fused = reciprocal_rank_fusion([rank_a, rank_b])
assert fused[0][1] == 1
print(fused)
~~~
文档1同时进入两份排名会获得两项贡献。真实混合入口需再执行：
~~~python
encoder, dense_embeddings = build_dense_index(corpus)
# 先定义原文reranker及hybrid_search，再运行：
# print(hybrid_search("cat", bm25, encoder, dense_embeddings, corpus))
~~~
后者需要模型下载，本次不执行。排名不等于回答，检索结果还需供reader处理。

## 六、Use It：使用现成工具

原文导语：2026 年的技术栈：

| 规模 | 技术栈 |
|-------|-------|
| 1k–100k 文档 | 内存内 BM25 + `all-MiniLM-L6-v2` 嵌入 + RRF。不需要单独的数据库。 |
| 100k–10M 文档 | 稠密检索用 FAISS 或 pgvector，BM25 用 Elasticsearch / OpenSearch。并行运行。 |
| 10M+ 文档 | 支持混合检索的 Qdrant / Weaviate / Vespa / Milvus。在 top-30 上做 cross-encoder 重排。 |
| 最佳质量前沿 | 三路（BM25 + 稠密 + SPLADE）+ ColBERT 后交互重排 |

原文：无论选哪一种，都要为评估留出预算。在基准测试端到端 RAG 准确率之前，先基准测试检索召回。阅读器修不好检索器漏掉的东西。

### 6.1 2026 年生产级 RAG 的来之不易的经验

原文：以下是 2026 年生产级 RAG 摸爬滚打得来的经验：

- **80% 的 RAG 失败可追溯到数据摄取与切块，而不是模型。** 团队花几周换 LLM、调提示词，而检索每隔三个查询就悄悄返回错误的上下文。先修切块。（原课参考）
- **切块策略比切块大小更重要。** 固定大小切分会撕碎表格、代码和嵌套标题。按句子切块是默认做法；语义切块或基于 LLM 的切块在技术文档和产品手册上更划算。
- **父文档模式（Parent-doc pattern）。** 检索小的“子”块以获得精确度。当同一父章节下的多个子块出现时，换入父块以保留上下文。这会稳定提升答案质量，而且不需要重新训练。
- **k_rerank=3 通常是最优的。** 再多一块就会增加 token 成本与生成延迟，却不提升答案质量。如果 k=8 对你仍然比 k=3 好，说明重排器表现不佳。（原课参考）
- **HyDE / 查询扩展。** 从查询生成一个假设答案，把假设答案做嵌入，再去检索。这能弥合短问题与长文档之间的措辞鸿沟。无需训练即可获得免费的精确度提升。
- **上下文预算控制在 8K token 以内。** 一直撞到这个上限，说明重排器阈值太松。（原课参考）
- **给所有东西打版本。** 提示词、切块规则、嵌入模型、重排器。任何漂移都会悄悄破坏答案质量。以 faithfulness、context precision 和未回答问题率为门禁的 CI 能在用户看到之前拦住回退。
- **三路检索（BM25 + 稠密 + 类似 SPLADE 的学习型稀疏检索）在 2026 年基准上优于两路**，尤其是查询把专有名词与语义混在一起时。基础设施支持 SPLADE 索引时就上它。

原文：根据 2026 年的行业测量，恰当的检索设计能把幻觉减少 70–90%（原课参考）。大多数 RAG 性能提升来自更好的检索，而不是模型微调。

（以上数字均为原课参考，非本篇实测。）

（补充，既有内容保留）

原文按规模列内存BM25、FAISS/pgvector、Elastic/OpenSearch、向量数据库、SPLADE/ColBERT等方案。它们是候选组件，不是按文档数自动得出的唯一架构。应实际测索引大小、更新、权限、过滤和并发。原课强调切块、父子文档、HyDE、版本与CI；其80%失败、k=3最优、8k预算和70～90%幻觉减少不是普遍定律。

（补充，既有内容保留）

（补充 2026-11-06）规模选型一行版：十万级以下文档，内存BM25＋MiniLM向量＋RRF 不需要任何专门数据库；百万级以上才需要FAISS/pgvector＋Elasticsearch/OpenSearch这类独立索引；重排永远只对top-30左右的候选做。判断依据是延迟预算与召回指标，不是文档数本身。切块细节在[第23课](<23：RAG切块——固定、递归、语义、父子与上下文增强.md>)展开。

## 七、失败模式、原文边界与工程注意

1. HyDE可能扩展错意图，不是免费精度提升，需评估查询类型。
2. 文档长、chunk重复和来源权限会影响top-k，不能只换embedding。
3. 原代码BM25分数并列按元组排序偏向较大doc_idx，非语义差异。
4. 模型指标提升不代表延迟/成本符合约束；不能套用原文10ms或100ms。
5. 多路索引必须共用稳定文档ID、版本、删除与权限过滤。
6. query/文档数据不可包含用于评价的答案标签泄漏。
7. 原文边界：BM25 对精确匹配又快又准、对语义很差；稠密检索能捕捉改写与语义相似，却会漏掉只差一个字符的精确关键词匹配；cross-encoder 每对都比 bi-encoder 慢，但准确得多，只能在 top-30 这类小候选池上摊薄成本。
8. 原文边界：原课的延迟数字——BM25 在数百万文档上亚 10ms/查询、稠密检索 50–200ms/查询、重排在 top-30 上增加 30–100ms——都是原课参考量级，实际取决于语料规模、索引实现与硬件。
9. 原文边界（Ship It）：当语料含命名实体、错误码或产品 SKU 时，除非用户有证据表明稠密检索能处理精确匹配，否则应拒绝只推荐稠密检索；在法律、医疗等最终 top-5 决定用户答案的高风险检索中，应拒绝跳过重排。
10. 原文边界：阅读器修不好检索器漏掉的段落；要先基准测试检索召回，再基准测试端到端 RAG 准确率。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节说明：保存为 `outputs/skill-retrieval-picker.md`——一份名为 `retrieval-picker` 的技能定义（版本 1.0.0，阶段 5，第 14 课，标签 `[nlp, retrieval, rag, search]`；描述：为给定语料与查询模式挑选检索技术栈）。给定需求（语料规模、查询模式、延迟预算、质量门槛、基础设施约束），输出：

1. 技术栈。仅 BM25、仅稠密、混合（BM25 + 稠密 + RRF）、混合 + cross-encoder 重排，或三路（BM25 + 稠密 + 学习型稀疏）。
2. 稠密编码器。点名具体模型。要与语言、领域和上下文长度匹配。
3. 重排器。如果使用，点名具体的 cross-encoder 模型。要标明重排在 top-30 之上会增加 30–100ms 延迟（原课参考）。
4. 评估计划。Recall@10 是检索器的主要指标。多答案场景用 MRR。先建立基线，增量改进都相对基线衡量。

在语料含有命名实体、错误码或产品 SKU 时，除非用户有证据表明稠密检索能处理精确匹配，否则拒绝只推荐稠密检索。在高风险检索（法律、医疗）中，最终 top-5 决定用户的答案，拒绝跳过重排。

（补充，既有内容保留）

下面是原课 Ship It 的中文学习版，直接保存在本篇，不另外创建输出文件。原文中的固定样本数禁令、性能保证等，只能作为待验证建议，不能当作普遍定律。

~~~markdown
为语料与查询明确BM25/dense/融合/重排候选，给embedding与reranker版本；说明候选数、过滤与去重；建立Recall@k、MRR、nDCG和延迟基线。对实体/错误码与改写问题分别评估，不凭原文规模表跳过实验。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译：

1. （Easy）在 500 篇文档的语料上实现上面的 `hybrid_search`。测试 20 个查询。比较仅 BM25、仅稠密、混合三者之间 recall@5 的差异。
2. （Medium）加入 MRR 计算。对每个带已知正确文档的测试查询，分别在 BM25、稠密、混合排名中找到正确文档的名次。报告每一路的 MRR。
3. （Hard）用 Sentence Transformers 的 MultipleNegativesRankingLoss 在你的领域上微调一个稠密编码器。用 500 个查询—文档对构建训练集。比较微调前后的召回率。

（补充，既有练习与验收标准保留）

1. Easy：500文档、20查询比较BM25/dense/hybrid的Recall或命中@5，说明gold定义。
2. Medium：实现首个相关文档的倒数排名，未命中记0，分别汇报各路线MRR。
3. Hard：500个领域query-doc对微调dense encoder，留出查询且去重近重复；检查MultipleNegativesRankingLoss中的假负样本，再比较召回与泛化。

## 十、术语与完成标准

原课 Key Terms 表（6 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|---------|
| BM25 | “关键词搜索” | Okapi BM25。按词频、IDF 与长度给文档打分。 |
| 稠密检索（Dense retrieval） | “向量搜索” | 把查询 + 文档编码成向量，找最近邻。 |
| 双编码器（Bi-encoder） | “嵌入模型” | 独立编码查询和文档。查询时快。 |
| 交叉编码器（Cross-encoder） | “重排模型” | 把查询 + 文档放一起检查。慢但准确。 |
| RRF | “排名融合” | 通过累加 `1/(k + rank)` 合并两份排名。 |
| Recall@k | “检索指标” | 相关文档出现在 top-k 的查询占全部查询的比例。 |

（补充，既有术语速览保留）

BM25：带饱和与长度校正的词项分；bi-encoder：独立编码；cross-encoder：成对编码重排；RRF：名次倒数融合；Recall@k：相关证据召回；MRR：首相关倒数排名均值。

完成检查：

- 能解释BM25的df与词频分工。
- 能手算两个排名的RRF。
- 能区分召回池与重排池。
- 能说明原文暴力代码不具备倒排索引性能。

## 十一、验证范围与来源许可

原课 Build It 共 5 个分段，相关代码和示例均嵌入本篇；Use It 的代码也保留。正文必要的补充入口会明确标为补充，不冒充原文代码。Python 代码做静态语法检查；含交互提示符、展示输出或占位的片段单独标识，不假装可以直接作为完整脚本运行。具体执行结果以第五节及章节导航的验证记录为准；未执行的训练、下载、外部模型/API 结果不写成实测。

2026-12-26 重写记录：按“原文完整翻译＋补充，只多不少”的规范重写本篇。补译了：篇首一句话导语与原文元信息（类型 Build；语言 Python；前置第五阶段第 02 课、第 04 课；时长约 75 分钟）、一节 The Problem 三段全文、二节 The Concept 的四层检索导语与四段逐句译文、三路检索段落及 `retrieval.svg`、`gx-hybrid-retrieval` 两处插图提及、四节 Build It 第 1–5 步的代码后说明与评估指标表（含表后两段与排错提示）、六节 Use It 的规模技术栈表、收尾段与 `### 6.1` 八条生产经验（含 70–90% 段）、八节 Ship It 的产出文件名 `outputs/skill-retrieval-picker.md` 与技能内容、九节 3 道练习完整题面、十节 Key Terms 6 行三列表、十一节 Further Reading 5 条中译。公式解读 5 处：2.1 BM25 打分与 IDF、2.2 余弦相似度、2.3 RRF 融合、4.5 Recall@k 与 MRR（共 5 个公式解读段；BM25/余弦/RRF 按原课文字与代码符号转写，Recall@k/MRR 按指标表文字定义转写；旧 2.3 内原有 RRF 公式逐字保留）。旧内容归位：零节原样保留，仅将 0.3 末句“完整推导见第二节2.9”同步改为“第二节2.7”；一节旧概括移至译文后；二节旧概括与补充归入 2.1–2.7，旧 `### 2.9` 顺延为 `### 2.7` 并保留标题文字；4.1–4.5 旧代码块与旧讲解逐字保留并置于译文之后；五节、七节 1–6 条、八节旧模板、九节旧练习、十节旧术语速览与完成检查、十一节旧验证记录与 MIT 许可块均逐字保留；七节新增第 7–10 条为原文失败模式/边界段落的译述。本次未运行任何代码、下载或 API 调用。

原文 Further Reading 部分的中译：

- Robertson 与 Zaragoza（2009），《The Probabilistic Relevance Framework: BM25 and Beyond》——BM25 的权威论述。
- Karpukhin 等（2020），《Dense Passage Retrieval for Open-Domain QA》——DPR，经典的双编码器。
- Formal 等（2021），《SPLADE: Sparse Lexical and Expansion Model》——缩小与稠密检索差距的学习型稀疏检索器。
- Cormack、Clarke、Büttcher（2009），《Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods》——RRF 论文。
- Khattab 与 Zaharia（2020），《ColBERT: Efficient and Effective Passage Search》——后交互检索。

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
