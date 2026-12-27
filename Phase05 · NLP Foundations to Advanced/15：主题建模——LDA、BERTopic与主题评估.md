# 15：主题建模——LDA、BERTopic与主题评估

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。
> 2026-11-06 增补「零、初学者先读」与正文概念补充（LDA生成故事、c-TF-IDF与-1离群点、选型对照）；当日与原课网页版核对。零节小例的主题词分布已用本机Python标准库复核行和为1。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/05-nlp-foundations-to-advanced/15-topic-modeling) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/15-topic-modeling/docs/en.md)。原题：Topic Modeling — LDA and BERTopic。原课原文一句话导语：“LDA：文档是主题的混合，主题是词的分布。BERTopic：文档在嵌入空间里聚成簇，簇就是主题。同一个目标，不同的分解方式。”原文元信息：类型 Learn；语言 Python；前置第五阶段第 02 课（词袋 + TF-IDF）、第五阶段第 03 课（Word2Vec）；时长约 45 分钟。

## 零、初学者先读：没有标签，让语料自己说出话题

> 2026-11-06 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要回看“词频矩阵”时先读[第02课](<02：词袋模型、TF-IDF与文本表示.md>)；需要回看“句向量”时先读[第03课](<03：词向量与从零实现 Word2Vec.md>)——本课两条路线分别建立在这两块地基上。

### 0.1 先理解这一课在做什么

一万条客服工单、五万篇新闻，没人打过标签，甚至不知道该分几类——主题建模（topic modeling）就是让语料自己开口：给一堆无标注文本，还你一小簇“话题”和每篇文档与各话题的关系。两条主流路线思路完全不同：

- **LDA（2003，概率路线）**：假设每篇文档是几个主题按比例混合的“鸡尾酒”，每个主题又是词的概率分布。输出两张表：文档×主题比例表、主题×词分布表。
- **BERTopic（2020，神经路线）**：先用句向量把文档按语义扎堆（聚类），再给每堆挑代表词。一篇文档只属于一个堆。

类比整理一屋子乱堆的书：LDA 像逐本翻看并写下“这本70%讲宠物、20%讲美食”，允许一本书横跨多个话题；BERTopic 像先把书搬成几堆，每堆写一张标签，一本书只在一堆里。两条路线不是谁淘汰谁：短文本、要语义相似时 BERTopic 占优；长文档、要混合比例时 LDA 仍是基线。注意：得到的话题是“语料里词共现/语义聚集的真实结构”，不一定等于你预设的分类标签。

### 0.2 本课术语先翻成白话

- 主题（topic）=LDA里是词的概率分布；BERTopic里是一簇相似文档
- 混合成员（mixed membership）=一篇文档同时以比例属于多个主题，不是单选题
- doc_topic=文档×主题矩阵，形状(N,K)，每行和为1
- 主题词分布（topic-word distribution）=每个主题在词表上的概率，行和为1
- components_=sklearn LDA 存主题词权重的属性，**未归一化**，要除以行和才是概率
- c-TF-IDF（class-based TF-IDF）=把同一簇的全部文档拼成“一类”再算 TF-IDF，挑簇的代表词
- UMAP=降维方法，把高维句向量压到聚类好用的低维
- HDBSCAN=密度聚类，能找出大小不一的簇，还允许“不要了我”的离群点
- 离群点（outlier，标签-1）=HDBSCAN 不要的文档桶，不是第零个正常主题
- coherence（c_v，主题一致性）=代表词在语料里是否经常一起出现，越高越好
- diversity（主题多样性）=各主题代表词是否重复，越高越好
- NMF（非负矩阵分解）=LDA的快速替代品，输出同样是两张非负表
- 垃圾主题（junk topic）=被停用词或超高频词占满的无效主题，LDA常见失败模式
- 20 Newsgroups=经典新闻组公开数据集，本课 Exercises 的练手场

### 0.3 用小数字走一遍

4篇文档、2个主题、7个词的小世界：D1=`cat dog pet`、D2=`cat pet food`、D3=`football match goal`、D4=`cat football`。直觉化的“文档→主题软分配”（**这是假设的软分配数字，不是真跑 LDA 的输出**）：

| 文档 | 主题A（宠物向） | 主题B（体育向） | 读法 |
|---|---|---|---|
| D1 cat dog pet | 0.9 | 0.1 | 几乎纯宠物 |
| D2 cat pet food | 0.8 | 0.2 | 偏宠物 |
| D3 football match goal | 0.1 | 0.9 | 几乎纯体育 |
| D4 cat football | 0.5 | 0.5 | 一半一半（关键行） |

每行和为1——这就是“混合成员”：D4 不是被迫二选一，而是两个话题各占一半。再给两个主题各配一份词分布（行和为1）：

| 词 | 主题A | 主题B | 归属 |
|---|---|---|---|
| cat | 0.30 | 0.04 | A |
| dog | 0.25 | 0.04 | A |
| pet | 0.20 | 0.01 | A |
| food | 0.15 | 0.01 | A |
| football | 0.04 | 0.35 | B |
| match | 0.03 | 0.30 | B |
| goal | 0.03 | 0.25 | B |

两表合起来就能“算命”：D1 里出现 cat 的概率 = 0.9×0.30 + 0.1×0.04 = 0.274（90%从宠物主题抽、10%从体育主题抽）；D4 里 P(cat)=0.5×0.30+0.5×0.04=0.17、P(football)=0.5×0.04+0.5×0.35=0.195——一篇既讲猫又讲球的文章，两个词都算常见。LDA 训练就是反过来：给定词，反推这两张表。

BERTopic 对照：D4 只能拿**一个**硬标签（猫或球，看聚类怎么分），甚至被扔进-1离群桶。这就是第二节说的“聚类硬标签不能等同LDA的混合比例”。再用 top 词算 diversity：主题A前2词[cat, dog]、主题B前2词[football, match]，4个词不重复，diversity=4/4=1.0；若两主题前2词是[cat,dog]与[cat,football]，则降到3/4=0.75（第五节 topic_diversity 的断言就是它）。

以上是用于理解的算例，不是新增的训练或性能实测。读下面的公式时，把每个符号先对应回这里的对象。

### 0.4 怎样连接到正文代码

LDA 一侧：fit_lda 里 CountVectorizer 先把文档变成计数矩阵（[第02课](<02：词袋模型、TF-IDF与文本表示.md>)的老朋友，注意是计数不是TF-IDF），LatentDirichletAllocation 的 fit_transform 返回 doc_topic——就是0.3第一张表的真身，行和为1可以自己验证；print_top_words 读的是 lda.components_——0.3第二张表的**未归一化**版本，要看概率得按行除以总和。BERTopic 一侧：构造函数里 embedding_model→UMAP→HDBSCAN→c-TF-IDF 四步全自动，get_topic_info 看各簇规模（记得 Topic != -1 过滤离群桶），get_topic 看每簇代表词。第五节补充入口有12篇小语料和 topic_diversity，可先跑通再说。

### 0.5 理解检查（含参考答案）

**问题1：** LDA 说“D4 有50%属于主题A”，这个50%和分类器说“D4 有50%概率是A类”是一回事吗？

**参考答案：** 不是。LDA 是混合比例：D4 同时含两个主题、各占一半；分类概率是对“唯一正确类别”的下注。一个能同时为真，一个必须二选一。

**问题2：** BERTopic 输出里的主题-1是什么？能直接删掉吗？

**参考答案：** HDBSCAN 判为离群的文档桶，不是第零个正常主题。离群多可能反映参数、语料或表示问题，应先查原因，不应删除后宣称高质量。

**问题3：** coherence 和 diversity 都很高，主题就一定有用吗？

**参考答案：** 不一定。高分只说明代表词一致、不重复，不保证主题对业务有意义（比如全是由停用词凑成的“垃圾主题”）。还要人工命名、查代表文档、检查换随机种子是否稳定。

能解释这个小例后，继续阅读下文“核心概念与推导”。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

你有 10,000 条客服工单、50,000 篇新闻文章，或 200,000 条推文。你需要在不通读的情况下知道这批文本讲的是什么。你没有带标签的类别。你甚至不知道一共有多少个类别。

主题建模（Topic modeling）在无监督的情况下回答这个问题。给它一个语料库，它还你一小簇连贯的主题，以及对每篇文档，一个在这些主题上的分布。

两大家族主导了这一领域。LDA（2003）把每篇文档视为潜在主题的混合，把每个主题视为词上的分布。推断是贝叶斯式的。在需要混合成员（mixed-membership）主题归属和可解释的词级概率分布的生产场景里，它仍然在上线。

BERTopic（2020）用 BERT 编码文档，用 UMAP 降维，用 HDBSCAN 聚类，并通过基于类别的 TF-IDF（class-based TF-IDF，c-TF-IDF）抽取主题词。它在短文本、社交媒体，以及任何“语义相似比词面重叠更重要”的场景中胜出。一篇文档只得到一个主题，这对长篇内容是一个局限。

本课为两者建立直觉，并点名给定语料该选哪一个。

（补充，既有概括保留）

面对没有类别标签的大量文本，自动整理常见话题。本课比较概率主题模型与“句向量聚类后解释主题”的路线；得到的话题不一定等于你预设的分类标签。

## 二、核心概念与推导

（原文插图：`topic-modeling.svg`——LDA 混合模型与 BERTopic 聚类的对比。）

### 2.1 LDA：文档是主题混合，主题是词分布

原文导语：**LDA 的生成故事。** 每个主题都是词上的一个分布。每篇文档都是主题的混合。要在一篇文档里生成一个词：先从该文档的混合里抽一个主题，再从该主题的分布里抽一个词。推断反过来做：给定观察到的词，推断每篇文档的主题分布，以及每个主题的词分布。坍缩吉布斯采样（collapsed Gibbs sampling）或变分贝叶斯（variational Bayes）完成这套数学。

$$P(\text{word}\mid\text{document}) = \sum_{\text{topic}} P(\text{topic}\mid\text{document})\,P(\text{word}\mid\text{topic})$$

公式解读：这是原文“先从文档的混合里抽一个主题，再从该主题的分布里抽一个词”的展开：给定一篇文档，生成某个词的概率，等于对“文档选了哪个主题”做全概率求和——每个主题被选中的概率 $P(\text{topic}\mid\text{document})$ 乘以该主题生成这个词的概率 $P(\text{word}\mid\text{topic})$。这两个条件分布正好对应原文紧接着列出的两张 LDA 输出矩阵：`doc_topic`（文档的主题混合，每行和为 1）与 `topic_word`（主题的词分布，每行和为 1）。原文只用文字给出生成故事，没有写出符号式，上式用原文的两个条件分布名称转写。

原文：LDA 的关键输出：

- `doc_topic`：矩阵 `(n_docs, n_topics)`，每行之和为 1（文档的主题混合）。
- `topic_word`：矩阵 `(n_topics, vocab_size)`，每行之和为 1（主题的词分布）。

（补充，既有概括保留）

LDA把每篇文档视为多个主题的混合，每个主题又是词的概率分布。doc_topic形状(N,K)，每行和为1；sklearn的components_是未归一化的主题词权重，不能直接当概率，需按行除以总和。

（补充，既有内容保留）

（补充 2026-11-06）LDA 的**生成故事**（想象语料是怎么“写”出来的，训练就是反推）：

~~~text
写一篇文档：
  1. 掷“文档骰子”定主题配方，如 [宠物0.9, 体育0.1]
  2. 要写下一个词了：按配方随机挑一个主题（90%挑中宠物）
  3. 从该主题的词分布里随机抽一个词（cat 概率0.30、dog 0.25……）
  4. 回到第2步，直到写完
~~~

反过来，LDA 拿到现成的词流（0.3 的“算命”方向倒过来），用 Gibbs 采样或变分推断把两张骰子表（doc_topic 与主题词分布）估计出来。理解了生成故事，两个常见困惑自动消解：为什么每行和为1（配方是比例）；为什么 components_ 不是概率（它是没归一化的骰子权重）。

（补充，既有内容保留）

（补充 2026-11-06）主题数 K 是自己定的超参数，模型不会告诉你“正确答案”：K 太小，不相干的话题被强行捏在一起；K 太大，一个话题被拆成几个碎瓣。原课 Exercises 的做法是对的——跑多个 K、画 coherence 曲线、再看人工可解释性与稳定性，而不是拍一个数。

### 2.2 BERTopic：嵌入 → UMAP → HDBSCAN → c-TF-IDF

原文导语：**BERTopic 流水线。**

1. 用句子 transformer（如 `all-MiniLM-L6-v2`）编码每篇文档。384 维向量。
2. 用 UMAP 把维度降到约 5 维。BERT 嵌入维度太高，不适合直接聚类。
3. 用 HDBSCAN 聚类。基于密度，产生大小不一的簇和一个“离群”（outlier）标签。
4. 对每个簇，在该簇的文档上计算基于类别的 TF-IDF（class-based TF-IDF），抽取 top 词。

原文：输出是每篇文档一个主题（外加 -1 离群标签）。可选地，还可以通过 HDBSCAN 的概率向量得到软归属（soft membership）。

（原文插图 `topic-drift`：散落的词漂移并聚成带颜色的主题簇（如 sports、finance、travel）。）

（补充，既有概括保留）

BERTopic通常先用SentenceTransformer生成句向量，再用UMAP降维、HDBSCAN聚类，最后用c-TF-IDF挑出代表词。这里的c指class：把同一簇的文本作为一类统计，不等于普通逐文档TF-IDF。主题-1通常表示离群点，不是第零个正常主题。聚类硬标签和可选membership不能直接等同LDA的混合比例。

（补充，既有内容保留）

（补充 2026-11-06）四步流水线每步为什么存在：句向量提供“语义相近”的度量（[第03课](<03：词向量与从零实现 Word2Vec.md>)的地图，搬到句子层面）；UMAP 降维是因为几百维向量直接聚类既慢又不稳，压到约5维后簇间距离才有意义；HDBSCAN 选它是因为不需要预设簇数、能找出大小不一的簇，还允许离群（-1）——这正对主题建模“不知道有几类”的胃口；c-TF-IDF 解决“聚完堆怎么起名”：普通 TF-IDF 按文档统计会淹没簇特征，把整簇文档拼成一个“类文档”再统计，簇内常见、簇外罕见的词才会浮出来当代表词。0.3 的 D4（一半猫一半球）暴露这条路线的代价：硬标签丢失混合信息。

### 2.3 主题评估：coherence、diversity 与高分陷阱（补充）

（补充，既有概括保留）

c_v coherence衡量代表词的共现一致性；diversity衡量不同主题代表词是否重复。高分仍可能得到对业务无用的主题，因此还需要人工命名、查看代表文档并检查稳定性。

（补充，既有内容保留）

（补充 2026-11-06）coherence 的直觉：一个主题的代表词如果在真实语料里总是成对出现（cat 和 pet 常在同一段落），这些词大概真的指向同一件事；如果代表词彼此从不照面（cat 和 football），这个“主题”多半是模型硬凑的。c_v 用滑动窗口里的共现统计（NPMI）算词对得分再聚合成主题分——分数是“代表词像不像一家人”，不是“主题对业务有没有用”，后一件事指标替代不了人。评估组合拳：coherence（词共现）＋diversity（不重复）＋人工命名＋代表文档抽查＋换种子稳定性，五项缺一不可。

（补充，既有内容保留）

（补充 2026-11-06）两个常见“高分陷阱”：**垃圾主题**（junk topic）——一整桶停用词或超高频词（the、is、and）凑出的主题，coherence 不低但毫无信息量，原课 Ship It 明确把它列为 LDA 要探测的失败模式，对策是 min_df/max_df 过滤＋停用词表＋人工点名；**换种子就变脸**——同一语料换个 random_state，主题数量和代表词大洗牌，说明结构本身不稳固，报告结果时必须附随机种子与稳定性记录（第七节第4条的来源）。

### 2.4 用一个小例子把概念串起来（补充）

（补充，既有内容保留）

假设一篇文章的doc_topic=[0.7,0.2,0.1]，表示在LDA约定下偏主题0、仍混有其他主题，不是三个分类标签的独立yes概率。若两主题前2词为[cat,dog]、[cat,bird]，diversity=3/4=0.75。代表词解释弱时，必须同时看代表文档，不能只让LLM编一个好听主题名。

## 三、操作前准备

原文 Build It 直接进入第 1 步，没有额外的前置说明；以下保留旧笔记的准备事项。

~~~bash
python -m pip install numpy scikit-learn bertopic sentence-transformers gensim
~~~
LDA不要求GPU；BERTopic依赖预训练向量模型，首次运行可能下载。原文documents是占位变量，要先提供真实字符串列表。min_df=2要求词至少出现在两篇文档；只有两三篇文本时很容易被过滤为空。

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

（补充 2026-11-06）两个安装之外的“数据坑”提前说：一、`min_df=2` 要求词至少出现在两篇文档，只有两三篇文本时词表几乎会被清空——第五节的12篇小语料就是卡着这条线设计的；二、`stop_words="english"` 只适用于英文，中文要先分词（比如 jieba）再换自定义停用词，直接喂整句中文会得到一列“整句”假词。

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：用 scikit-learn 做 LDA（训练LDA并查看代表词）

原文导语：原文这一步在标题之后直接给出代码，没有代码前的说明文字。

~~~python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np


# 先把文档转为词频矩阵，再估计主题分布。
def fit_lda(documents, n_topics=5, max_features=1000):
    cv = CountVectorizer(
        max_features=max_features,
        stop_words="english",
        min_df=2,
        max_df=0.9,
    )
    X = cv.fit_transform(documents)
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=50,
        learning_method="online",
    )
    doc_topic = lda.fit_transform(X)
    feature_names = cv.get_feature_names_out()
    return lda, cv, doc_topic, feature_names


# 按主题词权重排序，仅作主题解释。
def print_top_words(lda, feature_names, n_top=10):
    for idx, topic in enumerate(lda.components_):
        top_idx = np.argsort(-topic)[:n_top]
        words = [feature_names[i] for i in top_idx]
        print(f"topic {idx}: {' '.join(words)}")
~~~

原文：注意：去掉了停用词，`min_df` 与 `max_df` 过滤稀有词和到处都是的词，用 `CountVectorizer`（不是 `TfidfVectorizer`），因为 LDA 期望原始计数。

（补充，既有内容保留）

CountVectorizer得到计数矩阵，不是TF-IDF矩阵。n_components指定主题数，random_state有助复现实验，online是训练更新方式。先fit_lda，再print_top_words；权重高表示该主题偏好该词，不表示该文档一定属于这个主题。

### 4.2 第 2 步：BERTopic（生产级用法）（运行BERTopic）

原文导语：原文这一步在标题之后直接给出代码，没有代码前的说明文字。

~~~python
from bertopic import BERTopic

topic_model = BERTopic(
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    min_topic_size=15,
    verbose=True,
)

topics, probs = topic_model.fit_transform(documents)
info = topic_model.get_topic_info()
print(info.head(20))
valid_topics = info[info["Topic"] != -1]["Topic"].tolist()
for topic_id in valid_topics[:5]:
    print(f"topic {topic_id}: {topic_model.get_topic(topic_id)[:10]}")
~~~

原文：对 `Topic != -1` 的过滤会丢掉 BERTopic 的离群桶（HDBSCAN 没能聚类的文档）。`min_topic_size` 控制 HDBSCAN 的最小簇大小；BERTopic 的库默认值是 10。这个例子为适合本课的规模，把它显式设为 15。对于超过 10,000 篇文档的语料，要提高到 50 或 100。

（补充，既有内容保留）

先准备documents，再运行示例。min_topic_size=15是聚类规模设置，小样本可能全部成为-1；请用足量语料，或明确记录你为教学调整的参数。get_topic_info查看主题规模，get_topic查看代表词。

### 4.3 第 3 步：评估（评价主题质量）

原文导语：两种方法都输出主题词。问题是这些词是否连贯。

原文：

- **主题一致性（Topic coherence，c_v）。** 把 top 词两两之间的 NPMI（归一化点互信息，normalized pointwise mutual information）在滑动窗口上下文上组合起来，把分数聚合成主题向量，再通过余弦相似度比较这些向量。越高越好。用 `gensim.models.CoherenceModel`，设 `coherence="c_v"`。
- **主题多样性（Topic diversity）。** 所有主题的 top 词中不重复词的比例。越高越好（主题彼此不重叠）。
- **定性检查（Qualitative inspection）。** 读每个主题的 top 词。它们是否命名了一个真实存在的东西？人的判断仍然是最后一道防线。

$$\text{NPMI}(w_i, w_j) = \frac{\log \dfrac{P(w_i, w_j)}{P(w_i)\,P(w_j)}}{-\log P(w_i, w_j)}$$

公式解读：原文只点名 NPMI（normalized pointwise mutual information）而没有写出式子；这里按 NPMI 的标准定义转写。$w_i, w_j$ 是某个主题的两个 top 词，$P(w_i)$、$P(w_j)$ 是两词各自在滑动窗口上下文中出现的概率，$P(w_i,w_j)$ 是两词同现于同一窗口的概率；分子是点互信息（两词实际同现比“各自独立”多出多少的对数），分母用 $-\log P(w_i,w_j)$ 把取值归一到 $[-1,1]$：1 表示总是同现、0 表示独立、负值表示从不同现。原文说 c_v 先用这些 NPMI 分数构成主题向量，再用余弦相似度比较主题向量；原文没有给出向量聚合与余弦比较的具体式子，此处只转写它所使用的词对分数。

$$\text{topic diversity} = \frac{|\text{unique words across all topics' top words}|}{|\text{all top words across all topics}|}$$

公式解读：原文的定义是“所有主题 top 词中不重复词的比例；越高越好（主题不重叠）”。分子是所有主题 top 词去重后的词数，分母是所有主题 top 词的总数（重复计）；每个主题取 top 词之后，各主题用词完全不重叠就得到 1。0.3 节用 [cat, dog] 与 [football, match] 四个词算得 1.0，用有重复的 [cat, dog] 与 [cat, bird] 算得 0.75；第五节补充的 `topic_diversity` 断言就是 0.75。原文没有写出式子，上式是按文字定义转写。

原文：原文此步没有给出可直接运行的代码；它只给出了三个评估方向与 `gensim.models.CoherenceModel` 的用法文字。

（补充，既有内容保留）

原课此步主要讲指标，没有提供可直接执行的完整coherence脚本。c_v通常要用一致的分词结果、词典和主题词集合计算；不能把原始字符串直接冒充tokens。不同主题数还要比较重复度、人工可解释性与稳定性。

## 五、把代码运行起来：补充入口与检查

补充运行入口（先收集至少几十篇文本，不用复制同一篇充数）：
~~~python
# documents = ["第一篇真实文本……", "第二篇真实文本……", ...]
# 英文默认停用词仅适用于英文；中文应先分词并更换vectorizer。
# lda, vectorizer, doc_topic, words = fit_lda(documents, n_topics=5)
# print_top_words(lda, words, 10)
# print(doc_topic.shape, doc_topic.sum(axis=1))
~~~
这里第三个位置参数10对应源码的n_top。预期看到每主题前若干词和(N,5)矩阵，不保证主题能自动获得好名字。补充指标：
~~~python
def topic_diversity(top_words):
    flat = [word for topic in top_words for word in topic]
    return len(set(flat)) / len(flat) if flat else 0.0
assert topic_diversity([["cat", "dog"], ["cat", "bird"]]) == 0.75
~~~
本次不执行外部库训练，不提供虚构主题分数。

### 补充：可直接传给LDA的小语料

下面是自编英文教学语料，不是原文数据。先定义Build It的fit_lda与print_top_words，再运行；它需要scikit-learn/NumPy，本次未执行，不保证主题编号与名称。

~~~python
documents = [
    "cat dog pet animal food", "cat pet animal home food",
    "dog pet animal home", "cat dog animal care",
    "football team sport match goal", "football sport team goal",
    "basketball team sport match", "team match sport win",
    "computer code software program", "computer software code system",
    "program software developer code", "computer system program developer",
]
lda, vectorizer, doc_topic, words = fit_lda(documents, n_topics=3)
print_top_words(lda, words, 5)
print("文档主题矩阵形状：", doc_topic.shape)
assert doc_topic.shape == (12, 3)
assert np.allclose(doc_topic.sum(axis=1), 1.0)
~~~

应看到3组代表词与(12,3)。请自己检查能否命名为宠物、体育、软件；不强求模型严格分出这3类。不要把这12篇直接用于原BERTopic的min_topic_size=15并期待3个正常簇。

## 六、Use It：使用现成工具

### 6.1 何时选哪种

原文导语：原课在 Build It 之后、Use It 之前有一节 `## When to pick which`，先按情况给出选型对照表，再用一段说明文档长度这一最大实践考量。

| 情况 | 选 |
|-----------|------|
| 短文本（推文、评论、标题） | BERTopic |
| 带主题混合的长文档 | LDA |
| 没有 GPU / 算力有限 | LDA 或 NMF |
| 需要文档级的多主题分布 | LDA |
| 需要 LLM 集成为主题命名 | BERTopic（直接支持） |
| 资源受限的边缘部署 | LDA |
| 追求最大语义连贯性 | BERTopic |

原文：最大的实践考量是文档长度。BERT 嵌入会截断；LDA 的计数随便多长都能算。对于比嵌入模型上下文更长的文档，要么切块再聚合，要么用 LDA。

（补充，既有内容保留）

（补充 2026-11-06）两条路线的选型对照（原课 When to pick which 的整理）：

| 场景 | 选 | 一句话理由 |
|---|---|---|
| 短文本（推文、标题、评论） | BERTopic | 词太稀，计数模型饿死；语义向量扛得住 |
| 长文档、天然多话题 | LDA | 混合成员才有意义 |
| 无GPU/算力紧 | LDA 或 NMF | 纯计数矩阵运算 |
| 要“每篇文档各话题占比”输出 | LDA | 聚类硬标签给不了比例 |
| 文档超过编码器上下文长度 | 先切块聚合或用LDA | 长文送 embedding 会被截断 |

### 6.2 2026 年的技术栈

原文导语：2026 年的技术栈：

- **BERTopic。** 短文本和任何语义重要的场景的默认选择。
- **`gensim.models.LdaModel`。** 生产用经典 LDA，成熟、久经实战。
- **`sklearn.decomposition.LatentDirichletAllocation`。** 实验用的便捷 LDA。
- **NMF。** 非负矩阵分解（Non-negative matrix factorization）。LDA 的快速替代品，短文本上质量相当。
- **Top2Vec。** 与 BERTopic 类似的设计。社区较小，但在部分基准上表现不错。
- **FASTopic。** 更新，在超大规模语料上比 BERTopic 更快。
- **基于 LLM 的命名（LLM-based labeling）。** 先跑任意聚类，再提示模型给每个簇起名。

（补充，既有内容保留）

原文还介绍gensim LDA、sklearn NMF、Top2Vec、FASTopic以及用LLM给主题命名。长文本有明确多主题结构时LDA值得作为基线；短文本可尝试句向量聚类，但并非短文本不能使用LDA。NMF通常搭配非负的TF-IDF矩阵。长文送入embedding可能被截断，必须制定分段/聚合策略。LLM命名是解释层，不应改写原始聚类证据。

（补充，既有内容保留）

（补充 2026-11-06）“用 LLM 给主题命名”的正确姿势：把**代表词＋几篇代表文档**一起给模型，让它起名——LLM 看到的是聚类留下的原始证据。错误姿势是只看几个代表词就让 LLM 编一个好听的名字：它会自信地起一个与语料毫无关系的名字，把解释层变成编故事层。命名之后还要拿代表文档回验：名字说“退款投诉”，抽出来的文档得真是退款投诉才算数。

## 七、失败模式、原文边界与工程注意

1. 主题数不是越大越好，也没有通用“至少5个”规则。
2. BERTopic的nr_topics通常用于主题归并，不能当作与LDA n_components完全相同的控制旋钮。
3. 离群点多可能反映参数、语料或表示问题，不应直接删除后宣称高质量。
4. 随机种子、embedding版本、降维与分词都会改变结果，需保存。
5. 源码英文停用词设置不适合直接处理中文。
6. 不同语料、分词与指标实现下的coherence数值不宜横比。
7. 原文边界：LDA（2003）的推断是贝叶斯式的，在需要混合成员主题归属和可解释词级概率分布的生产场景里仍在用；BERTopic（2020）一篇文档只给一个主题，这是长篇内容的局限。
8. 原文边界：文档长度是最大的实践考量——BERT 嵌入会截断，LDA 的计数对任意长度都能算；超过嵌入模型上下文的文档要么切块聚合，要么用 LDA。
9. 原文边界（Ship It）：文档长度超过嵌入模型上下文窗口又没有切块策略时，拒绝使用 BERTopic；在极短文本（推文、少于 10 个 token 的评论）上拒绝 LDA，因为一致性会崩塌；把任何低于 5 的 n_topics 选择标为很可能有错，把 4 万篇以下语料上大于 200 的 n_topics 标为很可能过度切分。
10. 原文边界：`min_topic_size` 的库默认值为 10，本课示例按教学规模显式设为 15；超过 10,000 篇文档的语料应提高到 50 或 100。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节说明：保存为 `outputs/skill-topic-picker.md`——一份名为 `topic-picker` 的技能定义（版本 1.0.0，阶段 5，第 15 课，标签 `[nlp, topic-modeling]`；描述：为语料挑选 LDA 或 BERTopic，指定库、旋钮与评估）。给定语料描述（文档数、平均长度、领域、语言、计算预算），输出：

1. 算法。LDA / NMF / BERTopic / Top2Vec / FASTopic。用一句话说明理由。
2. 配置。主题数：原课给出的推荐公式为 `recommended = max(5, round(sqrt(n_docs)))`，对 40,000 篇以下的语料把结果夹到（clamp）200；只有语料真正很大（>40k）时才允许超过 200，并要说明计算成本上升。`min_df` / `max_df` 过滤器与神经方法的嵌入模型也属于这一项配置。
3. 评估。通过 `gensim.models.CoherenceModel` 计算主题一致性（c_v）、主题多样性，以及抽 20 条样本人工阅读。
4. 要探测的失败模式。对 LDA，是吸收停用词和高频词的“垃圾主题”（junk topics）。对 BERTopic，是吞掉含糊文档的 -1 离群簇。

原文主题数推荐式的转写：

$$\text{recommended} = \max\left(5,\ \operatorname{round}\left(\sqrt{n_{\text{docs}}}\right)\right)$$

公式解读：这是原课 Ship It 第 2 项里给出的主题数推荐式。$n_{\text{docs}}$ 是文档数（原文写作 `n_docs`）；先对文档数开平方、再四舍五入，然后与 5 取较大值，所以下限是 5。原文紧接着限定：对 40,000 篇以下的语料要夹到 200；只有语料真正很大（>40k）时才允许超过 200，并要注明计算成本上升。这里的 5、200、40,000 都是原课给出的经验阈值（原课参考），不是本篇实测。

原文：当文档长度超过嵌入模型上下文窗口又没有切块策略时，拒绝 BERTopic。在极短文本（推文、少于 10 个 token 的评论）上拒绝 LDA，因为一致性会崩塌。把任何低于 5 的 n_topics 选择标为很可能有错；把 4 万篇以下语料上大于 200 的选择标为很可能过度切分。

（补充，既有内容保留）

下面是原课 Ship It 的中文学习版，直接保存在本篇，不另外创建输出文件。原文中的固定样本数禁令、性能保证等，只能作为待验证建议，不能当作普遍定律。

~~~markdown
输入语料语言、长度、数量和目标，选择LDA/NMF/BERTopic基线；记录向量模型、分词、随机种子、主题数或聚类参数。输出主题词、代表文档、离群比例、coherence、diversity和人工命名依据，不把经验阈值当作质量保证。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译：

1. （Easy）在 20 Newsgroups 数据集上用 5 个主题拟合 LDA。打印每个主题的前 10 个词。手工给每个主题贴标签。算法找到真正的类别了吗？
2. （Medium）在同一个 20 Newsgroups 子集上拟合 BERTopic。与 LDA 比较找到的主题数、top 词和定性连贯性。哪一个把真实类别呈现得更干净？
3. （Hard）在你的语料上为 LDA 和 BERTopic 都计算 c_v 一致性。各自用 5、10、20、50 个主题运行。画出“一致性 vs 主题数”的曲线。报告哪种方法在不同主题数下更稳定。

（补充，既有练习与验收标准保留）

1. Easy：在20 Newsgroups上训练5主题LDA，每主题列前10词，人工命名，并与已知新闻类别对照；不要求一一对应。
2. Medium：在相同子集运行BERTopic，比较主题规模、离群率、代表词与coherence；不只比较主题数量。
3. Hard：比较5、10、20、50主题配置并绘制coherence曲线。对BERTopic说明使用的是归并目标还是聚类参数，不声称它必然精确产生指定数量。

## 十、术语与完成标准

原课 Key Terms 表（5 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|---------|
| 主题（Topic） | “语料在讲的东西” | 词上的概率分布（LDA），或相似文档的簇（BERTopic）。 |
| 混合成员（Mixed membership） | “文档是多个主题” | LDA 给每篇文档在所有主题上的一个分布。 |
| UMAP | “降维” | 保留局部结构的流形学习；用在 BERTopic 里。 |
| HDBSCAN | “密度聚类” | 找出大小不一的簇；对离群点给出“噪声”标签（-1）。 |
| c_v 一致性（c_v coherence） | “主题质量指标” | top 主题词在滑动窗口内的平均点互信息。 |

（补充，既有术语速览保留）

topic：主题；mixed membership：同文档多个主题比例；UMAP：降维方法；HDBSCAN：密度聚类；c-TF-IDF：簇级代表词权重；coherence：主题一致性。

完成检查：

- 能解释两条路线输出的区别。
- 能识别-1离群点。
- 能说明components_归一化与否。
- 能用代表文档检查主题名。

## 十一、验证范围与来源许可

原课 Build It 共 3 个分段，相关代码和示例均嵌入本篇；Use It 的代码也保留。正文必要的补充入口会明确标为补充，不冒充原文代码。Python 代码做静态语法检查；含交互提示符、展示输出或占位的片段单独标识，不假装可以直接作为完整脚本运行。具体执行结果以第五节及章节导航的验证记录为准；未执行的训练、下载、外部模型/API 结果不写成实测。

2026-12-26 重写记录：按“原文完整翻译＋补充，只多不少”的规范重写本篇。补译了：篇首一句话导语与原文元信息（类型 Learn；语言 Python；前置第五阶段第 02 课、第 03 课；时长约 45 分钟）、一节 The Problem 五段全文、二节 The Concept 的 LDA 生成故事与关键输出列表、BERTopic 四步流水线与输出段、`topic-modeling.svg` 与 `topic-drift` 两处插图提及、四节 Build It 第 1–3 步的代码后说明与评估三方向、六节开头的 `### 6.1 何时选哪种`（原课 `## When to pick which` 全译：7 行对照表与文档长度段）、`### 6.2` Use It 七条技术栈、八节 Ship It 的产出文件名 `outputs/skill-topic-picker.md` 与技能内容、九节 3 道练习完整题面、十节 Key Terms 5 行三列表、十一节 Further Reading 4 条中译。公式解读 4 处：2.1 LDA 生成过程（按原文两个条件分布名称转写）、4.3 NPMI 与主题多样性（NPMI 原文只点名，按标准定义转写并注明；多样性按原文文字定义转写）、八节主题数推荐式 `recommended = max(5, round(sqrt(n_docs)))`（原文显式给出的公式原样转写，40,000/200 等为原课参考）。旧内容归位：零节原样保留；一节旧概括移至译文后；二节旧概括与补充归入 2.1–2.3，旧 `### 2.9` 顺延为 `### 2.4` 并保留标题文字（本篇无其他小节引用 2.9，无需改号）；原二节中“两条路线的选型对照”表移至 6.1（原课 When to pick which 位置），文字逐字保留；4.1–4.3 旧代码块与旧讲解逐字保留并置于译文之后；五节（含“补充：可直接传给LDA的小语料”）、七节 1–6 条、八节旧模板、九节旧练习、十节旧术语速览与完成检查、十一节旧验证记录与 MIT 许可块均逐字保留；七节新增第 7–10 条为原文失败模式/边界段落的译述。本次未运行任何代码、下载或 API 调用。

原文 Further Reading 部分的中译：

- Blei、Ng、Jordan（2003），《Latent Dirichlet Allocation》——LDA 论文。
- Grootendorst（2022），《BERTopic: Neural topic modeling with a class-based TF-IDF procedure》——BERTopic 论文。
- Röder、Both、Hinneburg（2015），《Exploring the Space of Topic Coherence Measures》——提出 c_v 等主题一致性度量族的论文。
- BERTopic 文档（英文原版 documentation）——生产级参考，示例出色。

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
