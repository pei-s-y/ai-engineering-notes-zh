# 07：词性标注与句法分析——MFT、HMM和依存树

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/05-nlp-foundations-to-advanced/07-pos-tagging-parsing) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/07-pos-tagging-parsing/docs/en.md)。原题：POS Tagging and Syntactic Parsing。原课原文一句话导语：“语法一度不受待见。后来每一条 LLM 管线都需要验证结构化抽取，它又回来了。”原文元信息：类型 构建（Build）；语言 Python；前置 第五阶段第 01 课（文本处理）、第二阶段第 14 课（朴素贝叶斯）；时长约 45 分钟。

## 零、初学者先读：给每个词贴上"词性标签"，再看它们谁管谁

> 2026-11-06 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。本课还第01课的债：词形还原需要知道 running 是动词才能还原成 run（[第01课](<01：文本处理——分词、词干提取与词形还原.md>)8.2 节不传词性函数时 were、running 全被当名词）；[第06课](<06：命名实体识别——BIO、规则、CRF与神经模型.md>)给词贴实体标签，本课贴的是语法标签，并进一步建句法树。

### 0.1 先理解这一课在做什么

两个任务，别混为一谈：

1. **词性标注（POS tagging）**：给每个 token 一个语法类别——The/DET、cats/NOUN、were/AUX、running/VERB。
2. **句法分析（syntactic parsing）**：恢复句子的结构——谁修饰谁、哪个动词支配哪些词（依存树）。贴完词性不会自动得到树。

词性标注为什么不能"查词典"了事：同一个词在不同句子里词性不同。time flies（时光飞逝）里 flies 是动词；fruit flies（果蝇）里 flies 是名词。词典给不出答案，答案在上下文里。本课两级方案：

- **MFT（最常见标签）**：给每个词记训练中最常出现的词性，逐词查表。像只看个人档案不看现场——档案说 flies 多半是动词，就永远标动词。
- **HMM**：在档案之外还看"排队顺序"——DET 后面跟 NOUN 很常见、跟 VERB 很罕见。前一个标签参与决定当前标签。

0.3 用两个词的句子把"MFT 怎么错、HMM 怎么扳回来"手算一遍。

### 0.2 本课术语先翻成白话

- POS（part of speech，词性）=名词、动词、形容词这类语法类别
- 标签集（tagset）=一套词性符号约定。**PTB**（Penn Treebank）是英语细标签：NN 单数名词、NNS 复数、VBD 过去式，约 36 个；**UD**（Universal Dependencies）是跨语言粗标签：NOUN、VERB、AUX，17 个
- MFT（most frequent tag，最常见标签）=每词取训练中最频标签的基线
- HMM（hidden Markov model，隐马尔可夫模型）=标签序列的生成模型：先按转移概率走标签，再按发射概率吐词
- 转移（transition）P(t_i|t_{i−1})=前一标签是它时当前标签的概率（衔接信息）
- 发射（emission）P(w_i|t_i)=标签是这个时吐出这个词的概率（词典信息）
- Viterbi（维特比）=在"位置×标签"的格子里做动态规划，找整句联合分数最高的标签路径
- 平滑（smoothing）=给没数到的计数加小数，避免概率为 0
- 成分句法（constituency parsing）=NP/VP/PP 短语层层嵌套成树
- 依存句法（dependency parsing）=每个词有一个支配词（head），边带关系名（dependent）
- root（根）=整句的根节点，通常是主要动词
- BOS / EOS=句首/句尾的虚拟哨兵标签，让转移概率在边界处也能统一处理
- 混淆/OOV 准确率=评估词性标注器的两个切面：标签之间的混淆矩阵；词表外词（训练没见过的词）上的准确率——OOV 才是拉开模型差距的地方

### 0.3 用小数字走一遍

两个词的句子：tokens = ["the", "flies"]，语境是"这些果蝇"（the flies），正确标签 DET NOUN。

**第一步：MFT 查表。** 训练语料里 the 每次都是 DET；flies 标了 6 次 VERB（time flies 之类）、4 次 NOUN（fruit flies 之类）。MFT 的规则是"谁多选谁"：flies→VERB。输出 DET VERB——**错**。错因：MFT 只看单词档案，完全不看当前句子里前后是谁。

**第二步：HMM 补上衔接信息。** 两张训练数出的表（假设值）：

~~~text
发射（各标签吐出 flies 的概率）：P(flies|VERB)=0.6   P(flies|NOUN)=0.4
转移（前一标签是 DET 时）：    P(VERB|DET)=0.01   P(NOUN|DET)=0.6
~~~

单看发射，VERB 确实更高（0.6 > 0.4）——MFT 错得"有道理"。但 the 已定为 DET，比较两条路径的联合概率：

~~~text
DET→VERB：0.01 × 0.6 = 0.006
DET→NOUN：0.6 × 0.4 = 0.24   ← 胜出（40 倍）
~~~

**DET 的转移把天平扳向 NOUN**——冠词后面跟名词常见、跟动词罕见，这条衔接知识是 MFT 没有的。取对数后即 −5.12 对 −1.43，把乘法换加法、结论不变，这正是正文 Viterbi 用的形式。Viterbi 做的事：把这种"两条路比一比"在每个位置对所有标签组合系统做一遍——格子 V[i][j] 存"到词 i 且标签 j 的最优分数"，back 存最优前驱，终点取最大后回溯——不是每步贪心。

以上是用于理解的算例，不是新增的训练或性能实测（数字已用本机 Python 复核，乘法可纸笔验证）。

### 0.4 怎样连接到正文代码

四个分段对应四步：train_mft / predict_mft（4.1，统计每词最频标签与全局默认标签）→ train_hmm / log_prob / viterbi（4.2，先数转移与发射两张计数表，再在 (T,K) 分数格上动态规划）→ 4.3 讨论现代模型差异 → 4.4 依存句法与 spaCy 管线（pos_/tag_/dep_/head 四个属性）。第五节的最小例子里 MFT 与 HMM 输出恰好相同（样本太少），要看出差别得换 0.3 这类歧义句。

一个提醒：原课约 85%（MFT）与约 93%（HMM）的 Brown 语料准确率是"原课参考"数值，不是本机实测；标签集、划分方式与 OOV 比例都会移动这两个数。

### 0.5 理解检查（含参考答案）

**问题1：** MFT 对 "the flies" 输出什么？为什么？

**参考答案：** DET VERB。flies 在训练里 6 次标 VERB、4 次 NOUN，MFT 对每个词独立取最频标签、不看上下文；6>4 所以永远输出 VERB。

**问题2：** HMM 的两张表各回答什么问题？0.3 里是哪张表纠正了 MFT？

**参考答案：** 发射表 P(w|t) 回答"这个标签下会吐出这个词吗"（词典信息）；转移表 P(t_i|t_{i−1}) 回答"标签之间怎么衔接"（语法信息）。0.3 里发射其实偏向 VERB，是转移 P(NOUN|DET)=0.6 把结果扳成 NOUN。

**问题3：** Viterbi 与"逐词挑最优"差在哪？

**参考答案：** 逐词/每步贪心只保留当前最高分，可能因局部最优错过全局最优；Viterbi 在每个位置为每个标签保留"到此为止的最优前驱"，终点取最大后回溯，保证整条路径联合分数最高。

能解释这个小例后，继续阅读下文"核心概念与推导"。

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

第 01 课承诺过：词形还原需要一个词性标签。如果不知道 `running` 是动词，词形还原器就无法把它还原成 `run`；如果不知道 `better` 是形容词，就无法把它还原成 `good`。

这个承诺背后藏着一整个子领域。词性标注（part-of-speech tagging）为每个词指定语法类别。句法分析（syntactic parsing）恢复句子的树结构：哪个词修饰哪个词，哪个动词支配哪些论元。古典 NLP（classical NLP）花了二十年打磨这两件事。随后，深度学习把它们压扁成预训练 transformer 之上的一个 token 分类任务，研究社区就此转向别处。

应用社区并没有转向。每一条结构化抽取管线在底层仍然在用词性标注和依存树。LLM 生成的 JSON 会按语法约束被校验。问答系统用依存分析来分解查询。机器翻译质量评估器会检查句法树的对齐情况。

值得学。本课介绍标签集、基线模型，以及那个“你该停止从零实现、直接去调 spaCy”的分界点。

（补充，既有概括保留）

上一课文本处理需要知道词在当前句子中的角色。本课分别研究“每词是什么词性”和“词与词怎样形成句法关系”。这两项不是同一个任务：给词贴NOUN/VERB标签，并没有自动得到依存树。

## 二、核心概念与推导

原文 The Concept 一节没有 ### 小节，以下按原文段落顺序整理为 2.1、2.2；原文示例与两张原文插图放在对应位置，旧笔记二节的补充逐段归位到相应小节，旧 2.9 顺延为 2.3 保留在末尾。

### 2.1 词性标注与两套标签集：PTB 与 UD

原文：**词性标注（POS tagging）**为每个 token 标上一个语法类别。**Penn Treebank（PTB）**标签集是英语的默认选择。它有 36 个标签，其中一些区分在普通读者眼里相当琐碎：`NN` 单数名词、`NNS` 复数名词、`NNP` 单数专有名词、`VBD` 动词过去式、`VBZ` 动词第三人称单数现在时，等等。**Universal Dependencies（UD）**标签集更粗（17 个标签），而且与语言无关；它已成为跨语言工作的默认选择。

原文示例（词与标签以斜杠相连）：

```text
The/DET cats/NOUN were/AUX running/VERB at/ADP 3pm/NOUN ./PUNCT
```

（补充，既有内容保留）

PTB是英语细粒度标签，如NN、NNS、VBD；UD提供17个粗粒度类别，如NOUN、VERB、AUX。PTB常说36个主要词性标签，实际还可能包含标点和特殊标签，不要把标签数量当所有工具都相同。

（补充 2026-11-06）两套标签集的选择可以对照成表：

| | PTB（Penn Treebank） | UD（Universal Dependencies） |
|---|---|---|
| 粒度 | 细：NNS 区分复数、VBD 区分过去式 | 粗：一律 NOUN、VERB |
| 数量 | 约 36 个主要标签+标点特殊标签 | 17 个 |
| 设计目标 | 英语本土语料标注 | 跨语言统一，方便多语迁移 |
| 典型场景 | 英文遗留管线、需要词形细节 | 多语种项目、依存树库 |

同一个词在两套下的"分辨率"不同：cats 在 PTB 是 NNS（复数）、在 UD 是 NOUN——词形细节被故意抹掉，换来"名词"这个概念在英语和日语里标签相同。spaCy 里 token.tag_ 是细标签、token.pos_ 是粗标签（4.4 的输出两列都有），下游要形态细节读 tag_、要跨语对齐读 pos_。

### 2.2 句法分析：成分句法与依存句法

原文：**句法分析（syntactic parsing）**产出一棵树。主要有两种风格：

- **成分句法分析（constituency parsing）。** 名词短语、动词短语、介词短语层层嵌套。输出是一棵以非终结类别（NP、VP、PP）为内部节点、以词为叶子的树。
- **依存句法分析（dependency parsing）。** 每个词都有一个它所依赖的中心词（head），并带一个语法关系标签。输出是一棵每条边都是 (head, dependent, relation) 三元组的树。

原文：依存句法分析在 2010 年代胜出，因为它能干净地跨语言泛化，尤其是在词序自由的语言上。

原文示例（依存关系，每条一行）：

```text
running is ROOT
cats is nsubj of running
were is aux of running
at is prep of running
3pm is pobj of at
```

（原文插图 `pos-tagger`：每个 token 都会被贴上一个语法类别；标注器从左到右扫过句子，把 DET、NOUN、AUX、VERB、ADV 这些标签逐个“落”到词上，这些标签正是词形还原器和依存分析器接下来要读的东西。）

（原文插图 `dependency-arcs`：依存分析从每个词画出一条指向其中心词的带标签弧——“running”是根，“cats”是它的主语，“were”是它的助动词，介词短语挂在它下面；每条边都是一个 (head, dependent, relation) 三元组。）

（补充，既有内容保留）

成分句法把NP/VP/PP等短语嵌套成树；依存句法用head→dependent并附关系名。root有特殊根约定；其他词通常有一个head。spaCy的关系名不一定与某份UD树库完全一致。

（补充 2026-11-06）用 4.4 那句 "The cats were running at 3pm." 把依存边画成文字版（读法：左边的词是 dependent，──关系──▶ 指向 head）：

~~~text
The   ──det───▶ cats
cats  ──nsubj─▶ running      （主语）
were  ──aux───▶ running      （助动词）
running ◀── ROOT             （全句唯一的根）
at    ──prep──▶ running
3pm   ──pobj──▶ at           （介词宾语，挂在 at 下）
.     ──punct─▶ running
~~~

两条结构约束：除 root 外每个词恰好一个 head（否则不是树）；全句恰一个 root（通常是主要动词）。注意 3pm 挂在 at 下面而不是 running 下面——介词宾语归介词管。这就是著名的"介词附着"问题：换一句话归属就可能变（see the bird with the telescope 里 with 短语挂 bird 还是挂 see，意思完全不同），它是句法分析器的经典考题，也是下游抽取规则常错的地方。

### 2.3 用一个小例子把概念串起来（补充）

在小语料中the常标DET、cat常标NOUN、runs常标VERB，MFT对三个词独立查表。HMM还比较DET→NOUN→VERB这条路径：把log初始转移、各词发射和相邻转移相加；Viterbi保存每个位置/标签最优分数和回溯指针。表格位置是词，状态是标签，不要把Viterbi当成“逐词选最频标签”。

## 三、操作前准备

原文 Build It 一节开头没有单独的环境或前置说明，直接从 Step 1 的代码开始；下面保留旧笔记的准备工作与输入约定。

MFT与HMM只需Counter/defaultdict/math；spaCy需安装库和语言管线：
~~~bash
python -m pip install spacy
python -m spacy download en_core_web_sm
~~~
训练输入是[(tokens,tags),...]，每句两列表必须等长。原文zip会静默截断长度不一致输入，应在喂数据前断言检查。空训练集和空测试句没有被原函数完善处理。

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：最常见词性基线（MFT）

原文导语：能用就行、最笨的那个词性标注器：对每个词，预测它在训练中出现次数最多的那个标签。

原文代码（旧笔记块，含中文注释，逐字保留）：

~~~python
from collections import Counter, defaultdict


# 统计每个小写词的最多标签，以及全局多数标签。
def train_mft(train_examples):
    word_tag_counts = defaultdict(Counter)
    all_tags = Counter()
    for tokens, tags in train_examples:
        for token, tag in zip(tokens, tags):
            word_tag_counts[token.lower()][tag] += 1
            all_tags[tag] += 1
    word_best = {w: c.most_common(1)[0][0] for w, c in word_tag_counts.items()}
    default_tag = all_tags.most_common(1)[0][0]
    return word_best, default_tag


# 未知词使用全局默认类，不读取句子上下文。
def predict_mft(tokens, word_best, default_tag):
    return [word_best.get(t.lower(), default_tag) for t in tokens]
~~~

原文：在 Brown 语料上，这个基线能拿到约 85% 的准确率。不算好，但任何正经模型都不应该低于这个地板。

（补充，既有内容保留）

train_mft统计词→标签计数并返回word_best与default_tag；predict_mft按词查表，不看上下文。小写化会丢部分专名线索。原文Brown约85%只能作参考，标签集、划分和OOV比例都会影响数值。

MFT为每个小写词记训练中最多的标签，未见词返回全局多数类。HMM同时利用转移P(t_i|t_(i−1))与发射P(w_i|t_i)，用Viterbi寻找整句最大联合分数，不是每步贪心。

（补充 2026-11-06）MFT 的失败有一批经典歧义词，见一个就想到它：

~~~text
book：I bought a book（NOUN 名词）/ I will book a table（VERB 动词）
can：I can go（AUX 助动词）/ a can of soup（NOUN 名词）/ to can food（VERB）
saw：I saw the movie（VERB 过去式）/ the saw（NOUN 锯子，前面有 the 就该是名词）
~~~

MFT 对这类词几乎必错——只认最频标签、不看现场。HMM 能靠相邻标签纠一部分：the 后面接 NOUN 的概率远高于接 VERB，"the saw" 因此能标对。但 bigram HMM 只看得到紧邻的前一个标签，证据若在更远处（I saw the movie 的主语 I 隔了几个词）就够不着了。这个"看多远"的缺口，正是 CRF（任意特征窗口）与 BiLSTM/Transformer（全句上下文）各自改进的方向；零节 0.3 的 "the flies" 手算演示的就是"相邻标签扳回全局"这件事。

### 4.2 第 2 步：bigram HMM 标注器——HMM训练与Viterbi解码

原文导语：对序列的联合概率建模（原文以未标语言的代码块给出）：

```text
P(tags, words) = prod P(tag_i | tag_{i-1}) * P(word_i | tag_i)
```

关键公式（译为 LaTeX 显示公式）：

$$
P(\text{tags}, \text{words}) = \prod_i P(\text{tag}_i \mid \text{tag}_{i-1}) \cdot P(\text{word}_i \mid \text{tag}_i)
$$

公式解读：这里 $\text{tags}$ 是整条标签序列 $t_1,\dots,t_n$（原文写作 tag_i），$\text{words}$ 是整条词序列 $w_1,\dots,w_n$（原文写作 word_i），$\prod_i$ 是对每个位置 $i$ 连乘。原课把序列的联合概率拆成两个因子：$P(\text{tag}_i \mid \text{tag}_{i-1})$ 是转移概率——给定前一个标签时当前标签的概率；$P(\text{word}_i \mid \text{tag}_i)$ 是发射概率——给定当前标签时吐出当前词的概率。白话：整句的概率 = 每一步“标签怎么接龙”×“这个标签吐出这个词”连乘起来。取对数后连乘变连加，这正是下面 `log_prob` 与 `viterbi` 都在对数空间里算的原因。

原文：两张表：转移概率（给定前一个标签时的当前标签）、发射概率（给定标签时的词）。两者都用计数加 Laplace 平滑（Laplace smoothing）来估计。用 Viterbi 解码（在标签格上的动态规划）。

Viterbi 递推（按原课 Step 2 的 `viterbi` 代码逐行转写）：

$$
\begin{aligned}
V[0][j] &= \log P(\text{<BOS>} \to t_j) + \log P(w_0 \mid t_j), \qquad \text{back}[0][j] = 0\\
V[i][j] &= \max_{k}\big(V[i-1][k] + \log P(t_k \to t_j)\big) + \log P(w_i \mid t_j)\\
\text{back}[i][j] &= \arg\max_{k}\big(V[i-1][k] + \log P(t_k \to t_j)\big)
\end{aligned}
$$

公式解读：$i$ 是词的位置（$0 \le i < n$），$j$ 是当前位置标签在 `tags_list` 里的下标，$k$ 是前一位置标签的下标。$V[i][j]$ 表示“读到第 $i$ 个词、当前标签为 $t_j$ 时到这一步为止最高的对数分数”；$\text{back}[i][j]$ 记录这个最高分是从哪个前驱标签 $k$ 转移来的。第一行是初始化：BOS 转移加第一个词的发射；第二、三行是递推：在所有前一标签里挑 $V[i-1][k] + \text{转移} + \text{发射}$ 最大的那个；最后在 $V[n-1][j]$ 上取最大作为终点，再沿 `back` 逐格回溯出整条标签路径。对应到代码：`tr` 是 $\log P(t_k \to t_j)$，`em` 是 $\log P(w_i \mid t_j)$，分母里的 `alpha * (len+1)` 就是 Laplace 平滑。

原文代码（旧笔记块，含中文注释，逐字保留）：

~~~python
import math


# 这里只累计转移与发射计数，alpha在解码平滑时生效。
def train_hmm(train_examples, alpha=0.01):
    transitions = defaultdict(Counter)
    emissions = defaultdict(Counter)
    tags = set()
    vocab = set()

    for tokens, ts in train_examples:
        prev = "<BOS>"
        for token, tag in zip(tokens, ts):
            transitions[prev][tag] += 1
            emissions[tag][token.lower()] += 1
            tags.add(tag)
            vocab.add(token.lower())
            prev = tag
        transitions[prev]["<EOS>"] += 1

    return transitions, emissions, tags, vocab


# 给定计数表和显式分母，返回加alpha平滑的对数概率。
def log_prob(table, given, key, smooth_denom, alpha):
    return math.log((table[given].get(key, 0) + alpha) / smooth_denom)


# 对标签格做动态规划；原版未把EOS转移加入最终选路。
def viterbi(tokens, transitions, emissions, tags, vocab, alpha=0.01):
    tags_list = list(tags)
    n = len(tokens)
    V = [[0.0] * len(tags_list) for _ in range(n)]
    back = [[0] * len(tags_list) for _ in range(n)]

    for j, tag in enumerate(tags_list):
        em_denom = sum(emissions[tag].values()) + alpha * (len(vocab) + 1)
        tr_denom = sum(transitions["<BOS>"].values()) + alpha * (len(tags_list) + 1)
        tr = log_prob(transitions, "<BOS>", tag, tr_denom, alpha)
        em = log_prob(emissions, tag, tokens[0].lower(), em_denom, alpha)
        V[0][j] = tr + em
        back[0][j] = 0

    for i in range(1, n):
        for j, tag in enumerate(tags_list):
            em_denom = sum(emissions[tag].values()) + alpha * (len(vocab) + 1)
            em = log_prob(emissions, tag, tokens[i].lower(), em_denom, alpha)
            best_prev = 0
            best_score = -1e30
            for k, prev_tag in enumerate(tags_list):
                tr_denom = sum(transitions[prev_tag].values()) + alpha * (len(tags_list) + 1)
                tr = log_prob(transitions, prev_tag, tag, tr_denom, alpha)
                score = V[i - 1][k] + tr + em
                if score > best_score:
                    best_score = score
                    best_prev = k
            V[i][j] = best_score
            back[i][j] = best_prev

    last_best = max(range(len(tags_list)), key=lambda j: V[n - 1][j])
    path = [last_best]
    for i in range(n - 1, 0, -1):
        path.append(back[i][path[-1]])
    return [tags_list[j] for j in reversed(path)]
~~~

原文：bigram HMM 在 Brown 上能到约 93% 的准确率。从 85% 到 93% 的这一跃主要来自转移概率——模型学会了 `DET NOUN` 很常见、`NOUN DET` 很罕见。

（补充，既有内容保留）

train_hmm返回的是计数表，alpha真正用于log_prob与解码分母。加平滑后未见词给出非零发射分数。V是(T,K)分数格，back存前驱编号。原文训练了EOS转移却在最后选路径时没有加终止概率；这不是完整包含结束状态的序列似然。tags由set转列表，平局时结果可能受顺序影响。

$$
P(\text{tags}, \text{words}) = \prod_i P(\text{tag}_i \mid \text{tag}_{i-1}) \cdot P(\text{word}_i \mid \text{tag}_i)
$$

Viterbi递推：当前位置某标签的最佳分数=所有前一标签候选中“前一最佳分数+转移对数概率”的最大值，再加当前发射对数概率；back记录最优前驱，最后回溯。训练计数不是解码结果。

（补充 2026-11-06）把零节 0.3 的两词例子排成 Viterbi 格子（行=词、列=标签、格子里存 log 分数，数值对应 0.3 的假设概率）：

~~~text
             DET                                NOUN
the      log P(DET|BOS)+log P(the|DET)      log P(NOUN|BOS)+log P(the|NOUN)（很低）
flies    max_prev [V[0][prev]+log P(DET|prev)]
                                          + log P(flies|DET)（很低）
                                          max_prev [V[0][prev]+log P(NOUN|prev)] + log P(flies|NOUN) ← 最优
~~~

填第二行任一格时，"max_prev"要在前一行的所有标签里挑出最优前驱，把它的分数加转移进来——这就是正文"所有前一标签候选取最大"的具体动作。终点在 NOUN 列取最大，back 里存的指针逐格指回 DET，回溯得到 DET NOUN。对比每步贪心：贪心在第一行就只留一个活口，第二行没得比；Viterbi 每列都保留"到此为止的最优"，所以不会因局部最优锁死整句。

### 4.3 第 3 步：为什么现代标注器能赢过它——理解现代模型的差异

原文：转移概率加发射概率都是局部的。它们抓不住 `saw` 在 “I bought a saw” 里是名词、在 “I saw the movie” 里是动词这件事。一个能使用任意特征（后缀、词形、前后词、词本身）的 CRF 能到约 97%。BiLSTM-CRF 或 transformer 能到约 98% 以上。

原文：这个任务的天花板由标注者之间的分歧决定。在 Penn Treebank 上，人类标注者大约有 97% 的时间意见一致。超过 98% 的模型，很可能是在过拟合测试集。

（补充，既有内容保留）

CRF可混合上下文特征；BiLSTM或Transformer提供更广泛上下文。原文说HMM完全不能对saw消歧过于绝对：它能利用局部序列统计，只是表示受限。原文把超过98%直接判断为测试集过拟合也不成立，需要具体评测协议。

### 4.4 第 4 步：依存句法分析草图——依存句法与现成管线

原文：从零实现完整依存句法分析超出本课范围；教科书里的标准讲法在 Jurafsky 与 Martin 的书中。需要知道的两个古典家族：

- **基于转移（transition-based）** 的分析器（arc-eager、arc-standard）行为像移进-归约（shift-reduce）分析器：它们读入 token，把 token 移进（shift）栈，再施加创建依存弧的归约（reduce）动作。贪心解码很快。经典实现是 MaltParser。现代神经版本：Chen 与 Manning 的基于转移的分析器。
- **基于图（graph-based）** 的分析器（Eisner 算法、Dozat-Manning 双仿射）给每一条可能的中心词-依存词边打分，再选出最大生成树。更慢，但更准。

原文：对大多数应用工作，直接调用 spaCy 就好（原课代码；旧笔记已有同样的代码块，按旧块原样保留）：

~~~python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The cats were running at 3pm.")
for token in doc:
    print(f"{token.text:10s} tag={token.tag_:5s} pos={token.pos_:6s} dep={token.dep_:10s} head={token.head.text}")
~~~

原文输出（旧笔记块原样保留）：

~~~text
The        tag=DT    pos=DET    dep=det        head=cats
cats       tag=NNS   pos=NOUN   dep=nsubj      head=running
were       tag=VBD   pos=AUX    dep=aux        head=running
running    tag=VBG   pos=VERB   dep=ROOT       head=running
at         tag=IN    pos=ADP    dep=prep       head=running
3pm        tag=NN    pos=NOUN   dep=pobj       head=at
.          tag=.     pos=PUNCT  dep=punct      head=running
~~~

原文：从下往上读 `dep` 这一列，句子的语法结构就自然浮出来了。

（补充，既有内容保留）

transition-based通过栈/缓冲区和动作建边；graph-based给候选边打分后进行带树约束的解码。Eisner常用于投射树的动态规划，不应把所有图方法都描述成同一种最大生成树算法。原课没有从零实现parser，下面spaCy调用才是这一步可运行代码。

## 五、把代码运行起来：补充入口与检查

标准库最小练习：
~~~python
train_examples = [
    (["the", "cat", "runs"], ["DET", "NOUN", "VERB"]),
    (["the", "dog", "runs"], ["DET", "NOUN", "VERB"]),
    (["a", "dog", "sleeps"], ["DET", "NOUN", "VERB"]),
]
word_best, default_tag = train_mft(train_examples)
print(predict_mft(["the", "cat", "sleeps"], word_best, default_tag))
transitions, emissions, tags, vocab = train_hmm(train_examples)
print(viterbi(["the", "cat", "sleeps"], transitions, emissions, tags, vocab))
~~~
两者在这个简单例子都应得到DET/NOUN/VERB；这不说明HMM没有用，只说明样本不够区分模型能力。再换歧义词或OOV句子并记录变化。

原文HMM访问tokens[0]，空句会出错；外围调用前先做输入检查。若要严格复现平局，可在补充版本中将tags_list排序，并明确这与原版的差别。

## 六、Use It：使用现成工具

原文导语：每一个生产级 NLP 库都把词性标注器和依存分析器作为标准管线的一部分一并提供。

- **spaCy**（`en_core_web_sm` / `md` / `lg` / `trf`）。快、准，并与分词、命名实体识别（NER）、词形还原集成在一起。`token.tag_`（Penn 标签）、`token.pos_`（UD 标签）、`token.dep_`（依存关系）。
- **Stanford NLP（stanza）**。Stanford 的 CoreNLP 后继者。在 60 多种语言上达到最先进水平。
- **trankit**。基于 transformer，UD 准确率不错。
- **NLTK**。`pos_tag`。可用、慢、比较老。用于教学没问题。

### 6.1 在 2026 年它仍然重要的地方

原文：**词形还原。** 第 01 课需要词性才能正确做词形还原。一直如此。

原文：**从 LLM 输出中做结构化抽取。** 校验生成的句子是否遵守语法约束（例如主谓一致、必需的修饰语）。

原文：**方面级情感分析（Aspect-based sentiment）。** 依存分析告诉你哪个形容词修饰哪个名词。

原文：**查询理解（Query understanding）。** “movies directed by Wes Anderson starring Bill Murray” 通过句法分析被分解成结构化约束。

原文：**跨语言迁移。** UD 标签和依存关系与语言无关，因此能对新语言做零样本的结构化分析。

原文：**低算力管线。** 如果你没法部署 transformer，词性 + 依存分析 + 地名词典（gazetteer）能把你送得远得惊人。

（补充，既有内容保留）

spaCy示例显示text、tag_、pos_、dep_与head.text。列出的是原课参考，不保证模型版本对3pm切分完全相同。Stanza、Trankit、NLTK是其他候选，不应仅凭工具名宣称最高准确率。句法分析可辅助方面情感、查询分解和抽取，但不是所有LLM系统内部都一定调用parser，也不能仅凭语法树验证事实正确。

## 七、失败模式、原文边界与工程注意

1. 词形还原是否必须POS取决于lookup/rule等模式，原文的Always过于绝对。
2. 句法不等于语义；修饰归属、介词附着和被动语态会造成抽取错误。
3. 一棵依存树并不自动输出完整主谓宾：并列、零主语、被动结构都要额外规则。
4. 训练/测试要按句子或文档划分，不能把同句token随机拆到两边。
5. 对精度和参考85/93/97/98的比较，要统一标签集和预处理；不要给自己实验预写结论。

原文失败模式与边界（续编条目）：

6. **一词多性：局部概率抓不住。** 原文 Step 3 指出，转移加发射概率都是局部的，它们抓不住 `saw` 在 “I bought a saw” 里是名词、在 “I saw the movie” 里是动词。CRF 用任意特征（后缀、词形、前后词、词本身）约 97%，BiLSTM-CRF 或 transformer 约 98% 以上（原课参考）。
7. **标注者分歧设下的天花板。** 原文 Step 3 指出，这个任务的天花板由标注者之间的分歧决定：在 Penn Treebank 上人类标注者约 97% 的情况意见一致；超过 98% 的模型很可能是在过拟合测试集（原课参考）。
8. **从零写分析器超出本课范围。** 原文 Step 4 明说完整依存句法分析从零实现不在范围内，标准教科书讲法见 Jurafsky 与 Martin；对大多数应用工作，直接调用 spaCy。

## 八、Ship It：本课可复用的中文检查模板

原文说明：保存为 `outputs/skill-grammar-pipeline.md`——一份用来为给定下游 NLP 任务设计古典词性 + 依存管线的技能文件。原文正文如下（英文原块原样保留）：

```markdown
---
name: grammar-pipeline
description: Design a classical POS + dependency pipeline for a downstream NLP task.
version: 1.0.0
phase: 5
lesson: 07
tags: [nlp, pos, parsing]
---

Given a downstream task (information extraction, rewrite validation, query decomposition, lemmatization), you output:

1. Tagset to use. Penn Treebank for English-only legacy pipelines, Universal Dependencies for multilingual or cross-lingual.
2. Library. spaCy for most production, stanza for academic-grade multilingual, trankit for highest UD accuracy. Name the specific model ID.
3. Integration pattern. Show the 3-5 lines that call the library and consume the needed attributes (`.pos_`, `.dep_`, `.head`).
4. Failure mode to test. Noun-verb ambiguity (`saw`, `book`, `can`) and PP-attachment ambiguity are the classical traps. Sample 20 outputs and eyeball.

Refuse to recommend rolling your own parser. Building parsers from scratch is a research project, not an application task. Flag any pipeline that consumes POS tags without handling lowercase/uppercase variants as fragile.
```

原文技能文件正文的中译：

```text
---
name: grammar-pipeline
description: 为下游 NLP 任务设计一条古典的词性标注 + 依存句法管线。
version: 1.0.0
phase: 5
lesson: 07
tags: [nlp, pos, parsing]
---

给定一个下游任务（信息抽取、改写校验、查询分解、词形还原），你输出：

1. 要用的标签集。只做英语的遗留管线用 Penn Treebank；多语言或跨语言用 Universal Dependencies。
2. 库。大多数生产场景用 spaCy，学术级多语言用 stanza，想要最高 UD 准确率用 trankit。写出具体的模型 ID。
3. 集成方式。给出调用该库并消费所需属性（`.pos_`、`.dep_`、`.head`）的那 3—5 行代码。
4. 要测试的失败模式。名词-动词歧义（`saw`、`book`、`can`）和介词短语（PP）附着歧义是经典陷阱。抽 20 条输出用眼睛看一遍。

拒绝建议你自己从头写分析器。从零构建分析器是一个研究项目，不是应用任务。任何消费词性标签却不处理大小写变体的管线，一律标记为脆弱。
```

（补充，既有内容保留）

下面是原课 Ship It 的中文学习版，直接保存在本篇，不另外创建输出文件。原文中的固定样本数禁令、性能保证等，只能作为待验证建议，不能当作普遍定律。

~~~markdown
为下游任务选择PTB或UD标签体系、语言模型与依存属性；给出如何消费pos_/dep_/head的调用；测试saw/book/can歧义与介词附着，抽查20例；说明标注模型错误和抽取规则错误怎样分开统计，不把参考准确率写成本机实测。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译：

1. **（Easy）** 在一个小型已标注语料（例如 NLTK 的 Brown 子集）上使用最常见标签基线，在留出句子上测量准确率。验证约 85% 的结果。
2. **（Medium）** 训练上面的 bigram HMM，报告逐标签的精确率/召回率。HMM 最容易混淆的是哪些标签？
3. **（Hard）** 用 spaCy 的依存分析从 1000 句样本中抽取主-谓-宾三元组。在 50 条人工标注的三元组上评估。记录抽取失败的地方（常见的是被动语态、并列结构和省略的主语）。

（补充，既有练习与验收标准保留）

1. Easy：在Brown子集用留出句评估MFT，报告整体与OOV准确率，约85%只作参考。
2. Medium：训练HMM，计算逐标签P/R与混淆，说明EOS和未知词处理约定。
3. Hard：从1000句依存树中抽主谓宾，在50条人工标注上核对。单列被动、并列和省略主语失败案例，不能只展示挑选的成功例子。

## 十、术语与完成标准

原课 Key Terms 表（5 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 词性标签（POS tag） | “词的类别” | 语法类别。PTB 有 36 个；UD 有 17 个。 |
| Penn Treebank | “标准标签集” | 英语专用。对动词时态和名词单复数区分得很细。 |
| Universal Dependencies | “多语言标签集” | 比 PTB 更粗；语言中立；跨语言工作的默认选择。 |
| 依存分析（Dependency parse） | “句子的树” | 每个词有一个中心词，每条边带一个语法关系。 |
| Viterbi | “动态规划” | 在给定发射和转移的情况下，找出概率最高的标签序列。 |

（补充，既有术语速览保留）

POS：词性标签；PTB：英语细粒度标签；UD：跨语言粗标签和依存规范；head/dependent：支配词/依存词；emission/transition：发射/转移；Viterbi：最大分数路径动态规划。

完成检查：

- 能区分词性、成分树与依存树。
- 能解释HMM的计数、平滑、动态规划和回溯。
- 能指出原实现的EOS与空句边界。
- 能把spaCy输出与后续抽取规则连接起来。

## 十一、验证范围与来源许可

2026-12-26 重写记录：按“原文完整翻译＋补充，只多不少”的规范重写本篇（12 个 H2 骨架，H1 沿用旧标题“07：词性标注与句法分析——MFT、HMM和依存树”）。补译内容：篇首原题、原课原文一句话导语与元信息（类型 构建/Build、语言 Python、前置 第五阶段第 01 课（文本处理）与第二阶段第 14 课（朴素贝叶斯）、时长约 45 分钟）；第一节 The Problem 四段逐句全译；第二节 The Concept 按原文段落顺序拆为 2.1（词性标注与 PTB/UD 两套标签集、原文标注示例）、2.2（成分句法与依存句法、依存分析为何在 2010 年代胜出、原文依存示例、两张原文插图 `pos-tagger` 与 `dependency-arcs` 的文字提及）；第四节 Build It 四步的代码前原文导语、原文 HMM 公式（原文以未标语言代码块给出）、代码后原文说明（Brown 约 85%／约 93%、saw 的名词动词歧义、标注者约 97% 一致与 98% 过拟合、transition-based 与 graph-based 两家族、spaCy 输出读法）全部译入；第六节 Use It 四条工具列表与“Where this still matters in 2026”六条全译（建为 6.1）；第七节续编 3 条原文失败模式/边界（一词多性、标注天花板、从零写分析器超出范围）；第八节 Ship It 说明与 `outputs/skill-grammar-pipeline.md` 原文全译（英文原块原样保留并附中译）；第九节 3 道练习完整题面（保留 Easy/Medium/Hard 标注）；第十节 Key Terms 表 5 个术语完整中译；第十一节 Further Reading 4 条中译。公式：共 2 处 LaTeX 显示公式（4.2 节 HMM 序列联合概率、4.2 节 Viterbi 递推），各配一处“公式解读”；Viterbi 递推按原课 `viterbi` 代码逐行转写（初始化、递推、回溯指针），旧笔记 4.2 原有的 $$ HMM 公式块随旧讲解一并保留。旧内容归位（逐字保留）：旧零节整节（含 0.1—0.5）留在零节；旧一节两段作为既有概括放在新一节末标“（补充，既有概括保留）”；旧二节各段按主题归位——PTB/UD 段与标签集对照表并入 2.1，成分/依存段、依存边文字图与介词附着段并入 2.2，原“MFT为每个小写词记训练中最多的标签…”与“MFT 的失败有一批经典歧义词…”并入 4.1，“Viterbi递推…”与 Viterbi 格子文字图并入 4.2，旧 2.9 顺延为 2.3 保留；旧三节、五节原样保留（三节仅增一句说明原文 Build It 无单独前置文字）；旧四节 4.1—4.4 的旧讲解段分别归入新 4.1—4.4，旧围栏代码块（第三节安装命令、4.1 MFT、4.2 HMM、4.4 spaCy 与 spaCy 输出、第五节最小练习、第八节中文模板、第十一节 MIT 许可，以及零节与 4.1、4.2 中的五个 ~~~text 块）全部逐字保留；旧六节补充归入第六节末；旧七节五条原样保留并续编 3 条；旧八节中文模板归入第八节、旧九节三条练习与验收归入第九节、旧十节术语与完成检查归入第十节、旧十一节验证段落与 MIT 许可块逐字保留在第十一节。交叉引用核对：旧 0.4 的“4.1/4.2/4.3/4.4”“第五节”、0.3 的“正文 Viterbi”、旧 2.2 文字图的“4.4”（spaCy 输出仍在新 4.4）在新编号下均仍成立，未改动；原文 Step 3 中“Lesson 09”等跨课引用保持原样。本次未运行代码、未安装或下载任何依赖，仅做文本重写；旧验证记录原样保留。

原文 Further Reading 部分的中译：

- Jurafsky 与 Martin，《Speech and Language Processing》（语音与语言处理）第 8 章与第 18 章——词性标注与句法分析的标准教科书讲法。
- [Universal Dependencies 项目](https://universaldependencies.org/)——每一个多语言分析器都在用的跨语言标签集与树库集合。
- [spaCy 语言特征指南](https://spacy.io/usage/linguistic-features)——`Token` 上暴露的每一个属性的实用参考。
- Chen 与 Manning（2014），《A Fast and Accurate Dependency Parser using Neural Networks》（用神经网络实现快速准确的依存分析器）——把神经分析器带入主流的论文。

原课 Build It 共 4 个分段，相关代码和示例均嵌入本篇；Use It 的代码也保留。正文必要的补充入口会明确标为补充，不冒充原文代码。Python 代码做静态语法检查；含交互提示符、展示输出或占位的片段单独标识，不假装可以直接作为完整脚本运行。具体执行结果以第五节及章节导航的验证记录为准；未执行的训练、下载、外部模型/API 结果不写成实测。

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
