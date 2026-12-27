# 12：文本摘要——TextRank、生成摘要与事实核验

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。
> 2026-11-06 增补「零、初学者先读」与正文概念补充；当日与原课网页版核对，概念细节与课程页一致。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/05-nlp-foundations-to-advanced/12-text-summarization) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/12-text-summarization/docs/en.md)。原题：Text Summarization。原课原文一句话导语：“抽取式系统告诉你文档说了什么。生成式系统告诉你作者想表达什么。不同的任务，不同的陷阱。”原文元信息：类型 动手构建（Build）；语言 Python；前置 第五阶段第 02 课（词袋 + TF-IDF，BoW + TF-IDF）、第五阶段第 11 课（机器翻译，Machine Translation）；时长约 75 分钟。

## 零、初学者先读：摘要的两种做法——挑句子与重写句子

> 2026-11-06 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。第11课把生成机器开进了翻译，本课让它做摘要，同时引入一条不需要训练的路线TextRank；第02课“数词重叠”的老朋友会在这里再次出场。

### 0.1 先理解这一课在做什么

一篇2000词的文章要压成120词（原课情境）。两条路线本质不同：

| | 抽取式（TextRank） | 生成式（BART） |
|---|---|---|
| 做什么 | 给原句打分，挑最重要的几句 | 读懂后用自己的话重写 |
| 像谁 | 拿荧光笔在原文划重点 | 读完复述给你听的人 |
| 输出 | 永远是原文原句，语法必然通顺 | 流畅、可压缩、可改写 |
| 风险 | 划出的句子脱离上下文可能误导 | 可能“顺嘴说错”——捏造事实 |

抽取式是个**排序问题**：句子当节点、词重叠相似度当边，跑一版PageRank（TextRank，Mihalcea & Tarau 2004）给句子排重要度。生成式是**条件生成问题**：第09课那台“读入→逐词写出”的机器，在文档-摘要对上训练（BART）。两条路线的失败模式各配一个：抽取式怕断章取义，生成式怕幻觉——本课用ROUGE量重叠，用事实核验量忠实。

### 0.2 本课术语先翻成白话

- 抽取式摘要 extractive=从原文挑原句
- 生成式摘要 abstractive=重新措辞生成
- TextRank=把句子建图、像PageRank一样迭代传播重要度的排序算法
- 节点／边 node／edge=句子／句子间的相似度
- 阻尼系数 damping=0.85，每轮有15%的分数不沿边走、直接给基础值
- ROUGE-1/2=一元／二元词重叠的指标
- ROUGE-L=最长公共子序列（LCS）版本的ROUGE，词序敏感
- 精确率／召回率／F值=对上了多少／找回来多少／两者的调和平均
- 事实性 factuality=摘要的说法是否被原文支持
- 实体替换 entity swap=John Smith写成John Brown
- 数字漂移 number drift=25,000写成25 million
- 极性翻转 polarity flip=“拒绝”写成“接受”

### 0.3 用小数字走一遍

三句话的TextRank一轮迭代。原文（小写列出的是各自的不同词）：

~~~text
S1: Cats sleep in the sun.       （5个不同词：cats, sleep, in, the, sun.）
S2: Dogs sleep in the rain.      （5个不同词：dogs, sleep, in, the, rain.）
S3: Old cats and old dogs nap.   （5个不同词：old, cats, and, dogs, nap.）
~~~

**第一步：算边（相似度）。** 用正文4.1的公式：交叠词数÷两句词数的对数和。三句都是5个不同词，分母同为log(5+1)+log(5+1)=2×log6≈3.584；S1∩S2共享{sleep, in, the}共3个，S1∩S3共享{cats}共1个，S2∩S3共享{dogs}共1个：

~~~text
        S1      S2      S3
S1     0      0.837   0.279
S2     0.837  0       0.279
S3     0.279  0.279   0
~~~

**第二步：行归一（每句的出边权重和为1）。** S1的两条边是3:1，归一后0.75/0.25；S2同理；S3两条边一样长，各0.5：

~~~text
S1 ─▶ S2: 0.75   S3: 0.25        S3 ─▶ S1: 0.50
S2 ─▶ S1: 0.75   S3: 0.25             S2: 0.50
~~~

**第三步：迭代一轮。** 每句初始1.0分，新分数 = 0.15 + 0.85×(收到的加权和)：

~~~text
S1新 = 0.15 + 0.85×(0.75×1 + 0.50×1) = 0.15 + 0.85×1.25 = 1.2125
S2新 = 0.15 + 0.85×(0.75×1 + 0.50×1) = 1.2125
S3新 = 0.15 + 0.85×(0.25×1 + 0.25×1) = 0.15 + 0.425  = 0.575
~~~

top-2选S1、S2，再按原文顺序排回去。要点：与越多句子共享词，收到的分数越多——S1、S2因为“同伙多”胜出，S3两边各只沾一个词、被甩开。多轮迭代只是把第三步重复到分数不再变化（本机Python已复核全部数字：相似度、归一、一轮更新均与正文4.1代码逐行对应）。

以上是用于理解的算例，不是新增的摘要或评估实测。

### 0.4 怎样连接到正文代码

4.1的三个函数对应0.3的三步：similarity是第一步的交叠/对数公式（注意它不是TF-IDF余弦）；textrank里total_out那行是第二步的行归一，new_scores那行是第三步的更新，ranked.sort()是“恢复原文顺序”；damping=0.85、迭代50轮是PageRank的默认。4.2的summarizer pipeline是生成式路线：facebook/bart-large-cnn只在新闻域可靠。4.3的rouge_scorer给摘要打分，参数顺序是(reference, prediction)。第五节的补充入口给了四句猫狗文章，可以直接跑textrank、对照0.3的机制看输出。

### 0.5 理解检查（含参考答案）

**问题1：** TextRank为什么能“不靠训练”就挑出重要句子？

**参考答案：** 它只依赖“词重叠多的句子互相关联”这个统计事实，用图上的分数传播放大它：与越多句子相连，收到的分数越多——重要度是互相投票投出来的，不需要任何参数学习。

**问题2：** “抽取式摘要永不幻觉”这句话哪里不对？

**参考答案：** 它逐字来自原文，不会捏造原文没有的词；但被选句子可能脱离上下文、断章取义或引用过时内容——不捏造不等于不误导。

**问题3：** ROUGE和BLEU（第11课）都在数n-gram重叠，方向有什么不同？

**参考答案：** BLEU偏精确率（候选里的n-gram有多少在参考中，另用BP防短）；ROUGE偏召回率（参考里的n-gram有多少被找回来）——摘要怕漏重点，翻译怕多废话。

能解释这个小例后，继续阅读下文“核心概念与推导”。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

一篇 2000 词的新闻文章落到你的信息流里。你需要 120 个词把它抓住。你可以从文章里挑出最重要的三句话（抽取式，extractive），也可以用自己的话重写内容（生成式，abstractive）。两者都叫摘要（summarization）。它们是完全不同的问题。

抽取式摘要是一个排序问题。给每个句子打分，返回前 `k` 个。输出永远是合乎语法的，因为它是从原文原样搬来的。风险在于漏掉分布在文章各处的信息。

生成式摘要是一个生成问题。Transformer 以输入为条件产出新文本。输出流畅、有压缩，但可能捏造源文里没有的事实。风险在于自信地编造。

本课把两条路线都建起来，并且连同各自要背的那一种失败模式一起。

（补充，既有概括保留）

摘要可从原文挑句子，也可重新生成措辞。前者是排序，后者是条件生成。两者都可能遗漏重要信息，生成式还可能新增没有依据的事实；抽取式即使逐字复制，也会因脱离上下文而误导。

## 二、核心概念与推导

### 2.1 抽取式：把文章当图，在图上跑 PageRank

（原文插图：`summarization.svg`——抽取式 TextRank 与生成式 Transformer 的对比。）

原文导语：**抽取式（Extractive）。** 把文章看成一个图，节点是句子，边是相似度。在图上跑 PageRank（或类似的东西），按每个句子与其余一切的连接程度来给句子打分。得分最高的句子就是摘要。经典实现是 **TextRank**（Mihalcea 与 Tarau，2004）。

原课在文字里只说了“在句子相似度图上跑 PageRank（或类似的东西）”，并在 4.1 代码里给出更新式；按代码转写为：

$$S(j)=(1-d)+d\sum_{i\neq j}\frac{\mathrm{sim}(i,j)}{\sum_{k\neq i}\mathrm{sim}(i,k)}\,S(i)$$

公式解读：$S(j)$ 是句子 $j$ 的分数；$d$ 是阻尼系数（代码默认 `damping=0.85`）；$i$ 遍历与 $j$ 相连的其他句子；$\mathrm{sim}(i,j)$ 是两句的相似度（4.1 的 `similarity`：词计数交叠数 ÷ 两句不同词数加 1 的对数和）；分母 $\sum_{k\neq i}\mathrm{sim}(i,k)$ 是句子 $i$ 的全部出边之和（代码里的 `total_out`）。整句的意思是：每个句子把自己的分数按出边比例分给邻居，自己只留 $(1-d)$ 的基础分（代码里的 `new_scores = [1 - damping] * n`），反复迭代到分数变化小于 `epsilon` 或到达 `iterations` 轮。0.3 节手算的一轮迭代（0.15 + 0.85×…）正是这条式子；原课没有写出符号公式，此式按 4.1 代码转写，未新增数字。

（补充，既有内容保留）

TextRank把句子当节点，词重叠相似度当边，迭代传播重要性；最后选top-k并恢复原文顺序。原代码并非TF-IDF余弦，它用Counter交集计数除以两句独特词数的对数和。

（补充，既有内容保留）

（补充 2026-11-06）**PageRank的“投票”直觉（对照0.3）。** 把每句看成一个网页：相似度是链接，分数是重要度。三个要点：

- 一轮更新=“每人把自己的分数按出边比例分给朋友，再留15%当底薪”——damping=0.85的15%保证孤立节点（谁都不连）也保住0.15的基础分，图不连通也不崩；
- 为什么要迭代：第一轮大家底分相同，投票只反映“连了多少人”；几轮之后朋友的分数本身变高，投出的票更值钱——重要度是逐步收敛出来的；
- 分母取对数是原始TextRank的设计：两句都短时（log值小），同样的交叠占比更高、相似度更大——短句之间的“共享3个词”比长句之间的“共享3个词”更像同伙。

（补充，既有内容保留）

（补充 2026-11-06）**一个必须知道的代码怪癖。** similarity里s.lower().split()不剥标点：句尾的词带着句号进Counter。0.3的例子里特意让所有共享词都出现在非句尾位置，才没被这个坑绊到：

- 若S1以sleep结尾（“sleep.”）而S2句中用sleep，两词不相等、相似度直接少一格；
- 这是教学简化代码的真实边界，工程实现要么先剥标点、要么用带标点处理的分词器（第01课）；
- 同理，孤立节点的0.15是简化处理，完整PageRank会把底薪按全局重新分配。

### 2.2 生成式：在文档—摘要对上微调编码器-解码器

原文导语：**生成式（Abstractive）。** 在文档—摘要对上微调一个 Transformer 编码器-解码器（BART、T5、Pegasus）。推理时，模型读入文档，并通过交叉注意力逐个 token 地生成摘要。Pegasus 尤其使用了一个“间隙句子（gap-sentence）”预训练目标，这让它在不需要多少微调的情况下就非常擅长摘要。

（补充，既有内容保留）

生成摘要如BART需文档—摘要任务训练，输出可压缩和改写，也会发生实体替换、数字漂移、否定翻转及事实捏造。

（补充，既有内容保留）

（补充 2026-11-06）**生成摘要就是第09课的机器换了个数据集。** encoder读文档、decoder逐词写摘要，cross-attention（第10课）每写一个词都能回看原文——所以它的失败模式也是生成式的：训练目标是“像人写的摘要”，不是“忠于原文”，流畅和忠实不是一回事。四类幻觉各有名字，正好构成一张检查清单：

| 幻觉类型 | 原文说 | 摘要说 |
|---|---|---|
| 实体替换 | John Smith | John Brown |
| 数字漂移 | 25,000 | 25 million |
| 极性翻转 | 拒绝了报价 | 接受了报价 |
| 事实捏造 | （没提CEO） | CEO批准了 |

抽取式“按构造”躲开前四类（词都来自原文），但躲不开“断章取义”——被选句子脱离上下文后含义可能反转。所以两条路线最后都要人工或NLI式的事实核验兜底，这一步没有自动指标能完全替代。

（补充，既有内容保留）

（补充 2026-11-06）**什么时候选哪条路线。** 原课的倾向（思路参考，非硬规则）：

- 合规、医疗、法律等“错一句话就是事故”的场景：抽取式更安全——不捏造是构造性保证；
- 新闻、消费内容等重流畅与压缩的场景：生成式+事实核验门；
- 超长输入：先分块再汇总，但跨块重复、指代丢失要单独检查（第六节的提醒）；
- 两条路线都要对照原文核验，只是生成式的核验更不可省——这也是第八节模板要求“未计算的分数不要估成实测”的深层原因。

### 2.3 评估：ROUGE 与最长公共子序列

原文导语：用 **ROUGE**（Recall-Oriented Understudy for Gisting Evaluation，面向召回的摘要评估替代指标）来评估。ROUGE-1 与 ROUGE-2 给一元词与二元词的重叠打分。ROUGE-L 给最长公共子序列打分。越高越好，但 40 ROUGE-L 算“好”，50 算“出色”。每篇论文都三项全报。请使用 `rouge-score` 这个包。

原文只以文字给出这三种定义；按这段文字把 ROUGE-n 写成标准定义式：

$$\text{ROUGE-}n:\quad R=\frac{\sum_{g}\min\left(c_{\text{候选}}(g),\,c_{\text{参考}}(g)\right)}{\sum_{g}c_{\text{参考}}(g)},\qquad P=\frac{\sum_{g}\min\left(c_{\text{候选}}(g),\,c_{\text{参考}}(g)\right)}{\sum_{g}c_{\text{候选}}(g)},\qquad F=\frac{2PR}{P+R}$$

公式解读：$g$ 遍历 n-gram（$n=1$ 即 ROUGE-1，$n=2$ 即 ROUGE-2，原课说“给一元词与二元词的重叠打分”）；$c_{\text{候选}}(g)$ 与 $c_{\text{参考}}(g)$ 分别是 n-gram $g$ 在候选摘要与参考摘要里出现的次数，分子里的 $\min(\cdot)$ 就是截断计数——同一个 n-gram 最多按参考里出现的次数计入重叠；$R$ 的分母是参考的全部 n-gram 数，回答“参考里的内容被找回来了多少”（本节既有补充里的算例：参考 10 个词、生成覆盖其中 7 个 → 召回 0.7）；$P$ 的分母是候选自己的 n-gram 总数，回答“生成的词里有多少是参考也有的”（生成 10 个词、其中 8 个在参考里 → 精确率 0.8）；$F$ 是两者的调和平均（即 `rouge-score` 返回的 fmeasure）。原课只给出文字定义与“越高越好”，此式是按文字转写的常用写法，未新增数字；`rouge-score` 返回的 fmeasure 通常在 0～1，论文里的“40 ROUGE-L”是乘以 100 之后的写法（本节既有概括已说明）。

$$\text{ROUGE-L}:\quad R_{LCS}=\frac{\mathrm{LCS}(X,Y)}{m},\qquad P_{LCS}=\frac{\mathrm{LCS}(X,Y)}{n},\qquad F_{LCS}=\frac{2\,P_{LCS}R_{LCS}}{P_{LCS}+R_{LCS}}$$

公式解读：原课说“ROUGE-L 给最长公共子序列打分”。$\mathrm{LCS}(X,Y)$ 是候选 $X$ 与参考 $Y$ 的最长公共子序列（Longest Common Subsequence）的长度——子序列保持相对顺序，但不要求连续；$m$ 是参考长度、$n$ 是候选长度，分别相除得到召回口径与精确率口径的 LCS 重叠；最后一行是二者的调和平均（此处取等权的 F1 写法；4.3 的代码只打印 fmeasure）。与 ROUGE-1/2 对照：ROUGE-1/2 数“词或二元组出现了几次”，ROUGE-L 数“按顺序能对上多长的一条公共子序列”——词对但顺序乱的重叠要打折，所以原课把它单独列为第三种。

（原文插图 `summarize-collapse`：展示摘要里的“塌缩（collapse）”现象——生成摘要退化为重复或套话式的输出、与原文信息量不匹配的示意。）

（补充，既有内容保留）

ROUGE-1/2看一元/二元重叠，ROUGE-L看最长公共子序列。rouge-score的fmeasure通常0～1，论文中40分常是乘100后的写法。它不是事实正确率。BERTScore、BARTScore、MoverScore、QA/NLI与LLM评审各衡量不同侧面，不是互相保证。

（补充，既有内容保留）

（补充 2026-11-06）**ROUGE怎么读。** 对一句话：参考摘要有10个词、生成摘要覆盖了其中7个→召回0.7（重点漏没漏）；生成了10个词、其中8个能在参考找到→精确率0.8（废话多不多）；fmeasure是两者的调和平均。与BLEU（第11课）对照着记：

- BLEU是精确率家族（候选里的n-gram对上了多少），ROUGE是召回率家族（参考里的内容找回来了多少）——因为摘要的痛点是漏，翻译的痛点是错译和短译；
- ROUGE-L换成“最长公共子序列”再算同样的三件套——子序列保序，词对但顺序乱的重叠要打折；
- “40 ROUGE-L是good、50是exceptional”（原课参考）只是新闻域的量级感，跨领域没有可比性；
- use_stemmer=True是英语协议的一部分，中文等语言无从谈起——第01课的词干化、第04课的子词在这里都派得上用场；
- 最后一句最重要：ROUGE量的是“和参考像不像”，不是“对不对”——一个忠实但换了说法的摘要可以比一个抄对了原文却漏掉关键的摘要分低。

### 2.4 用一个小例子把概念串起来（补充）

四句里若两句都谈cats，图中它们可能互相传递较高权重，TextRank会优先选相关代表句。它返回原句列表，生成摘要则可能改写和合并。选出原句仍可能丢限定条件，生成摘要还可能添未出现事实；所以都应对照来源做事实核验，不能只凭ROUGE高下结论。

## 三、操作前准备

原文 Build It 一节开头没有单独的导语或安装说明，直接进入 Step 1；下面保留旧有的环境准备内容（补充，既有内容保留）。

TextRank只需标准库。生成与ROUGE按需安装：
~~~bash
python -m pip install torch transformers rouge-score
~~~
原文article是占位文本，reference_summary/generated_summary也未定义；下面补充最小值。不要把占位符送入模型后把输出当新闻摘要。

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：从零实现TextRank

原文导语：原文标题为“Step 1: TextRank (extractive)”（第 1 步：TextRank（抽取式）），标题后直接给出代码，没有代码前的说明文字。

（补充，既有内容保留）

sentence_split是简易句末标点+空白切分，不能正确处理所有缩写和语言。边不含自身，迭代到变化小或达到轮数。孤立节点的质量没有按完整PageRank方式回流，是教学简化。最后ranked.sort恢复顺序，避免按分数随意重排原句。

~~~python
import math
import re
from collections import Counter


# 简易英文句边界，空文本和缩写需另外处理。
def sentence_split(text):
    return re.split(r"(?<=[.!?])\s+", text.strip())


# 使用词计数交集与独特词数的对数分母，不是余弦。
def similarity(s1, s2):
    w1 = Counter(s1.lower().split())
    w2 = Counter(s2.lower().split())
    intersection = sum((w1 & w2).values())
    denom = math.log(len(w1) + 1) + math.log(len(w2) + 1)
    if denom == 0:
        return 0.0
    return intersection / denom


# 迭代排序后恢复原文句序；孤立节点处理为教学简化。
def textrank(text, top_k=3, damping=0.85, iterations=50, epsilon=1e-4):
    sentences = sentence_split(text)
    n = len(sentences)
    if n <= top_k:
        return sentences

    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                sim[i][j] = similarity(sentences[i], sentences[j])

    scores = [1.0] * n
    for _ in range(iterations):
        new_scores = [1 - damping] * n
        for i in range(n):
            total_out = sum(sim[i]) or 1e-9
            for j in range(n):
                if sim[i][j] > 0:
                    new_scores[j] += damping * sim[i][j] / total_out * scores[i]
        if max(abs(s - ns) for s, ns in zip(scores, new_scores)) < epsilon:
            scores = new_scores
            break
        scores = new_scores

    ranked = sorted(range(n), key=lambda k: scores[k], reverse=True)[:top_k]
    ranked.sort()
    return [sentences[i] for i in ranked]
~~~

原文：有两处值得点名。相似度函数用的是对数归一化的词重叠，这是最初那一版 TextRank 的变体。TF-IDF 向量的余弦相似度也可以。阻尼系数 0.85 与迭代次数是 PageRank 的默认值。

### 4.2 第 2 步：调用BART生成摘要

原文导语：原文标题为“Step 2: abstractive with BART”（第 2 步：用 BART 做生成式摘要），标题后直接给出代码，没有代码前的说明文字。

（补充，既有内容保留）

facebook/bart-large-cnn适配新闻域，不保证科学/医疗/对话域可靠。max_length/min_length通常按token数而非汉字/单词数；原代码不是自动输入分块或事实检查。do_sample=False不等于所有环境逐位可复现。

~~~python
from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

article = """(long news article text)"""

summary = summarizer(article, max_length=120, min_length=60, do_sample=False)
print(summary[0]["summary_text"])
~~~

原文：BART-large-CNN 在 CNN/DailyMail 语料上做过微调。它开箱即用就能产出新闻风格的摘要。对其它领域（科学论文、对话、法律），请使用对应的 Pegasus 检查点，或者在你的目标数据上做微调。

### 4.3 第 3 步：ROUGE评估

原文导语：原文标题为“Step 3: ROUGE evaluation”（第 3 步：ROUGE 评估），标题后直接给出代码，没有代码前的说明文字。

（补充，既有内容保留）

scorer.score顺序为reference、prediction，返回每种指标的precision/recall/fmeasure；示例只打印fmeasure。use_stemmer=True适合某些英语协议，原文“总应该stemming”过于绝对，不适合所有语言或基准。

~~~python
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
scores = scorer.score(reference_summary, generated_summary)
print({k: round(v.fmeasure, 3) for k, v in scores.items()})
~~~

原文：总是使用词干化（stemming）。没有它，“running” 和 “run” 会被当成两个不同的词，ROUGE 就会低估匹配。

### 4.4 超越ROUGE的评价（原文 ### Beyond ROUGE (2026 summarization eval)）

原文导语：原文此处不是编号的 Step，而是一个独立小节“Beyond ROUGE (2026 summarization eval)”（超越 ROUGE：2026 年的摘要评估；非编号步骤）。

原文：ROUGE 作为摘要的主导指标已经二十年，而在 2026 年，它单独用已经不够。一项针对 NLG（自然语言生成，Natural Language Generation）论文的大规模元分析显示：

- **BERTScore**（上下文嵌入相似度）从 2023 年起逐渐扩大影响，如今在大多数摘要论文里都与 ROUGE 并列报告。
- **BARTScore** 把评估当成生成：用预训练 BART 在给定源文时对摘要的似然来给摘要打分。
- **MoverScore**（上下文嵌入上的推土机距离，Earth Mover's Distance）在 2025 年的摘要基准里登顶，因为它比 ROUGE 更能捕捉语义重叠。
- **FactCC** 与**基于问答的忠实性（QA-based faithfulness）** 在 2021—2023 年很常见，如今常常被 **G-Eval** 取代（一条 GPT-4 提示链，用思维链推理来给连贯性、一致性、流畅度、相关性打分）。
- **G-Eval** 及类似的 LLM 裁判方法，在评分量表设计得好时，约有 80% 的时候与人类判断一致。

原文：生产建议：报 ROUGE-L 用于旧基准对比，报 BERTScore 用于语义重叠，报 G-Eval 用于连贯性与事实性。对照 50—100 条人工标注的摘要做校准。

（补充，既有内容保留）

原文补充语义指标、生成式评分、事实分类器与LLM裁判。其2025/2026排行榜、一致率80%等不在本文复现。要把人工标注的事实支持、覆盖和表达质量分开验证。

### 4.5 第 4 步：事实性错误

原文导语：原文标题为“Step 4: the factuality problem”（第 4 步：事实性问题）。这一步没有代码，只有一段说明、四类幻觉与三种评估方法。

原文：生成式摘要容易产生幻觉。抽取式摘要的幻觉风险低得多，因为输出是从源文原样搬来的——不过如果源句脱离了上下文、已经过时，或者被乱序引用，它们仍然可能误导。这正是生产系统在贴近合规的内容上仍然偏爱抽取式方法的最主要原因。

原文：值得点名的幻觉类型：

- **实体替换（Entity swap）。** 源文说 “John Smith”。摘要说 “John Brown”。
- **数字漂移（Number drift）。** 源文说 “25,000”。摘要说 “25 million”。
- **极性翻转（Polarity flip）。** 源文说 “rejected the offer”（拒绝了提议）。摘要说 “accepted the offer”（接受了提议）。
- **事实捏造（Fact invention）。** 源文没有提到 CEO。摘要说 CEO 批准了。

原文：确实有效的评估方法：

- **FactCC。** 一个在源句与摘要句之间的蕴含关系上训练的二分类器。预测“有事实／无事实”。
- **基于问答的事实性（QA-based factuality）。** 拿一组答案就在源文里的问题去问问答模型。如果摘要支持的是不同的答案，就标出来。
- **实体级 F1（Entity-level F1）。** 比较源文与摘要里的命名实体。只出现在摘要里的实体可疑。

原文：对任何面向用户且事实性要紧的内容（新闻、医疗、法律、金融），抽取式是更安全的默认。生成式则需要在回路里放一个事实性检查。

（补充，既有内容保留）

实体、数量、极性和新增事实都应检查。仅摘要实体都在原文出现，仍可能把关系说反；仅源实体召回低，也不证明摘要不安全，摘要本来就会选取部分内容。NER指标是探针，不是事实判定器。

## 五、把代码运行起来：补充入口与检查

标准库补充入口：
~~~python
article = (
    "Cats sleep on mats. Cats like quiet rooms. "
    "Dogs sleep near doors. Cats and dogs need water."
)
print(textrank(article, top_k=2))
assert len(textrank(article, top_k=2)) == 2
assert all(s in sentence_split(article) for s in textrank(article, top_k=2))
~~~
先看输出是否确实来自原文，再讨论覆盖度。空字符串在原文sentence_split中可能得到['']，请在外围先处理，不把空句当有效摘要。

ROUGE接口的补充输入：
~~~python
reference_summary = "Cats and dogs need water."
generated_summary = "Cats and dogs need water."
~~~
在原课ROUGE块之前定义这两项。相同非空句子应得到接近1的F值，空二元组等边界需按库约定检查。神经摘要与ROUGE本次未安装运行。

## 六、Use It：使用现成工具

原文导语：2026 年的技术栈：

| 使用场景 | 推荐 |
|---|---|
| 新闻，3—5 句摘要，英语 | `facebook/bart-large-cnn` |
| 科学论文 | `google/pegasus-pubmed` 或一个调过的 T5 |
| 多文档、长文 | 任何 32k+ 上下文、经提示的 LLM |
| 对话摘要 | `philschmid/bart-large-cnn-samsum` |
| 抽取式，按构造就是低幻觉风险 | TextRank 或 `sumy` 的 LSA / LexRank |

原文：当算力不是约束时，带长上下文的 LLM 在 2026 年常常胜过专用模型。代价是成本与可复现性；专用模型给出的输出更一致。

（补充，既有内容保留）

原课把新闻BART、论文Pegasus、对话BART、TextRank/LSA/LexRank与长上下文LLM列作候选。选择要看任务训练、语言和输入长度，不能只看到32k上下文就认为多文档事实归并已解决。超长文本可分块再汇总，但跨块重复、指代和信息丢失要单独检查。

## 七、失败模式、原文边界与工程注意

1. 抽取不是“永不幻觉”的同义词，可能断章取义、引用过时内容或打乱指代。
2. 参考摘要也可能有错；高ROUGE不保证忠实，低ROUGE不一定无用。
3. 将原文实体回收得多不代表摘要更好；摘要目标长度和覆盖要求要明确。
4. 原课30～45 ROUGE等只是参考，不能当5篇自选新闻的预期保证。
5. 生成模型和裁判都可能受同类偏差影响，校准需要独立人工样本。
6. 原文边界（已译入 4.5）：抽取式“输出原样搬自源文”只是把幻觉风险降到低得多，源句脱离上下文、过时或被乱序引用仍可能误导；对新闻、医疗、法律、金融这类面向用户且事实性要紧的内容，原课建议默认抽取式、生成式必须在回路里带事实性检查——这是原课的工程建议，具体合规要求需按业务与法律流程确认。
7. 原文边界（已译入 2.2）：原课说生成式输出“流畅、有压缩，但可能捏造源文里没有的事实”，抽取式“输出永远合乎语法，因为是从原文原样搬来的”，TextRank“得分最高的句子就是摘要”——这些是机制层面的概括；抽取式仍可能选到断章取义或过时的句子（旧条目 1、3），四类幻觉及其检查见 4.5 与 2.2 的既有对照表。
8. 原文边界（已译入 4.4）：原文引用的 2025/2026 年基准排行、约 80% 裁判一致率、“FactCC/QA 常见做法被 G-Eval 取代”等是大规模元分析的转述，未在本次复现（旧条目 5 与旧 4.4 说明已作同类提醒）。
9. 原文边界（已译入 6 节）：Use It 选型表把 32k+ 上下文 LLM 列为多文档长文首选，同时提醒代价是成本与可复现性；长上下文不等于跨块事实归并与指代已解决（旧 6 节说明已提醒）。

## 八、Ship It：本课可复用的中文检查模板

原文导语：保存为 `outputs/skill-summary-picker.md`：

原文中译：

- 名称（name）：`summary-picker`；描述（description）：选择抽取式还是生成式、点名库、加事实性检查；版本（version）：1.0.0；阶段（phase）：5；课次（lesson）：12；标签（tags）：[nlp, summarization]。
- 给定一个任务（文档类型、合规要求、长度、算力预算），输出：
  1. 路线。抽取式或生成式。用一句话解释为什么。
  2. 起始模型／库。点名它。`sumy.TextRankSummarizer`、`facebook/bart-large-cnn`、`google/pegasus-pubmed`，或一条 LLM 提示。
  3. 评估计划。ROUGE-1、ROUGE-2、ROUGE-L（用带词干化的 rouge-score）。如果是生成式，再加事实性检查。
  4. 一个值得探查的失败模式。实体替换是生成式新闻摘要里最常见的；把“源文实体没有出现在摘要里”的样本标出来。
- 原文要求：对医疗、法律、金融或受监管的内容，没有事实性门禁就拒绝使用生成式摘要。输入超过模型上下文窗口时，标记为需要分块 map-reduce 式摘要（而不只是截断）。

（补充，既有内容保留）

下面是原课 Ship It 的中文学习版，直接保存在本篇，不另外创建输出文件。原文中的固定样本数禁令、性能保证等，只能作为待验证建议，不能当作普遍定律。

~~~markdown
给文档类型、长度、读者和约束，选择抽取或生成候选；说明分块和输出预算；设计ROUGE协议及事实/覆盖/流畅度人工rubric；逐项核对实体、数字、关系和否定。未计算的分数不要估成实测。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译：

1. （Easy）对 5 篇新闻文章跑 TextRank。把 top-3 句子与一份参考摘要对比。测量 ROUGE-L。在 CNN/DailyMail 风格的文章上你应该看到 30—45 的 ROUGE-L。
2. （Medium）实现实体级事实性：从源文与摘要中抽取命名实体（spaCy），计算摘要在源文实体上的召回率，以及摘要实体对照源文的精确率。高精确率、低召回率意味着安全但简略；低精确率意味着实体是幻觉出来的。
3. （Hard）在 50 篇 CNN/DailyMail 文章上对比 BART-large-CNN 与一个 LLM（Claude 或 GPT-4）。报告 ROUGE-L、事实性（按实体级 F1 计）以及每条摘要的成本。记录各自在哪些地方赢。

（补充，既有练习与验收标准保留）

1. Easy：对5篇文章取top3，和参考算ROUGE-L；报告选择与源文本，不强求30～45。
2. Medium：用NER比较源/摘要实体P/R，再构造“同实体但关系相反”反例，说明该探针漏检什么。
3. Hard：同50篇文章比较BART与LLM，保持输出预算，报告ROUGE、人工事实性及实际费用。不要用实体F1替代完整事实评价。

## 十、术语与完成标准

原课 Key Terms 表（6 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 抽取式（Extractive） | “挑句子” | 从源文原样返回句子。永不幻觉。 |
| 生成式（Abstractive） | “重写” | 以源文为条件生成新文本。可能幻觉。 |
| ROUGE | “摘要指标” | 系统输出与参考之间的 n-gram / 最长公共子序列重叠。 |
| TextRank | “基于图的抽取式方法” | 在句子相似度图上跑 PageRank。 |
| 事实性（Factuality） | “它对不对” | 摘要的说法是否被源文支持。 |
| 幻觉（Hallucination） | “编造的内容” | 摘要里源文不支持的内容。 |

（补充，既有术语速览保留）

extractive：选原句；abstractive：条件生成；TextRank：句子图传播排序；ROUGE-L：LCS重叠；factuality：摘要断言是否获源支持；coverage：关键信息覆盖。

完成检查：

- 能解释图节点、边与迭代更新。
- 能运行标准库摘要并检查原文包含关系。
- 能区分ROUGE、实体匹配和事实支持。
- 能给实体/数字/极性错误各举一例。

## 十一、验证范围与来源许可

原课 Build It 共 5 个分段，相关代码和示例均嵌入本篇；Use It 的代码也保留。正文必要的补充入口会明确标为补充，不冒充原文代码。Python 代码做静态语法检查；含交互提示符、展示输出或占位的片段单独标识，不假装可以直接作为完整脚本运行。具体执行结果以第五节及章节导航的验证记录为准；未执行的训练、下载、外部模型/API 结果不写成实测。

2026-12-26 重写记录：按“原文完整翻译＋补充，只多不少”的规范重写本篇。补译内容：篇首补齐原课一句话导语与元信息（类型 动手构建（Build）、语言 Python、前置 第五阶段第 02 课（词袋 + TF-IDF）与第 11 课（机器翻译）、时长约 75 分钟）；一节 The Problem 四段逐句全译；二节按原文 The Concept 的三段（Extractive、Abstractive、Evaluation with ROUGE）建 2.1（`summarization.svg` 插图提及、TextRank/PageRank 整段，并按 4.1 代码把“图上跑 PageRank”的更新式转写为 LaTeX 公式配解读）、2.2（生成式 BART/T5/Pegasus 与 gap-sentence 预训练目标整段）、2.3（ROUGE 整段，并转写 ROUGE-n 与 ROUGE-L 两组公式各配解读、`summarize-collapse` 插图提及），旧 2.9 例子重编号为 2.4 原样保留；三节旧环境说明原样并补一句“原文无前置说明”；四节按原文 Build It 的全部小节建 4.1—4.5：4.1（Step 1 代码后“两处值得点名”段）、4.2（Step 2 代码后 BART-large-CNN 与 Pegasus 说明）、4.3（Step 3 代码后“总是使用词干化”段）、4.4（原文独立小节 Beyond ROUGE (2026 summarization eval) 的五条指标列表与生产建议段）、4.5（Step 4 的抽取式/生成式幻觉风险对比段、四类幻觉、三种评估方法与“抽取式是更安全的默认”收尾段）；六节 Use It 的 5 行选型表与“长上下文 LLM 常胜、代价是成本与可复现性”段全译；七节续编 6—9 条原文边界；八节 Ship It 产出 `outputs/skill-summary-picker.md` 的说明、四项输出与两条拒绝条款译入；九节 3 道练习完整题面（保留 Easy/Medium/Hard 标注）；十节 Key Terms 6 行完整三列表；十一节 Further Reading 5 条中译。公式解读共 3 处：2.1 TextRank/PageRank 更新式（按 4.1 代码转写，原课文字未写公式）、2.3 ROUGE-n 的召回/精确率/F、2.3 ROUGE-L 的最长公共子序列召回/精确率/F；原课对 ROUGE 只有文字描述，按文字转写为标准定义式，未新增数字，ROUGE-L 的 F 取等权 F1 写法并已注明。旧内容归位：零节（0.1—0.5）整节原样；一节旧概括移至原文四段译文之后标“（补充，既有概括保留）”；二节旧“TextRank把句子当节点…”、“PageRank的投票直觉”、“代码怪癖”归入 2.1；旧“生成摘要如BART需文档—摘要任务训练…”、“生成摘要就是第09课的机器换了个数据集”（含四类幻觉表）、“什么时候选哪条路线”归入 2.2；旧“ROUGE-1/2看一元/二元重叠…”、“ROUGE怎么读”归入 2.3；均逐段加“（补充，既有内容保留）”；旧“### 2.9 用一个小例子把概念串起来（补充）”重编号为“### 2.4”，文字与内容原样保留；三节旧环境说明原样；四节旧说明保留在代码前、旧 `~~~python` 代码块逐字保留，原文代码后解释以“原文：”补在代码之后；原 Step 3 与 Step 4 之间新增原文未编号小节（编为 4.4 超越ROUGE的评价），原 Step 4 保持编号 4.5，旧编号 4.1—4.5 与 0.4、旧补充中的“4.1/4.2/4.3/第五节/第六节/第八节”等交叉引用全部保持有效；五节旧补充入口（两段 `~~~python`）与说明原样；六节旧说明原样，前补原文选型表中译；七节旧 1—5 条原样，续编 6—9 条；八节旧中文检查模板原样，前补原文 Ship It 中译；九节旧练习简述与验收标准原样；十节旧术语速览与完成检查原样；十一节旧验证段落与 MIT 许可块逐字保留，中间新增本重写记录与 Further Reading 中译。译文中出现的原课数字（2000 词 / 120 词、阻尼 0.85、40/50 ROUGE-L、30—45 ROUGE-L、50—100 条人工标注、约 80% 一致、2025/2026 基准、32k+ 上下文等）均为原课参考，不是本机实测。本次重写未运行代码、未安装依赖、未下载模型或数据，也未 commit。

原文 Further Reading 部分的中译：

- Mihalcea 与 Tarau（2004），《TextRank: Bringing Order into Texts》——抽取式的经典论文。
- Lewis 等（2019），《BART: Denoising Sequence-to-Sequence Pre-training》——BART 论文。
- Zhang 等（2019），《PEGASUS: Pre-training with Extracted Gap-sentences》——Pegasus 及其间隙句子目标。
- Lin（2004），《ROUGE: A Package for Automatic Evaluation of Summaries》——ROUGE 论文。
- Maynez 等（2020），《On Faithfulness and Factuality in Abstractive Summarization》——事实性问题的全景论文。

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
