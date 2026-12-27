# 06：命名实体识别——BIO、规则、CRF与神经模型

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/05-nlp-foundations-to-advanced/06-named-entity-recognition) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/06-named-entity-recognition/docs/en.md)。原题：Named Entity Recognition。原课原文一句话导语：“把名字挑出来。听起来很简单，直到你要面对含糊的边界、嵌套的实体和领域黑话。”原文元信息：类型 构建（Build）；语言 Python；前置 第五阶段第 02 课（词袋 + TF-IDF）、第五阶段第 03 课（词嵌入）；时长约 75 分钟。

## 零、初学者先读：从一句话里把"名字"挑出来

> 2026-11-06 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。[第05课](<05：情感分析——朴素贝叶斯、逻辑回归与评估.md>)把整句话当一个袋子判断情绪；本课开始关心每个词是谁——哪些词是公司、地名、人名、产品。[第01课](<01：文本处理——分词、词干提取与词形还原.md>)的 tokenize 在这里是前置工序。

### 0.1 先理解这一课在做什么

NER（Named Entity Recognition，命名实体识别）=从文本里找出实体并标上类型。例句：

~~~text
Apple sued Google over its iPhone search deal in the US.
~~~

人一眼看出 Apple、Google 是公司、US 是国家；程序要输出 Apple(ORG)、Google(ORG)、iPhone(PRODUCT)、US(GPE) 这几组"是谁+什么类型"。它难在三点：

1. **边界**：New York City 是三个词一个实体，还是三个实体？
2. **类型/歧义**：Apple 是水果还是公司？US 是地名还是"我们"？
3. **没见过的**：新公司名、新药名，词典里查不到。

本课最关键的一步转化：把"找实体"变成"**逐词贴标签**"的序列标注问题——给每个 token 发一张身份牌（B-ORG、I-GPE、O……），再从牌的序列拼出实体。这个转化之后，第05课的分类思想（每个单位一个标签）就能继续用；剩下的问题是"标签序列要衔接合法"，这正是 BIO 记号与 CRF 各自登场的原因。

### 0.2 本课术语先翻成白话

- NER（命名实体识别）=识别实体边界与类型的任务
- 实体（entity）=想抽取的对象：人名、组织、地名、产品、日期……具体哪些算由标注规范定
- BIO=一种贴牌方案：B-X 开头（Begin）、I-X 续内（Inside）、O 无关（Outside）
- BILOU=再细化：加 L-X（实体最后一位）与 U-X（单字实体）
- span（跨度）=实体的 (起始, 结束, 类型) 三元组；本课用 token 下标、左闭右开 [start, end)
- gazetteer（实体词典）=手工/爬来的"名单表"，查表精确匹配
- emission（发射分数）=单个 token 自身证据给各标签打的分
- transition（转移分数）=相邻两标签衔接好坏的分：O→I-GPE 是坏衔接，B-GPE→I-GPE 是好衔接
- CRF（条件随机场，Conditional Random Field）=给整条标签序列一起打分（发射+转移）的模型
- HMM（隐马尔可夫模型）=更早的序列模型，只统计转移与发射概率
- BiLSTM=双向长短期记忆网络，从左右两个方向读句子、产出上下文特征
- entity-level F1（实体级 F1）=预测跨度与真实跨度**边界+类型完全一致**才算对的指标
- aggregation_strategy=HF pipeline 把子词级标签聚合回词/跨度的参数

### 0.3 用小数字走一遍

三个词的句子：tokens = ["New", "York", "hosts"]。真实情况：New York 是地名（GPE），hosts 是普通词。期望标签 B-GPE、I-GPE、O，span=(0, 2, "GPE")。

**第一步：逐词证据打分（emission，假设值）。**

~~~text
        B-GPE   I-GPE   O
New      0.5      —    0.6
York      —     0.6    0.3
hosts     —       —    0.5
~~~

**第二步：逐词独立挑最大（局部 argmax）会怎样。** New→O（0.6 最大）、York→I-GPE（0.6 最大）、hosts→O。拼出 O→I-GPE→O——**非法序列**：I- 前面必须有 B-，"凭空开始的实体"不存在。

**第三步：加上衔接分数（transition，假设值）重比两条路。** 设 O→I-GPE = −2（重罚），B-GPE→I-GPE = +1（奖励），其余相关转移为 0：

~~~text
非法路 O→I-GPE→O：  0.6 + 0.6 + 0.5 + (−2) + 0 = −0.3
合法路 B→I→O：      0.5 + 0.6 + 0.5 + (+1) + 0 = +2.6   ← 胜出
~~~

合法路每一格的逐词分数都略逊或持平，总分却反超——因为好的衔接被奖励了。**CRF 的全部作用就在这一步**：不再每个词独立挑最高分，而是整条序列一起打分、选合法且总分最高的路径。BiLSTM、Transformer 的角色只是把第一步的"逐词证据"算得更准（更好的 emission），序列层面的合法性仍要靠转移分数（CRF 或解码约束）来保证。

以上是用于理解的算例，不是新增的训练或性能实测（数字已用本机 Python 复核，纯加法可纸笔验证）。读下面的概念与代码时，把 spans_to_bio、CRF、emission 先对应回这里的对象。

### 0.4 怎样连接到正文代码

正文按"表示→特征→模型"展开：spans_to_bio / bio_to_spans（4.1，span 与 BIO 标签互相转换；注意孤立 I 被丢弃是原实现的容错约定）→ token_features + word_shape（4.2，把大小写、后缀、形状做成特征；iPhone 的形状是 xXxxxx）→ rule_based_ner + 三个 GAZETTEER（4.3，查表基线，只认单 token 词）→ to_features + crf.fit（4.4，sklearn-crfsuite 真 CRF，c1/c2 是正则系数）→ BiLSTM_CRF_Head（4.5，名字带 CRF 但只输出 emissions，没有 CRF 层）。第五节有零依赖的最小闭环测试。

### 0.5 理解检查（含参考答案）

**问题1：** 只用一个 GPE 标签（不分 B-/I-）会丢掉什么能力？

**参考答案：** 无法表达多词实体的边界：New York City 和 New York 是不同长度的实体，没有 B/I 区分时连续的 GPE 词无法切开；B 开头、I 延续才能把"连续多个 token 组成一个跨度"写进标签序列。

**问题2：** 逐词 argmax 与 CRF 解码的差别，用 0.3 的数字说一遍。

**参考答案：** argmax 得到 O→I-GPE→O（非法）；CRF 把转移分数 −2/+1 加进来后，合法路 +2.6 反超非法路 −0.3。CRF 选的是整条序列总分最高者，不是逐位置最高者。

**问题3：** 4.5 的 BiLSTM_CRF_Head 输出可以直接当最终标签吗？

**参考答案：** 不能。它的 forward 只返回 emissions——形状 (批, 长度, 标签数) 的逐词分数；CRF 层、CRF 损失与解码都还没接上，类名有误导性。

能解释这个小例后，继续阅读下文"核心概念与推导"。

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

“苹果公司在美国因 iPhone 搜索交易起诉了谷歌（Apple sued Google over its iPhone search deal in the US.）。”五个实体：Apple（ORG，组织）、Google（ORG）、iPhone（PRODUCT，产品）、search deal（搜索交易，也许算）、US（GPE，地缘政治实体）。一个好的 NER 系统会把它们全部抽出来，并且类型正确。一个差的系统会漏掉 iPhone，把作为水果的 Apple 和作为公司的 Apple 搞混，还会把“US”标成 PERSON（人名）。

NER 是每一条结构化抽取流水线底下那匹任劳任怨的驮马。简历解析、合规日志扫描、病历匿名化、搜索查询理解、给聊天机器人回复做事实锚定（grounding）、法律合同抽取。你几乎从来看不见它；你却一直在依赖它。

本课从经典路径（基于规则、HMM、CRF）一路走到现代路径（BiLSTM-CRF，然后是 transformer）。每一步都解决了前一步的一个具体局限。这个模式本身就是这一课要教的东西。

（补充，既有概括保留）

NER识别文本中的实体边界与类型，例如Apple作为ORG、US作为GPE。并不是所有名词都要标注；search deal是否算实体取决于标注规范。实体体系、字符/token边界和领域约定是模型之前必须确定的内容。

## 二、核心概念与推导

### 2.1 BIO 标注：把抽实体变成“逐词贴标签”

原文导语：**BIO 标注（BIO tagging）**（或 BILOU）把实体抽取转成一个序列标注（sequence-labeling）问题。

原文：给每个 token 标上 `B-TYPE`（实体的开始）、`I-TYPE`（实体内部）或 `O`（任何实体之外）。

原文给出的标注示例（原课为无语言标签的代码块）：

~~~text
Apple    B-ORG
sued     O
Google   B-ORG
over     O
its      O
iPhone   B-PRODUCT
search   O
deal     O
in       O
the      O
US       B-GPE
.        O
~~~

原文：多 token 实体链式相连：`New B-GPE`、`York I-GPE`、`City I-GPE`。理解了 BIO 的模型可以抽出任意长度的跨度。

原文对 BIO 的定义可转写为下面的约束与跨度表示：

$$\text{label}(t_i)=\texttt{I-}X\;\Longrightarrow\;\text{label}(t_{i-1})\in\{\texttt{B-}X,\ \texttt{I-}X\}$$

公式解读：由原文定义直接推出——`B-TYPE` 是实体的起点、`I-TYPE` 是实体内部、`O` 在实体之外，因此一个 `I-X` 只能接在同类型的 `B-X` 或 `I-X` 之后；前面是 `O` 或别的类型时，这个 `I-X` 不构成合法标注。零节 0.3 的 `O→I-GPE` 非法序列、以及 4.1 中 `bio_to_spans` 的条件 `label.startswith("I-") and current and current[2] == label[2:]`（连类型也要相同才接得上），检查的正是这条约束。

$$\text{span}=(s,\ e,\ X):\quad \text{label}(t_s)=\texttt{B-}X,\qquad \text{label}(t_i)=\texttt{I-}X\ \ (s<i<e)$$

公式解读：一个 $X$ 类实体就是一个 `B-X` 开头、后面跟着零个或多个同类型 `I-X` 的连续 token 段——对应原文 “Multi-token entities chain: `New B-GPE`, `York I-GPE`, `City I-GPE`”。$s$ 是起始 token 下标、$e$ 是结束下标（不含），即 4.1 代码里 `spans` 的 `(start, end, label)` 三元组与零节 0.3 的 `(0, 2, "GPE")` 都用左闭右开区间；零节的 $e=2$ 表示 `New`、`York` 两个 token。原文还说 BILOU 是同一思路的细化（加 `L-X` 末位、`U-X` 单词实体，见十节术语表）。

（补充，既有内容保留）

BIO：B-X开始一个X类实体，I-X继续同类实体，O表示非实体。New/B-GPE York/I-GPE City/I-GPE连成一个跨度。BILOU另加U单词实体、L最后位置。

（补充 2026-11-06）BIO 三种牌面可以列成一张小表，配上 "New York City hosts" 的逐词例：

| 标签 | 意思 | 例 |
|---|---|---|
| B-X | 一个 X 类实体从这里**开始** | New → B-GPE |
| I-X | X 类实体**延续**到这个词 | York → I-GPE、City → I-GPE |
| O | 与任何实体无关 | hosts → O |

两条隐藏规则值得单独点出：①I-X 不能凭空出现，前面必须是同类型的 B-X 或 I-X（O→I-GPE 是非法起点）；②相邻同类型实体也必须各自从 B 起——"Paris, France" 若都标 I-GPE 就黏成一个实体了，B-GPE、(O)、B-GPE 才能分开。BILOU 把"结束"也编进标签（L-X=末位、U-X=单字实体），边界信息更显式，训练时等于免费多了"实体在哪结束"的特征；代价是标签数更多、稀疏类别更难学。

本课span使用token索引[start,end)，end不包含在实体中；它不是字符偏移。要恢复原文字符位置，需保存tokenization offsets。

（补充 2026-11-06）token 索引与字符偏移的区别用一句话记：span 回答"第几个词"，偏移回答"第几个字符"。小例（token 编号从 0 起）：

~~~text
文本：  New York City hosts
token：  0    1    2     3
span (0, 3, "GPE")     ← 第 0、1、2 三个 token
字符：  New 从 0 到 3，整名从 0 到 12（不含尾空格）
~~~

同一个 span 在不同分词器下对应的字符区间可能不同（有人把 New York City 切成一个 token，有人切成三个）——所以下游要高亮原文时必须保存分词时的 offsets，不能事后重切再反推。

### 2.2 架构演进：从规则到 BiLSTM-CRF，再到 Transformer

原文导语：架构的演进路线：

- **基于规则（Rule-based）。**正则表达式 + 地名词典（gazetteer）查表。对已知实体精度高，对新实体零覆盖。
- **HMM。**隐马尔可夫模型（Hidden Markov Model）。给定标签时 token 的发射概率，标签到标签的转移概率。用维特比（Viterbi）解码。在带标签的数据上训练。
- **CRF。**条件随机场（Conditional Random Field）。像 HMM，但它是判别式的，因此可以混入任意特征（词形、大小写、相邻词）。在 2026 年，对低资源部署来说它仍然是经典的生产主力。
- **BiLSTM-CRF。**用神经特征代替手工特征。LSTM 从两个方向读句子，顶上的 CRF 层保证标签序列一致。
- **基于 Transformer。**用 token 分类头微调 BERT。准确率最好。算力也最多。

原文在 HMM 条目里用文字给出两类概率，转写成公式如下：

$$P(y_{1:n},\ x_{1:n})=\prod_{i=1}^{n}P(y_i\mid y_{i-1})\,P(x_i\mid y_i)$$

公式解读：$x_i$ 是第 $i$ 个 token，$y_i$ 是它的标签；$P(x_i\mid y_i)$ 是原文说的“给定标签时 token 的发射概率（emission probability of token given tag）”，$P(y_i\mid y_{i-1})$ 是原文说的“标签到标签的转移概率（transition probability of tag-to-tag）”。整句与整条标签序列的联合概率按位置逐项相乘；原文说“用维特比解码”，就是找出让这条联合概率最大的标签序列；“在带标签的数据上训练”则指这两类概率从标注语料统计得到。原课只以文字给出这两类概率，本式只是把它们写成标准记号，未改含义；零节 0.3 的转移分数算例演示的正是“转移”这一项在打分中的作用。

（原文插图 `ner-bio-tagging`：一张交互图——句子 “Barack Obama visited New York last week” 的每个 token 都可被切换成 B-/I-/O 标签；选 “Barack Obama (PER)” 时打出 B-PER、I-PER，选 “New York (LOC)” 时打出 B-LOC、I-LOC，用来演示 BIO 如何表达多词实体与精确边界。）

原文在 Key Terms、Ship It 与 Exercises 中给出实体级 F1 的定义与要求，可转写成：

$$\text{Precision}=\frac{\#(\text{预测跨度与真值跨度完全匹配})}{\#\text{预测跨度}},\qquad \text{Recall}=\frac{\#(\text{预测跨度与真值跨度完全匹配})}{\#\text{真值跨度}},\qquad F_1=\frac{2PR}{P+R}$$

公式解读：原文 Key Terms 说“Predicted span must match true span exactly（预测跨度必须与真实跨度完全匹配）”“Token 级 F1 会高估准确率”；Ship It 要求“用 `seqeval`，始终报告实体级 F1（不是 token 级）”；Exercises 的中等题也要求用 `seqeval` 报告逐实体 F1。“完全匹配”指边界与类型同时一致——下方既有补充里关于严格匹配的三行对照（边界错 / 类型错 / 全对）中，只有第三种算一次匹配。分子是匹配上的跨度数，两个分母分别是预测跨度总数与真值跨度总数。

（补充，既有内容保留）

路线：字典/规则→HMM→CRF→BiLSTM+CRF→Transformer token classifier。CRF对整条标签序列建模，既有每位置emission，也有标签transition；它不是简单给每词独立取argmax。BiLSTM输出上下文特征，CRF再决定序列。

（补充 2026-11-06）五代方法是一条"各接住上一代的问题"的接力，可对照成表：

| 方法 | 强项 | 接住上一代的什么问题 | 留下的新问题 |
|---|---|---|---|
| 词典/规则 | 名单内的词零错误 | — | 名单外零覆盖；Apple 水果/公司分不开 |
| HMM | 可从数据训练出概率 | 规则零泛化 | 特征基本只有词本身 |
| CRF | 任意特征 + 序列打分 | HMM 特征表达能力受限 | 特征仍要手工设计 |
| BiLSTM-CRF | 特征自动学出来 | 手工特征的天花板 | 需要较多标注句子 |
| Transformer | 全句上下文最强 | 前一切 | 算力大；子词与实体边界要对齐 |

读原课路线图时带着这张表：每一代不是"全面更好"，是"修一个具体的洞"。零节 0.3 的转移分数演示了 CRF 那一行"序列打分"具体指什么；4.5 的类名提醒你 BiLSTM-CRF 那一行在原课代码里其实只剩 BiLSTM 半截。

单层BIO只能给每位置一个标签，无法直接表示重叠/嵌套实体。实体级严格F1要求边界和类型同时匹配；token准确率可能被大量O标签抬高。

（补充 2026-11-06）"token 准确率被 O 抬高"值得算一笔账：一个 20 个 token 的句子里有 1 个 4 词实体，其余 16 个都是 O。模型全部猜 O，token 准确率 = 16/20 = 80%，实体数 = 0——看起来"八成正确"，实际一个实体都没找到。这就是必须用实体级 F1 的原因。严格匹配下两种典型错法都同时算 FP 和 FN（预测错一个、真值漏一个）：

~~~text
真值 (0, 3, GPE)     预测 (0, 2, GPE)   ← 边界错：不算对
真值 (0, 3, GPE)     预测 (0, 3, ORG)   ← 类型错：不算对
真值 (0, 3, GPE)     预测 (0, 3, GPE)   ← 边界+类型全对：唯一算 TP 的情形
~~~

### 2.3 用一个小例子把概念串起来（补充）

（补充，既有内容保留）

`New York hired Alice`的token编号为0、1、2、3。若New York是地点，则span=(0,2,GPE)，标签是B-GPE、I-GPE、O、B-PER。0到2是token区间，不是字符串字符位置。模型可以逐词预测出非法的O→I-GPE序列，CRF通过序列打分帮助建模转移；仅有Linear输出logits并没有自动完成CRF解码。

## 三、操作前准备

前三个手写步骤仅需标准库；后续按需使用：
~~~bash
python -m pip install sklearn-crfsuite torch pytorch-crf spacy transformers
python -m spacy download en_core_web_sm
~~~
pip包pytorch-crf通常以torchcrf导入，不要与名字近似的其他包混淆。HF调用会下载检查点。不同模型标签集可能是PER/LOC/ORG/MISC或PERSON/GPE/PRODUCT，必须先对齐规范，不应把标签不同直接看作模型错误。

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：BIO 标注辅助函数（旧小节标题：BIO与跨度转换）

原文导语：第 1 步没有前置说明文字，直接给出两个互逆的辅助函数。

~~~python
# span使用token索引[start,end)，本函数不校验重叠或越界。
def spans_to_bio(tokens, spans):
    labels = ["O"] * len(tokens)
    for start, end, label in spans:
        labels[start] = f"B-{label}"
        for i in range(start + 1, end):
            labels[i] = f"I-{label}"
    return labels


# 按当前标签序列收集实体，不匹配的孤立I按原逻辑丢弃。
def bio_to_spans(tokens, labels):
    spans = []
    current = None
    for i, label in enumerate(labels):
        if label.startswith("B-"):
            if current:
                spans.append(current)
            current = (i, i + 1, label[2:])
        elif label.startswith("I-") and current and current[2] == label[2:]:
            current = (current[0], i + 1, current[2])
        else:
            if current:
                spans.append(current)
                current = None
    if current:
        spans.append(current)
    return spans
~~~

原文在代码之后紧接着一个交互示例（输入的 `tokens` 与 `labels` 为假设值，`bio_to_spans` 返回 `[(0, 1, 'ORG'), (2, 3, 'ORG'), (4, 5, 'PRODUCT')]`），内容与下方既有 pycon 块一致：

~~~pycon
>>> tokens = ["Apple", "sued", "Google", "over", "iPhone", "sales", "."]
>>> labels = ["B-ORG", "O", "B-ORG", "O", "B-PRODUCT", "O", "O"]
>>> bio_to_spans(tokens, labels)
[(0, 1, 'ORG'), (2, 3, 'ORG'), (4, 5, 'PRODUCT')]
~~~

（补充，既有内容保留）

spans_to_bio按给定跨度填标签；原函数不检查越界、空跨度和重叠。bio_to_spans在B标签启动，在匹配的I标签延伸；孤立I可能被丢弃，这是原实现的容错策略，不是BIO唯一标准。先定义是否合法，再检查roundtrip。

### 4.2 第 2 步：手工构造特征（旧小节标题：构造词级与上下文特征）

原文导语：对经典（非神经）NER 来说，特征就是胜负手。有用的特征包括：

~~~python
def token_features(token, prev_token, next_token):
    return {
        "lower": token.lower(),
        "is_upper": token.isupper(),
        "is_title": token.istitle(),
        "has_digit": any(c.isdigit() for c in token),
        "suffix_3": token[-3:].lower(),
        "shape": word_shape(token),
        "prev_lower": prev_token.lower() if prev_token else "<BOS>",
        "next_lower": next_token.lower() if next_token else "<EOS>",
    }


# 逐字符编码大小写与数字，标点保持原样。
def word_shape(word):
    out = []
    for c in word:
        if c.isupper():
            out.append("X")
        elif c.islower():
            out.append("x")
        elif c.isdigit():
            out.append("d")
        else:
            out.append(c)
    return "".join(out)
~~~

原文：`word_shape("iPhone")` 返回 `xXxxxx`。`word_shape("USA-2024")` 返回 `XXX-dddd`。大小写模式对专有名词来说是高信号特征。

（补充，既有内容保留）

lower、大小写、数字、后缀、形状与邻词作为输入。word_shape把每个大写变X、小写变x、数字变d，保留标点。BOS/EOS表示句边界，不是原文真实单词。注意用真正的邻词而不是标签泄漏。

### 4.3 第 3 步：一个简单的规则 + 词典基线（旧小节标题：字典规则基线）

原文导语：第 3 步没有前置说明文字，直接给出三个地名词典与规则函数。

~~~python
ORG_GAZETTEER = {"Apple", "Google", "Microsoft", "OpenAI", "Meta", "Amazon", "Netflix"}
GPE_GAZETTEER = {"US", "USA", "UK", "India", "Germany", "France"}
PRODUCT_GAZETTEER = {"iPhone", "Android", "Windows", "ChatGPT", "Claude"}


# 精确匹配三个单token实体字典，不做多词消歧。
def rule_based_ner(tokens):
    labels = []
    for token in tokens:
        if token in ORG_GAZETTEER:
            labels.append("B-ORG")
        elif token in GPE_GAZETTEER:
            labels.append("B-GPE")
        elif token in PRODUCT_GAZETTEER:
            labels.append("B-PRODUCT")
        else:
            labels.append("O")
    return labels
~~~

原文：生产级的地名词典有数百万条从 Wikipedia 和 DBpedia 抓下来的条目。覆盖率不错。消歧（`Apple` 是公司还是水果）则很糟糕。这就是统计模型胜出的原因。

（补充，既有内容保留）

三个gazetteer按集合精确匹配，一次仅标一个token，全部使用B标签。它不认识New York这样的多token名称，也不能区分水果Apple与公司Apple。规则不是必然零泛化，但这份集合匹配只覆盖已列词。

### 4.4 第 4 步：CRF 这一步（只给草图，不是完整实现）（旧小节标题：使用CRF库）

原文导语：没有概率论基础，用 50 行从零写完整 CRF 并不会让你开窍。不如改用 `sklearn-crfsuite`：

~~~python
import sklearn_crfsuite

# 给CRF构造逐token特征字典，训练与预测必须一致。
def to_features(tokens):
    out = []
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i > 0 else ""
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        out.append({
            "word.lower()": tok.lower(),
            "word.isupper()": tok.isupper(),
            "word.istitle()": tok.istitle(),
            "word.isdigit()": tok.isdigit(),
            "word.suffix3": tok[-3:].lower(),
            "word.shape": word_shape(tok),
            "prev.word.lower()": prev.lower(),
            "next.word.lower()": nxt.lower(),
            "BOS": i == 0,
            "EOS": i == len(tokens) - 1,
        })
    return out


crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True)
X_train = [to_features(s) for s in sentences_tokenized]
crf.fit(X_train, bio_labels_train)
~~~

原文：`c1` 和 `c2` 分别是 L1 与 L2 正则化。`all_possible_transitions=True` 让模型自己学出非法序列（例如 `O` 之后出现 `I-ORG`）是不太可能的——CRF 就是这样在你不写约束的情况下强制 BIO 一致性的。

（补充，既有内容保留）

sentences_tokenized是分词句子列表，bio_labels_train是逐句等长标签列表，源片段未提供训练集，需要补充。c1/c2为L1/L2系数；all_possible_transitions只是允许学习更多转移参数，不会把非法BIO转移硬设为负无穷。严格合法约束需显式实现。

### 4.5 第 5 步：BiLSTM-CRF 多给了什么（旧小节标题：BiLSTM产生发射分数）

原文导语：特征变成学出来的。输入：token 嵌入（GloVe 或 fastText）。LSTM 从左到右、从右到左各读一遍。拼接后的隐藏状态经过一个 CRF 输出层。CRF 仍然负责标签序列的一致性；LSTM 用学到的特征取代了手工特征。

~~~python
import torch
import torch.nn as nn


class BiLSTM_CRF_Head(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_labels):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, n_labels)

    # 返回发射分数，不包含CRF损失或序列解码。
    def forward(self, token_ids):
        e = self.embed(token_ids)
        h, _ = self.lstm(e)
        emissions = self.fc(h)
        return emissions
~~~

原文：CRF 层用 `torchcrf.CRF`（pip install pytorch-crf）。相比手工特征的 CRF，带来的增益是可测量的，但比你预期的小——除非你有数万条带标签的句子。

（补充，既有内容保留）

类名虽然叫BiLSTM_CRF_Head，实际只包含Embedding、双向LSTM与Linear，返回(B,T,L)的emissions，并没有CRF层、CRF损失或Viterbi解码。补上CRF并正确传mask后才是完整BiLSTM-CRF，不能把原代码forward当最终标签。

## 五、把代码运行起来：补充入口与检查

可先运行不依赖第三方库的闭环测试：
~~~python
tokens = ["New", "York", "hosts", "OpenAI", "."]
spans = [(0, 2, "GPE"), (3, 4, "ORG")]
labels = spans_to_bio(tokens, spans)
print(labels)
assert bio_to_spans(tokens, labels) == spans
print(word_shape("USA-2024"))
print(rule_based_ner(["Apple", "in", "US"]))
~~~
预期labels为['B-GPE','I-GPE','O','B-ORG','O']，形状字符串为XXX-dddd。

补充最小CRF数据以试通接口（只是API演示，不是可靠训练集）：
~~~python
sentences_tokenized = [
    ["Apple", "in", "US"], ["Google", "in", "France"],
    ["OpenAI", "uses", "ChatGPT"]
]
bio_labels_train = [
    ["B-ORG", "O", "B-GPE"], ["B-ORG", "O", "B-GPE"],
    ["B-ORG", "O", "B-PRODUCT"]
]
~~~
在执行原文crf.fit之前定义它们，预测时使用相同to_features。若要试BiLSTM头：
~~~python
head = BiLSTM_CRF_Head(100, 16, 8, 5)
ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
assert head(ids).shape == (1, 3, 5)
~~~
这个形状检查不等于NER效果评估。

## 六、Use It：使用现成工具

原文导语：spaCy 开箱即带生产级 NER。

~~~python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple sued Google over its iPhone search deal in the US.")
for ent in doc.ents:
    print(f"{ent.text:20s} {ent.label_}")
~~~

原文给出的输出：

~~~text
Apple                ORG
Google               ORG
iPhone               ORG
US                   GPE
~~~

原文：注意 `iPhone` 被标成了 `ORG` 而不是 `PRODUCT`——spaCy 的小模型对产品类实体的覆盖很弱。大模型（`en_core_web_lg`）做得更好。transformer 模型（`en_core_web_trf`）还要更好。

原文：用 Hugging Face 做基于 BERT 的 NER：

~~~python
from transformers import pipeline

ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
print(ner("Apple sued Google over its iPhone in the US."))
~~~

原文给出的输出：

~~~text
[{'entity_group': 'ORG', 'word': 'Apple', ...},
 {'entity_group': 'ORG', 'word': 'Google', ...},
 {'entity_group': 'MISC', 'word': 'iPhone', ...},
 {'entity_group': 'LOC', 'word': 'US', ...}]
~~~

原文：`aggregation_strategy="simple"` 把连续的 B-X、I-X token 合并成一个跨度。没有它，你拿到的是 token 级标签，得自己合并。

（补充，既有内容保留）

spaCy打印ent.text/ent.label_；HF aggregation_strategy把模型子词预测聚合为跨度，不保证模型永远识别出原文示例里的每个实体。spaCy与CoNLL风格模型的类别集合不同。原文LLM零/少样本、多阶段候选→解释→判定→复核、检索相近标注例子和按类型多次提取等方案都可作为实验候选，但F1提升11～12%等未经本次复现，也不能拿它保证医学或法律场景可用。

### 6.1 基于 LLM 的 NER（2026 年的选项）（LLM-based NER (the 2026 option)）

原文：零样本和少样本的 LLM NER 如今在许多领域已能与微调模型竞争，在标注数据稀缺时更是显著更好。

原文：**零样本提示（Zero-shot prompting）。**给 LLM 一份实体类型清单和一个示例模式（schema）。要求输出 JSON。开箱即用；在新颖领域上准确率中等。

原文：**ZeroTuneBio 风格的提示。**把任务拆解为：候选抽取 → 含义解释 → 判定 → 复核。多阶段提示（而不是一次问答）在生物医学 NER 上能显著提升准确率。同样的模式也适用于法律、金融和科学领域。

原文：**带 RAG 的动态提示。**每次推理调用都从一个小规模标注种子集里检索最相似的带标签例子；临场构建少样本提示。在 2026 年的基准中，相比静态提示，这能把 GPT-4 的生物医学 NER F1 提升 11-12%（原课参考）。

原文：**按实体类型分解。**对长文档，一次调用抽取所有实体类型的做法会随着长度增加而损失召回率。为每个实体类型各跑一遍抽取。推理成本更高，准确率也明显更高。这是临床记录和法律合同的标准做法。

原文：截至 2026 年的生产建议：在收集训练数据之前，先用 LLM 零样本基线起步。很多时候 F1 已经够好，你根本不需要微调。

### 6.2 经典 NER 仍然胜出的场景（Where classical NER still wins）

原文：即使有了 LLM，经典 NER 在以下情况下仍然胜出：

- 延迟预算低于 50ms。
- 你有数千条带标签的样本，并且需要 98%+ 的 F1。
- 领域有稳定的本体（ontology），预训练的 CRF 或 BiLSTM 迁移效果良好。
- 监管约束要求使用本地部署的、非生成式模型。

### 6.3 它会在哪里崩掉（Where it falls apart）

原文：**领域偏移（Domain shift）。**在 CoNLL 上训练的 NER 用在法律合同上，表现比一个地名词典还差。在你自己的领域上微调。

原文：**嵌套实体（Nested entities）。**“Bank of America Tower”同时是一个 ORG 和一个 FACILITY（设施）。标准 BIO 无法表示重叠的跨度。你需要嵌套 NER（多遍扫描或基于跨度的模型）。

原文：**长实体（Long entities）。**“United States Federal Deposit Insurance Corporation”（美国联邦存款保险公司）。token 级模型有时会把它切开。用 `aggregation_strategy` 或做后处理。

原文：**稀疏类型（Sparse types）。**像 DRUG_BRAND、ADVERSE_EVENT、DOSE 这样的医学 NER 标签。通用模型完全不知道它们是什么。Scispacy 和 BioBERT 是这些领域的起点。

## 七、失败模式、原文边界与工程注意

1. 预训练模型在新领域可能失效，但“必然差于gazetteer”同样不是定律。
2. 大模型或更大spaCy检查点不保证每种类型都更好；用领域实体级评估判断。
3. 长实体聚合只能整理已有标签，不能自动修正漏识别和错类型。
4. LLM输出JSON合法，不代表实体有原文证据；保存原文跨度并检查类型与偏移。
5. 模型选择不能单凭500样本、50ms或98%F1固定阈值；要测实际延迟和错误成本。
6. 原文提示词提出的CoNLL类别审计要结合目标标签体系，不能不检查直接迁移。
7. 原文领域偏移（Domain shift）：在 CoNLL 上训练的 NER 用在法律合同上，表现比一个地名词典还差；应在自己的领域上微调（见 6.3 全译）。
8. 原文嵌套实体（Nested entities）：如 “Bank of America Tower” 同时是 ORG 与 FACILITY；标准 BIO 无法表示重叠跨度，需要嵌套 NER（多遍或基于跨度的模型），单层 BIO 这一边界见本篇 2.1、2.2 既有讲解。
9. 原文长实体（Long entities）：如 “United States Federal Deposit Insurance Corporation”，token 级模型有时会切开；用 `aggregation_strategy` 或后处理（注意本篇第 3 条：聚合只能整理已有标签）。
10. 原文稀疏类型（Sparse types）：DRUG_BRAND、ADVERSE_EVENT、DOSE 这类医学标签通用模型没有概念；起点是 Scispacy 与 BioBERT。
11. 原文边界（第 5 步）：BiLSTM-CRF 相对手工特征 CRF 的增益是可测量的，但小于预期——除非有数万条带标签的句子。
12. 原文边界（Ship It）：带标签样本不足 500 条时不要推荐微调 transformer（除非已有预训练领域模型）；用户提到“生产规模”而标签集仍与 CoNLL-2003 相同，要先做一次地名词典审计。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节要求把下面这份技能文件保存为 `outputs/skill-ner-picker.md`。原课技能文件内容全文翻译：

保存路径：`outputs/skill-ner-picker.md`。前置字段：名称 `ner-picker`；描述“为给定的抽取任务挑选合适的 NER 方法。”；版本 `1.0.0`；阶段 `5`；课 `06`；标签 `[nlp, ner, extraction]`。

给定一段任务描述（领域、标签集合、语言、延迟、数据量），输出：

1. 方法。规则 + 地名词典、CRF、BiLSTM-CRF，或 transformer 微调。
2. 起步模型。点名它（spaCy 模型 ID、Hugging Face 检查点 ID，或“自定义，从零训练”）。
3. 标注策略。BIO、BILOU 或基于跨度。用一句话说明理由。
4. 评估。使用 `seqeval`。始终报告实体级 F1（不是 token 级）。

当带标签样本少于 500 条时，拒绝推荐微调 transformer——除非用户已经有一个预训练的领域模型。遇到嵌套实体时，标记为需要基于跨度或多遍扫描的模型。如果用户提到“生产规模”而标签集与 CoNLL-2003 相比没有变化，要求先做一次地名词典审计。

（补充，既有内容保留）

下面是原课 Ship It 的中文学习版，直接保存在本篇，不另外创建输出文件。原文中的固定样本数禁令、性能保证等，只能作为待验证建议，不能当作普遍定律。

~~~markdown
给任务、语言、领域、标签集合、数据与延迟约束，选择规则/CRF/神经候选；说明BIO或span表示、模型和标签映射；设计实体级严格P/R/F1及类型分解；测试嵌套、长实体、领域词和原文偏移。不可将原文参考输出写成已验证结果。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译：

1. （Easy）实现 `bio_to_spans`（`spans_to_bio` 的逆操作），并在 10 个句子上验证往返一致性。
2. （Medium）在上面的 sklearn-crfsuite CRF 上，用 CoNLL-2003 英文 NER 数据集训练。用 `seqeval` 报告逐实体类型的 F1。典型结果：约 84 F1（原课参考）。
3. （Hard）在一个领域专用的 NER 数据集（医学、法律或金融）上微调 `distilbert-base-cased`。与 spaCy 小模型比较。记录数据泄漏检查，并写下哪些结果出乎你的意料。

（补充，既有练习与验收标准保留）

1. Easy：对10句合法非重叠跨度做BIO往返；再单独测试孤立I、相邻同类型实体和空句，记录处理约定。
2. Medium：在CoNLL-2003训练CRF，用seqeval报告逐实体类型F1；原课约84是参考，不是验收保证。
3. Hard：用领域NER数据微调distilbert-base-cased，与spaCy小模型比较。按文档划分避免同句/同文泄漏，保存子词与实体跨度对齐规则。

## 十、术语与完成标准

原课 Key Terms 表（6 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| NER | 抽取名字 | 给 token 跨度标上类型（PERSON、ORG、GPE、DATE……）。 |
| BIO | 标注方案 | `B-X` 开始，`I-X` 延续，`O` 在实体之外。 |
| BILOU | 更好的 BIO | 增加 `L-X`（最后一位）、`U-X`（单个单元），边界更干净。 |
| CRF | 结构化分类器 | 对标签之间的转移建模，而不只是发射。强制序列合法。 |
| 嵌套 NER（Nested NER） | 重叠实体 | 一个跨度与它内部某个子跨度是不同类型的实体。BIO 表达不了这种情况。 |
| 实体级 F1（Entity-level F1） | 真正的 NER 指标 | 预测跨度必须与真实跨度完全匹配。token 级 F1 会高估准确率。 |

（补充，既有术语速览保留）

span：半开区间实体跨度；gazetteer：实体词典；emission：每位置标签得分；transition：相邻标签转移得分；CRF：条件序列模型；entity-level F1：边界与类型一起匹配。

完成检查：

- 能在token索引与字符偏移间明确区分。
- 能识别原文神经头尚未包含CRF。
- 能解释软转移学习不等于硬BIO约束。
- 能对合法BIO往返并设计非法输入测试。

## 十一、验证范围与来源许可

2026-12-26 重写记录：按“原文完整翻译＋补充，只多不少”的规范重写本篇。本次补译的原文内容：篇首来源行末尾补入原课一句话导语与元信息（类型 Build、语言 Python、前置第五阶段第 02 课与第 03 课、时长约 75 分钟）；一节 The Problem 三段逐句全译；二节 The Concept 的 BIO 标注段、原课 BIO 标注示例块、多 token 链式说明、架构演进五条（规则 / HMM / CRF / BiLSTM-CRF / Transformer）与 `ner-bio-tagging` 插图；四节 Build It 各 Step 的原文说明（Step 1 无说明文字，仅有交互示例；Step 2 的“特征是胜负手”导语与 word_shape 说明；Step 3 的词典说明；Step 4 的 CRF 导语与 c1/c2/all_possible_transitions 说明；Step 5 的 BiLSTM-CRF 导语与 torchcrf 说明）；六节 Use It 的 spaCy 与 Hugging Face 输出说明、aggregation_strategy 说明，6.1 基于 LLM 的 NER（导语、四条方案与生产建议）、6.2 经典 NER 仍胜出的四条场景、6.3 崩掉的四条（Domain shift、Nested entities、Long entities、Sparse types）；八节 Ship It 的技能文件全文（含 `outputs/skill-ner-picker.md` 与 front matter 字段）；九节 Exercises 三道题的完整题面（保留 Easy/Medium/Hard 标注）；十节 Key Terms 6 行三列表；十一节 Further Reading 4 条。公式：新增 4 处 `$$…$$` 并各配“公式解读”（2.1 的 BIO 合法序列约束、BIO 跨度表示；2.2 的 HMM 发射/转移联合概率、实体级 Precision/Recall/F1 严格匹配），其中 HMM 与实体级 F1 两式是把原课文字定义记号化、未自创数字，“约 84 F1”“11-12%”等均标为原课参考。插图：原文 `ner-bio-tagging` 交互图按原位置写在 2.2 的原文译文之后（一句话说明见括号）。旧内容归位：零节 0.1—0.5（含 0.3 的算例、三张 ~~~text 块与 0.5 的检查）原样保留；一节旧概括移到原文译文之后并标“（补充，既有概括保留）”；旧二节没有小节编号的正文与三处“（补充 2026-11-06）”内容按主题归位——BIO 解释、BIO 牌面表与两条隐藏规则、span 的 token 索引说明、token 索引与字符偏移的 ~~~text 示例归入 2.1（标“（补充，既有内容保留）”）；方法路线段、五代方法对照表、“token 准确率被 O 抬高”的算账与 ~~~text 对照归入 2.2（标“（补充，既有内容保留）”）；旧 `### 2.9 用一个小例子把概念串起来（补充）` 因新编号顺延为 `### 2.3 用一个小例子把概念串起来（补充）`，标题文字未改、正文原样保留、旧编号已在本记录注明；三节、五节整节原样保留；四节五个旧代码块（spans_to_bio/bio_to_spans 与 pycon 示例、token_features/word_shape、三个 GAZETTEER 与 rule_based_ner、to_features/crf.fit、BiLSTM_CRF_Head）与全部旧注释逐字保留，旧讲解移到各 Step 原文说明之后并标“（补充，既有内容保留）”；六节旧代码块（spaCy、HF pipeline）与两段 ~~~text 输出块、旧讲解段原样保留（旧代码即原文代码，保留旧块）；七节原有 6 条原样保留，续编第 7—12 条（领域偏移、嵌套实体、长实体、稀疏类型、Step 5 的 CRF 增益边界、Ship It 的 500 样本与词典审计）；八节旧中文模板块逐字保留；九节旧练习 3 条原样保留；十节旧术语速览与完成检查原样保留。旧交叉引用：旧文中的“4.1—4.5”“4.5”“零节 0.3”“第五节”等编号与重写后一致，无需修正。原有全部围栏块（~~~bash、~~~python、~~~pycon、~~~text、~~~markdown 许可块）零改动；本次只做写作与静态核对，未运行任何代码、未安装依赖、未下载模型或数据，旧的验证说明逐字保留在下方。

原文 Further Reading 部分的中译：

- 朗普勒（Lample）等，《命名实体识别的神经架构》（Neural Architectures for Named Entity Recognition，2016）——BiLSTM-CRF 那篇论文。经典必读。
- 德夫林（Devlin）等，《BERT：深度双向 Transformer 的预训练》（BERT: Pre-training of Deep Bidirectional Transformers，2018）——提出了后来成为标准的 token 分类范式。
- [spaCy 语言特性——命名实体](https://spacy.io/usage/linguistic-features#named-entities)——`Doc.ents` 与 `Span` 上每个属性的实用参考。
- [seqeval](https://github.com/chakki-works/seqeval)——正确的指标库。永远用它。

原课 Build It 共 5 个分段，相关代码和示例均嵌入本篇；Use It 的代码也保留。正文必要的补充入口会明确标为补充，不冒充原文代码。Python 代码做静态语法检查；含交互提示符、展示输出或占位的片段单独标识，不假装可以直接作为完整脚本运行。具体执行结果以第五节及章节导航的验证记录为准；未执行的训练、下载、外部模型/API 结果不写成实测。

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
