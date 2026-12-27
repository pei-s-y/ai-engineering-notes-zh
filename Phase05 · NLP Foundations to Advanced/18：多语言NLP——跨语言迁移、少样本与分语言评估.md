# 18：多语言NLP——跨语言迁移、少样本与分语言评估

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。
> 2026-11-06 增补「零、初学者先读」与正文概念补充（zero-shot两层含义、tokenization三税）；当日与原课网页版核对。零节中英对齐小例的余弦已用本机Python标准库复核。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/05-nlp-foundations-to-advanced/18-multilingual-nlp) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/18-multilingual-nlp/docs/en.md)。原题：Multilingual NLP。原文一句话导语：“一个模型，100 多种语言，其中大多数语言零训练数据。跨语言迁移是 2020 年代实实在在的奇迹。”原文元信息：类型 Learn；语言 Python；前置 第五阶段第 04 课（GloVe、FastText、子词）、第五阶段第 11 课（机器翻译）；时长约 45 分钟。

## 零、初学者先读：一个模型，一百种语言

> 2026-11-06 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。本课共享子词的直觉来自[第04课](<04：GloVe、fastText与子词表示.md>)的 BPE，句向量对齐则延续[第03课](<03：词向量与从零实现 Word2Vec.md>)的“地图”比喻——只是这次地图上住着一百种语言。

### 0.1 先理解这一课在做什么

现实是残酷的资源不均：英语有几十亿标注样本，乌尔都语只有几千，很多语言几乎为零。不可能每种语言从零训一个模型——于是**多语言模型**把一百种语言塞进同一个词表、同一套参数，让英语上学到的任务能力“顺便”迁移到别的语言。类比：会西班牙语的人学意大利语特别快——不是因为天赋，而是两种语言在大脑里共享了大量结构；多语言预训练就是逼着模型把这种共享结构学进权重里。

本课三个核心动作：**zero-shot 跨语言迁移**（只用英语标注微调，直接测别的语言）；**few-shot**（再补100~500条目标语言标注，通常是最划算的一笔投入）；**分语言评估**（每种语言单独报指标——总分好看不等于每种语言都行）。最后一条是本课的价值观：多语言系统最常见的翻车方式，就是用平均分掩盖了长尾语言的失败。

（补充展开）一个提前打的预防针：“一个模型支持100种语言”里的“支持”只是**预训练语料里见过**，不等于每种语言效果都好。语料占比、文字体系离拉丁字母多远、分词器覆盖，都在暗中决定每种语言的真实待遇——本课反复强调的分语言评估，就是在对抗“支持”这个词带来的错觉。另一个易混点：本课的向量对齐（0.3）说的是**句级**跨语言对齐，与[第04课](<04：GloVe、fastText与子词表示.md>)词级静态向量的跨语言能力是两回事——前者靠多语言编码器，后者需要专门的跨语言映射。

### 0.2 本课术语先翻成白话

- 多语言模型（multilingual model）=一套参数、一个共享词表，服务多种语言
- 共享子词（shared subword）=不同语言里同一词素切成同一token，如英语/意语的 anti- 共用一个编号
- 跨语言迁移（cross-lingual transfer）=在源语言上训练，在目标语言上使用
- zero-shot=无目标语言标注（本课有两层含义，见2.1补充，小心混用）
- few-shot=补少量目标语言标注做微调（原课语境：100~500条）
- mBERT/XLM-R=第一代多语言编码器/当前的跨语言基线（CommonCrawl预训练）
- XLM-V=词表扩到100万token的XLM-R变体，对低资源语言更友好
- mT5/NLLB=多语言生成模型/200语言翻译模型的代表
- 交叉语言一致性（cross-lingual consistency）=同一句话换语言，预测应不变
- byte fallback=生僻字符退回原始字节表示，永不OOV
- 语言亲缘（typological similarity）=语言间类型学/谱系距离，预测迁移效果的先验
- fertility（分词膨胀）=平均每词切出几个token，多则上下文吃紧
- 分语言评估（per-language evaluation）=按语言分别报告指标，不用总平均
- 跨语言一致性=同义不同语言的句子应得到相同预测，差距本身是指标

### 0.3 用小数字走一遍

**中英各3句的跨语言对齐。** 设一个二维玩具“语义空间”：第1维=话题（负=动物，正=科技），第2维=情绪（正=赞美，负=投诉）。3对句子（**直觉化假设值，真实模型是384+维、坐标从数据学出来，没人手写**，道理与[第03课](<03：词向量与从零实现 Word2Vec.md>)“地图是学出来的”相同）：

| 句子 | 向量 | 含义 |
|---|---|---|
| e1 The cat is sleeping. | [0.8, −0.6] | 动物话题、平静 |
| z1 猫在睡觉。 | [0.75, −0.65] | 同上（中文版） |
| e2 This phone is amazing. | [−0.6, 0.8] | 科技话题、赞美 |
| z2 这部手机太棒了。 | [−0.65, 0.75] | 同上（中文版） |
| e3 I want a refund. | [−0.75, −0.6] | 消费话题、投诉 |
| z3 我要退款。 | [−0.7, −0.65] | 同上（中文版） |

手算余弦（以 e1、z1 为例：点积=0.8×0.75+(−0.6)×(−0.65)=0.99；两向量长度≈1、≈0.99，相除后≈0.997）：

~~~text
cos(e1, z1) = 0.99/(1×0.9925) ≈  0.997   ← 翻译对：同义跨语言，几乎同向
cos(e2, z2) ≈  0.997
cos(e3, z3) ≈  0.997
cos(e1, z2) ≈ −0.977                      ← 动物 vs 科技赞美：背道而驰
cos(e1, z3) ≈ −0.178                      ← 动物平静 vs 消费投诉：无关
~~~

**跨语言检索**立刻能用：中文查询 z2“这部手机太棒了”，在英文文档{e1,e2,e3}里找最近邻——e2 的0.997一骑绝尘，召回正确。这就是[第14课](<14：信息检索——BM25、稠密向量、RRF与重排.md>)稠密检索的多语言版：查询和文档**不同语言**也能配上对，前提是编码器把两种语言放进同一坐标系。

**否定句陷阱**（呼应2.4）：“猫没有睡觉。”与“猫在睡觉。”词面只差一个“没有”，真实多语言编码器里两者的向量也常常很近——这是缺点不是功能，评估必须放这类困难对。同理，本课的 zero-shot 分类若英文准确率高、某语言低，总平均会掩盖这个洞——分语言报告是唯一的诚实做法。

以上是用于理解的算例，不是新增的模型实测。读下面的代码时，把每个环节先对应回这里。

### 0.4 怎样连接到正文代码

三个 Build It 分段对应三件事：4.1 的 classify 是“零样本分类”的 NLI 套路——把每个候选标签造成一句假设（“这段文字是关于{}的”），与原文拼对送进模型，读 entailment 分数——注意源码 `logits[0]` 的 softmax 取下标2是**硬编码**，换 checkpoint 必须查 model.config.id2label；4.2 的 pairs/encode 是0.3对齐实验的真身（paraphrase-multilingual-MiniLM-L12-v2 编码、归一化、点积）；4.3 的 few_shot_finetune 与第五节 few_shot_with_padding 是 few-shot 路线（后者补了动态padding这一课明确要求的修正）。第五节的 tokens_per_word 可以自查 fertility——分词膨胀在哪种语言上最严重，一目了然。

### 0.5 理解检查（含参考答案）

**问题1：** “用英语标注微调、直接测印地语”和“给模型一段文字和几个候选标签、不给任何任务标注”——都叫 zero-shot，是一回事吗？

**参考答案：** 不是。前者是**跨语言迁移**的zero-shot（有源语言标注、无目标语言标注）；后者是**NLI零样本分类**（用蕴含关系替代任务标注）。本课两段代码各用一层，混着说会说不清。

**问题2：** 英文准确率90%、阿拉伯语70%，总平均85%——这个系统“多语言合格”吗？

**参考答案：** 不合格。总平均掩盖长尾：阿拉伯语的30%缺口才是要解决的事。分语言报告+跨语言一致性+实体级测试，才能暴露真实覆盖。

**问题3：** 某语言 fertility=3 意味着什么？

**参考答案：** 该语言平均每个词切成3个token：同样的意思要多花约3倍token——上下文窗口、训练效率、推理成本三头受害；且这不是“多练练能解决”的问题，要在选型时就挑对该语言分词覆盖好的模型。

能解释这个小例后，继续阅读下文“核心概念与推导”。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

英语有几十亿条标注样本。乌尔都语有几千条。迈蒂利语（Maithili）几乎一条都没有。任何服务全球受众的实用 NLP（自然语言处理）系统，都必须在长尾语言上工作——那些语言根本没有任务专用的训练数据。

多语言模型解决这个问题的办法，是同时在许多语言上训练一个模型。共享表示让模型能把在高资源语言上学到的技能迁移到低资源语言上。用英语情感分析微调模型，它开箱即用就能在乌尔都语上给出出人意料地好的情感预测。这就是零样本跨语言迁移（zero-shot cross-lingual transfer），它重塑了 NLP 面向世界交付的方式。

本课会点名这些取舍、那些经典模型，以及一个会让初次做多语言工作的团队栽跟头的决定：为迁移挑选源语言。

（补充，既有概括保留）

英文有数据，不代表中文、印地语、阿拉伯语也有相同覆盖。本课学习利用共享模型跨语言迁移，并检验每种语言的效果，而非只看总体均分。

## 二、核心概念与推导

（原文插图：`multilingual.svg`——通过共享的多语言嵌入空间实现跨语言迁移。）

### 2.1 共享词表、共享表示与跨语言迁移（原文 The Concept）

原文导语：原课 The Concept 一节没有引导段，直接给出四个要点。

原文：**共享词表（Shared vocabulary）。** 多语言模型使用一个在全部目标语言文本上训练出来的 SentencePiece 或 WordPiece 分词器。词表是共享的：同一个子词单元在相近的语言里代表同一个词素。英语和意大利语里的 `anti-` 得到同一个 token。

原文：**共享表示（Shared representation）。** 一个在许多语言上做过掩码语言建模（masked language modeling）预训练的 Transformer，会学到不同语言里语义相近的句子产生相近的隐藏状态。mBERT、XLM-R 和 NLLB 都表现出这一点。英语里“cat”的嵌入聚在法语“chat”和西班牙语“gato”的嵌入附近，整句的嵌入也是如此。

原文：**零样本迁移（Zero-shot transfer）。** 在一种语言的标注数据上微调模型（通常是英语）。推理时，把它跑在模型支持的任何其他语言上。不需要目标语言的标注。对于类型学上相近的语言结果很强，对距离远的语言则较弱。

原文：**少样本微调（Few-shot fine-tuning）。** 在目标语言里加入 100—500 条标注样本。在分类任务上，准确率会跳到英语基线的 95%—98%。这是多语言 NLP 中性价比最高的一根杠杆。

（补充，既有内容保留）

多语言模型共享词表和参数，使不同语言可借助共同表示迁移任务。共享子词并不保证所有同义词天然对齐，跨语言能力取决于预训练、语言覆盖和下游数据。

（补充 2026-11-06）“共享子词”为什么能通向“共享语义”，链条分三步想：一、英语 anti- 和意语 anti- 切成同一个token（[第04课](<04：GloVe、fastText与子词表示.md>)的 BPE 在百语混合语料上学词表，自然会这样切）；二、两种语言的相似句子里反复出现这些共享token，模型的内部表示被迫把它们放在相近位置；三、预训练够久之后，整句的表示也对齐了——0.3 的玩具对齐（cos≈0.997）就是这条链条的终点产物。注意链条的每一步都靠数据分布“顺便”达成，没人手工规定哪个token对应哪个词义，所以“共享”是统计倾向不是保证：预训练里占比小的语言，对齐质量就差——这正是低资源语言三重税的根源。

zero-shot跨语言迁移：在源语言训练，在没有目标语言标注训练的条件下测试目标语言。few-shot：加入少量目标语言标签微调。本课第一段还有“用NLI做零样本类别分类”的另一层zero-shot含义，需与跨语言迁移分开。

（补充 2026-11-06）两层 zero-shot 的对照表（本课最容易混的一对概念）：

| | 跨语言迁移的 zero-shot | NLI 零样本分类的 zero-shot |
|---|---|---|
| “零”掉的是什么 | 目标语言的**标注**（源语言有标注） | 任务的**全部标注**（借蕴含推理顶替） |
| 用的什么模型 | 在源语言微调过的任务头 | NLI/蕴含模型原样使用 |
| 正文代码 | 4.3 few_shot_finetune 的英文版 | 4.1 classify 的 NLI 套路 |
| 典型坑 | 目标语言效果差却只报平均分 | 假设模板别扭（This text is about positive）拉低分数 |

（补充 2026-11-06）few-shot 为什么“最划算”：原课参考——100~500条目标语言标注，通常能把准确率拉到英文基线的95%~98%。直觉是迁移已经把路修到门口，几百条标注只是把最后一段路铺平；而从零标注到第一条标注之间才是最大的跳跃。注意这是原课的经验数字，不是任何任务都保底，低资源+文字体系覆盖差的组合可能差得远。

### 2.2 模型谱系（原文 The models）

原文导语：原课 The models 一节没有引导段，直接给出模型对照表。

原文（模型表）：

| 模型 | 年份 | 覆盖 | 备注 |
|---|---|---|---|
| mBERT | 2018 | 104 种语言 | 在维基百科上训练。第一个实用的多语言语言模型。在低资源上偏弱。 |
| XLM-R | 2019 | 100 种语言 | 在 CommonCrawl 上训练（比维基百科大得多）。确立了跨语言基线。Base 270M，Large 550M。 |
| XLM-V | 2023 | 100 种语言 | XLM-R 配上 1M token 的词表（对比 250k）。在低资源上更好。 |
| mT5 | 2020 | 101 种语言 | 用于多语言生成的 T5 架构。 |
| NLLB-200 | 2022 | 200 种语言 | Meta 的翻译模型；包含 55 种低资源语言。 |
| BLOOM | 2022 | 46 种语言 + 13 种编程语言 | 多语言训练的开放 176B 大语言模型。 |
| Aya-23 | 2024 | 23 种语言 | Cohere 的多语言大语言模型。在阿拉伯语、印地语、斯瓦希里语上很强。 |

原文：按用例挑选。分类任务用 XLM-R-base 是稳妥的默认选择。生成任务根据是翻译还是开放生成来选 mT5 或 NLLB。LLM 式的工作配 Aya-23，或者用显式的多语言提示词配 Claude。

（补充，既有内容保留）

模型谱系：mBERT/XLM-R偏编码理解；XLM-V扩展词表；mT5偏生成；NLLB偏翻译；BLOOM、Aya等是多语言生成模型示例。课程型号/语言数是源文背景，不当作当前排行榜或可用性承诺。

### 2.3 源语言的选择（2026 年研究）（原文 The source-language decision (2026 research)）

原文导语：多数团队默认把英语当作微调的源语言。近期研究（2026）表明这经常是错的。

原文：语言相似度预测迁移质量的能力，比原始语料规模更强。对斯拉夫语系的目标，德语或俄语常常胜过英语。对印度语系的目标，印地语常常胜过英语。**qWALS** 相似度指标（2026，基于世界语言结构图册 WALS 的特征）把这量化了。**LANGRANK**（Lin 等，ACL 2019）是一个独立的、更早的方法，它从语言相似度、语料规模和发生学亲缘关系的组合来给候选源语言排序。

原文：实用规则：如果你的目标语言有一个类型学上接近的高资源亲属语言，先试着在那个语言上微调，然后再与英语微调的结果比较。

（原文插图 `n5-crosslingual-bridge`：一张跨语言桥示意图——左侧是英文带标注数据（fine-tune here），右侧是乌尔都语无标注数据（zero-shot here），一个微调好的任务头（fine-tuned task head）沿着中间的“共享空间”桥从左侧迁移到右侧，右栏三个对勾依次点亮。）

（补充，既有内容保留）

源语言不必永远英文：可以比较语言亲缘、类型特征、数据量、领域与标注质量。原文LANGRANK与qWALS是来源不同的方法，具体研究结论不应简化成“相近语言必胜”。

（补充 2026-11-06）源语言选择的直觉版：微调数据像教材，目标语言像学生——**教材的语言离学生的母语越近，同样的页数教得越多**。给斯拉夫语系目标训德语/俄语源，常常好于英语源；给印地语目标，印地语的亲缘高资源语言常好于英语。但这只是先验不是定律：领域匹配、标注质量都可能反超亲缘（法律英语源可能好过口语化的近亲语言源），所以原课的建议是“先试亲缘近的，再和英语源对比”而不是直接换。

### 2.4 用一个小例子把概念串起来（补充）

同义英法句向量通常较近，可以英文query召回法语文档；但“猫在睡觉”与“猫没有睡觉”也可能词面很近。分别测每种语言和这类困难对，才能知道向量究竟支持什么任务。英文准确率高、阿拉伯语低时，总平均好看并不代表覆盖合格。

## 三、操作前准备

原课 Build It 开头没有额外的前置说明，直接进入第 1 步；以下保留旧笔记的依赖与环境说明。

~~~bash
python -m pip install torch transformers sentence-transformers datasets accelerate
~~~
第一段模型较大，4060能否运行取决于显存、精度与序列长度，不默认保证。三个例子重复使用model变量：分段运行或给分类器/向量器不同名字，避免第二段覆盖第一段模型。

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 3 步（零样本跨语言分类 → 多语言嵌入空间 → 少样本微调策略）。旧笔记 3 个代码块已含原课代码（并多出少量中文注释），下列各节逐字保留旧代码块，只补译原课代码前后的说明；同一段代码不重复贴两份。

### 4.1 第 1 步：零样本跨语言分类——用多语言NLI做候选分类

原文导语：原课本步代码前没有说明文字，直接给出分类函数：对每个候选标签套一句假设模板，用模型判断原文是否蕴含这句假设。

~~~python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tok = AutoTokenizer.from_pretrained("joeddav/xlm-roberta-large-xnli")
model = AutoModelForSequenceClassification.from_pretrained("joeddav/xlm-roberta-large-xnli")


# 逐候选构造NLI假设，核对模型标签编号。
def classify(text, candidate_labels, hypothesis_template="This text is about {}."):
    scores = {}
    for label in candidate_labels:
        hypothesis = hypothesis_template.format(label)
        inputs = tok(text, hypothesis, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        entail_score = torch.softmax(logits, dim=-1)[2].item()
        scores[label] = entail_score
    return dict(sorted(scores.items(), key=lambda x: -x[1]))


print(classify("I love this product!", ["positive", "negative", "neutral"]))
print(classify("मुझे यह उत्पाद पसंद है!", ["positive", "negative", "neutral"]))
print(classify("J'adore ce produit !", ["positive", "negative", "neutral"]))
~~~

原文：一个模型，三种语言，同一个 API。在 NLI（自然语言推理）数据上训练的 XLM-R，通过蕴含（entailment）技巧能很好地迁移到分类任务上。

$$s_{\text{entail}}(c) = \operatorname{softmax}\!\left(\mathrm{logits}(x, h_c)\right)[2], \qquad h_c = \text{hypothesis\_template.format}(c)$$

公式解读：对应代码 `hypothesis = hypothesis_template.format(label)`、`logits = model(**inputs).logits[0]` 与 `entail_score = torch.softmax(logits, dim=-1)[2].item()`。原文 $x$ 与“把候选标签 $c$ 填进假设模板得到的句子” $h_c$ 拼成输入对送入模型，输出三个 logits（NLI 惯例下依次为蕴含／中性／矛盾），softmax 后取下标 2 的“蕴含”概率当作候选 $c$ 的分数；`classify` 最后按分数从高到低排序返回。下标 2 是按该 checkpoint 的标签顺序硬编码的——旧讲解已经要求换模型时核对 `model.config.id2label`。

（补充，既有内容保留）

为每个候选标签生成假设，将原文与假设作为输入对。源码硬编码第2号logit为entailment，应查model.config.id2label确认；不是所有checkpoint都按同样顺序。对情感任务，This text is about positive并不自然，宜用The sentiment is {}等模板并评估。

### 4.2 第 2 步：多语言嵌入空间——比较跨语言句向量

原文导语：原课本步代码前没有说明文字，直接给出编码并比较句向量的循环。

~~~python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

pairs = [
    ("The cat is sleeping.", "Le chat dort."),
    ("The cat is sleeping.", "El gato está durmiendo."),
    ("The cat is sleeping.", "Die Katze schläft."),
    ("The cat is sleeping.", "The dog is barking."),
]

for eng, other in pairs:
    emb_eng = model.encode([eng], normalize_embeddings=True)[0]
    emb_other = model.encode([other], normalize_embeddings=True)[0]
    sim = float(np.dot(emb_eng, emb_other))
    print(f"  {eng!r} <-> {other!r}: cos={sim:.3f}")
~~~

原文：翻译句在嵌入空间里落得很近。另一句不同的英文落得更远。正是这一点让跨语言检索、聚类和相似度计算得以成立。

$$\cos(e_{\text{eng}}, e_{\text{other}}) = e_{\text{eng}}\cdot e_{\text{other}} = \frac{e_{\text{eng}}\cdot e_{\text{other}}}{\|e_{\text{eng}}\|\,\|e_{\text{other}}\|}\quad(\text{已归一化})$$

公式解读：代码里 `normalize_embeddings=True` 先把两个句向量归一化成单位长度，所以 `np.dot(emb_eng, emb_other)` 的点积就等于余弦相似度（分母 $\|e_{\text{eng}}\|=\|e_{\text{other}}\|=1$）。$e_{\text{eng}}$ 是英文句的嵌入，$e_{\text{other}}$ 是另一语言句子的嵌入。原课结论：翻译对“落得很近”（余弦高），与英文句意思不同的句子“落得更远”（余弦较低）。旧 0.3 的玩具对齐（cos≈0.997）就是这条式子的手算版。

（补充，既有内容保留）

将英文及其法语、西语、德语翻译分别编码，归一化后点积比较。预期翻译相似度通常高于不相关句，但不是必须达到某个固定值；还应加同主题不同事实的困难负样本。

### 4.3 第 3 步：少样本微调策略——目标语言少样本微调

原文导语：原课本步代码前没有说明文字，直接给出微调函数。

~~~python
from transformers import TrainingArguments, Trainer
from datasets import Dataset


# 教学训练入口，变长输入需添加动态padding。
def few_shot_finetune(base_model, base_tokenizer, examples):
    ds = Dataset.from_list(examples)

    def tokenize_fn(ex):
        out = base_tokenizer(ex["text"], truncation=True, max_length=128)
        out["labels"] = ex["label"]
        return out

    ds = ds.map(tokenize_fn)
    args = TrainingArguments(
        output_dir="out",
        per_device_train_batch_size=8,
        num_train_epochs=5,
        learning_rate=2e-5,
        save_strategy="no",
    )
    trainer = Trainer(model=base_model, args=args, train_dataset=ds)
    trainer.train()
    return base_model
~~~

原文：对于 100—500 条目标语言样本，`num_train_epochs=5` 和 `learning_rate=2e-5` 是安全的默认值。更高的学习率会导致多语言对齐崩溃，最终得到一个“只会英语”的模型。

（补充，既有内容保留）

examples需为text与整数label的字典列表，标签要符合分类头定义。原示例未显式给tokenizer/data_collator，变长输入默认拼batch可能失败，应补DataCollatorWithPadding。训练后要在独立目标语言集评估，5epoch/2e-5只是起点。

## 五、把代码运行起来：补充入口与检查

补充：训练前使用动态padding，并避免由上一段的SentenceTransformer误传给Trainer。
~~~python
from transformers import DataCollatorWithPadding
# 在few_shot_finetune函数中创建Trainer时增加：
# data_collator=DataCollatorWithPadding(base_tokenizer)
# 保留已编码的labels；为每个batch自动补齐输入长度。

def tokens_per_word(tokenizer, text):
    words = text.split()
    if not words:
        return 0.0
    return len(tokenizer.encode(text, add_special_tokens=False)) / len(words)
~~~
空格分词的指标仅适合采用空格分词的比较协议，中文不能直接把整句当一个词。分别记录语言、样本数、准确率/宏F1和错误例，模型分数与微调本次未运行。

### 补充：将微调片段补成动态padding版

下面是明确修改后的教学版本，不是原文原样代码。修正输入批次长度处理，同时去除不再需要的原文text列；保存模型、验证划分、指标和超参搜索仍需你按数据补充，本次不训练。

~~~python
from datasets import Dataset
from transformers import Trainer, TrainingArguments, DataCollatorWithPadding

def few_shot_with_padding(base_model, base_tokenizer, examples):
    if not examples:
        raise ValueError("examples不能为空")
    raw = Dataset.from_list(examples)
    def encode_example(example):
        encoded = base_tokenizer(example["text"], truncation=True, max_length=128)
        encoded["labels"] = example["label"]
        return encoded
    encoded = raw.map(encode_example, remove_columns=raw.column_names)
    args = TrainingArguments(
        output_dir="out",
        per_device_train_batch_size=8,
        num_train_epochs=5,
        learning_rate=2e-5,
        save_strategy="no",
        report_to="none",
    )
    trainer = Trainer(
        model=base_model,
        args=args,
        train_dataset=encoded,
        data_collator=DataCollatorWithPadding(base_tokenizer),
    )
    trainer.train()
    return base_model
~~~

examples形如[{"text":"a sentence","label":0}, ...]。label必须与分类头同义，例如不能把情感的0/1直接塞进原NLI头而不约定含义；真正换任务应建立合适的分类头与标签映射。

## 六、Use It：使用现成工具

### 6.1 真正有效的评估（原文 Evaluation that actually works）

原文导语：这个原文小节位于 Build It 之后、Use It 之前，没有引导段，直接列出四条评估做法。

原文：

- **分语言准确率（Per-language accuracy on held-out sets）。** 不要在语言之间聚合。聚合会掩盖长尾。
- **与单语基线对比（Benchmark against monolingual baseline）。** 对于数据足够的语言，从零训练的单语模型有时会胜过多语言模型。去测。
- **实体级测试（Entity-level tests）。** 目标语言中的命名实体。多语言模型对离拉丁字母很远的文字，分词往往偏弱。
- **跨语言一致性（Cross-lingual consistency）。** 两种语言里的同一含义应当产生相同的预测。测量这个差距。

### 6.2 原文 Use It：2026 年的技术栈

原文导语：原课 Use It 一节先给出 2026 年的技术栈表。

原文（任务 → 推荐）：

| 任务 | 推荐 |
|---|---|
| 分类，100 种语言 | 微调过的 XLM-R-base（约 270M） |
| 零样本文本分类 | `joeddav/xlm-roberta-large-xnli` |
| 多语言句向量 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| 翻译，200 种语言 | `facebook/nllb-200-distilled-600M`（见第 11 课） |
| 生成式多语言 | Claude、GPT-4、Aya-23、mT5-XXL |
| 低资源语言 NLP | XLM-V，或在相关高资源语言上做领域特定的微调 |

原文：如果性能重要，永远为在目标语言上微调留出预算。零样本只是起点，不是最终答案。

### 6.3 分词税：低资源语言会出什么问题（原文 The tokenization tax）

原文导语：多语言模型在它的所有语言之间共享一个分词器。这个词表是在一个由英语、法语、西班牙语、中文、德语占主导的语料上训练的。对于这个主导集合之外的任何语言，有三种税在无声地叠加：

原文：

- **生育率税（Fertility tax）。** 低资源语言的文本，每个词被切成的 token 远多于英语。一个印地语句子可能需要等效英文句子 3—5 倍的 token。这 3—5 倍会吃掉你的上下文窗口、训练效率和延迟。
- **变体恢复税（Variant recovery tax）。** 每一个拼写错误、附加符号变体、Unicode 规范化不一致或大小写变化，在嵌入空间里都会变成一个冷启动的、毫不相关的序列。模型学不会母语者觉得一目了然的拼写对应关系。
- **容量溢出税（Capacity spillover tax）。** 前两种税消耗上下文位置、层深度和嵌入维度。留给真正推理的部分，系统性地少于同一个模型上高资源语言能得到的部分。

原文：实际的症状是：你的模型在印地语上训练正常，损失曲线看起来对，评估困惑度看起来合理，而生产输出却微妙地出错。形态学在句子中途崩溃。罕见屈折变得无法恢复。**你无法靠堆数据从一条坏掉的分词器里逃出来。**

原文：缓解办法：挑选一个对你的目标语言覆盖良好的分词器（XLM-V 的 1M-token 词表就是一个直接的修正）；在训练前，在留出的目标语言文本上核验分词生育率（fertility）；对真正的长尾文字使用字节级回退（SentencePiece 的 `byte_fallback=True`、GPT-2 风格的字节级 BPE），这样任何东西都不会 OOV。

（补充，既有内容保留）

分词fertility指每词产生多少token，影响上下文与成本。Unicode正规化、变体和稀有文字覆盖也影响表现；byte fallback可避免未知字节丢失，但不保证模型理解。

（补充 2026-11-06）原课把低资源语言的隐性代价叫“tokenization 三税”，一表记全（数字为原课参考量级）：

| 税 | 内容 | 直观后果 |
|---|---|---|
| fertility税 | 每词切成3~5倍token（印地语vs英语） | 同样意思吃3~5倍上下文、算力、延迟 |
| 变体恢复税 | 拼写变体、附加符号、Unicode正规化差异各自成为“生面孔” | 母语用户觉得显然的对应，模型认不出 |
| 容量挤占税 | 前两税吃掉上下文位置与模型容量 | 留给真正推理的预算系统性变少 |

三税合成的典型症状很隐蔽：训练正常、损失曲线正常、评估PPL正常，产出却 subtly 错——形态在中途崩掉、罕见屈折找不回。原课的结论值得背下来：**分词器坏了靠堆数据救不回来**，选型时就要验 fertility（正文第五节的 tokens_per_word 就是自查工具），长尾文字优先选带 byte fallback 的模型。

（补充，既有内容保留）

原文按分类、零样本、句向量、翻译和生成列工具，可作为候选列表，不是最新唯一选择。先核对语言、许可、显存、token长度，再做本领域对比。few-shot的100～500条可作为试验预算，而非保证达到英文效果95%～98%。模型未预训练覆盖的语言，也不能仅靠共享词表保证零样本质量。

## 七、失败模式、原文边界与工程注意

1. 推理建议model.eval()，并用no_grad；禁用梯度不自动关闭dropout。
2. 三类softmax的entailment分数按标签分别计算，不等于候选标签之间归一化概率。
3. 高学习率可能损伤迁移，但不会必然使模型变成“仅会英文”。
4. byte_fallback是训练/词表设计，不是对现有checkpoint随手打开就能兼容。
5. 原文固定3～5倍token税、性能比例与源语言优势需在具体tokenizer与数据上验证。
6. 分语言、实体、方言、拼写变体及跨语言一致性都要测；总平均会掩盖低资源语言失败。

原文边界（续编为第 7—9 条；原课没有独立的失败模式小节，以下均取自原课正文中的边界表述）：

7. 原文边界（第 3 步）：`num_train_epochs=5` 与 `learning_rate=2e-5` 是原课针对“100—500 条目标语言样本”给出的安全默认值；换数据量、模型规模或任务头时需重新调参（与旧第 3 条呼应）。
8. 原文边界（Use It 分词税一节）：“一个印地语句子可能需要等效英文句子 3—5 倍的 token”与“你无法靠堆数据从一条坏掉的分词器里逃出来”是原课在特定分词器与语料上的论断（与旧第 5 条呼应）；实际倍数要在自己的分词器与目标语言文本上实测 fertility。
9. 原文边界（源语言决策一节）：qWALS（2026，基于 WALS 特征）与 LANGRANK（Lin 等，ACL 2019）是来源不同的两种方法；“对斯拉夫语系目标德语或俄语常胜过英语”“对印度语系目标印地语常胜过英语”是原课的经验性表述，需以具体任务对比为准（与 2.3 节旧补充一致）。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节说明：保存为 `outputs/skill-multilingual-picker.md`——一份“为多语言 NLP 任务挑选源语言、目标模型与评测计划”的技能提示词。其 frontmatter 为 `name: multilingual-picker`、`description: Pick source language, target model, and evaluation plan for a multilingual NLP task.`、`version: 1.0.0`、`phase: 5`、`lesson: 18`、`tags: [nlp, multilingual, cross-lingual]`。原文正文（给定需求：目标语言、任务类型、每种语言的可用标注量）的中译：

1. **微调的源语言。** 默认英语；如果目标语言有一个类型学上接近的高资源亲属语言，查一下 LANGRANK 或 qWALS。
2. **基座模型。** XLM-R（分类）、mT5（生成）、NLLB（翻译）、Aya-23（生成式 LLM）。
3. **少样本预算。** 如果拿得到，先用 100—500 条目标语言样本起步。只有在标注不可行时才用零样本。
4. **评测计划。** 分语言准确率（不是聚合）、跨语言一致性、非拉丁文字上的实体级 F1。

原文剩余要求：拒绝在没有分语言评估的情况下交付多语言模型——聚合指标会掩盖长尾失败。把分词覆盖低的文字（阿姆哈拉语、提格利尼亚语、许多非洲语言）标出来，注明需要带字节回退的模型（带 `byte_fallback=True` 的 SentencePiece，或像 GPT-2 那样的字节级分词器）。

（以上是对原文提示词的中译；下面保留旧笔记的中文自查模板。）

下面是原课 Ship It 的中文学习版，直接保存在本篇，不另外创建输出文件。原文中的固定样本数禁令、性能保证等，只能作为待验证建议，不能当作普遍定律。

~~~markdown
列目标语言、领域、任务和标注量；比较英文源与相关高资源源语言；选择支持对应文字的模型，记录tokenizer覆盖与fertility。建立分语言held-out准确率/宏F1、实体测试与同义翻译一致性评价，再决定是否增加目标语言少样本。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译：

1. （Easy）在英语、法语、印地语、阿拉伯语上，每种语言取 10 个句子，运行零样本分类流水线。报告每种语言的准确率。你应该会看到法语很强、印地语不错、阿拉伯语参差不齐。
2. （Medium）用 `paraphrase-multilingual-MiniLM-L12-v2` 在一个小型的混合语言语料上构建跨语言检索器。用英语查询，检索任意语言的文档。测量 recall@5。
3. （Hard）为一个印地语分类任务，比较英语源与印地语源的微调。两种设定下都用 500 条目标语言样本做少样本微调。报告哪种源语言给出更好的印地语准确率，以及好多少。这是 LANGRANK 论点的一个微缩版。

（补充，既有练习与验收标准保留）

1. Easy：英、法、印地、阿拉伯语各10句手工标签，运行零样本分类，逐语言报告，不预设哪种语言一定更好。
2. Medium：建立混合语言语料，以英文查询检索所有语言文档，明确gold并测Recall@5。
3. Hard：比较英文源微调与印地语源微调，然后在两条路线中使用同一500条目标语言样本；控制初始模型、标签和划分，报告印地语增益。

## 十、术语与完成标准

原课 Key Terms 表（7 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 多语言模型（Multilingual model） | 一个模型，多种语言 | 跨语言共享词表与参数。 |
| 跨语言迁移（Cross-lingual transfer） | 在一种语言上训练，在另一种上运行 | 在源语言上微调，在没有目标语言标注的情况下评估目标语言。 |
| 零样本（Zero-shot） | 没有目标语言标注 | 不在目标语言上微调就直接迁移。 |
| 少样本（Few-shot） | 少量目标语言标注 | 用 100—500 条目标语言样本做微调。 |
| mBERT | 第一个多语言语言模型 | 在维基百科上预训练的 104 语言 BERT。 |
| XLM-R | 标准跨语言基线 | 在 CommonCrawl 上预训练的 100 语言 RoBERTa。 |
| NLLB | Meta 的 200 语言机器翻译 | No Language Left Behind。包含 55 种低资源语言。 |

（补充，既有术语速览保留）

multilingual：多语言；cross-lingual transfer：跨语言迁移；zero-shot：无目标训练标签；few-shot：少量目标标签；fertility：分词膨胀；language-specific evaluation：分语言评估。

完成检查：

- 能区分两种zero-shot含义。
- 能核查entailment编号。
- 能补动态padding。
- 能按语言汇报而非只报总分。

## 十一、验证范围与来源许可

原课 Build It 共 3 个分段，相关代码和示例均嵌入本篇；Use It 的代码也保留。正文必要的补充入口会明确标为补充，不冒充原文代码。Python 代码做静态语法检查；含交互提示符、展示输出或占位的片段单独标识，不假装可以直接作为完整脚本运行。具体执行结果以第五节及章节导航的验证记录为准；未执行的训练、下载、外部模型/API 结果不写成实测。

2026-12-26 重写记录：按“原文完整翻译＋补充，只多不少”的规范重写本篇。补译内容：篇首一句话导语与元信息（类型 Learn、语言 Python、前置第五阶段第 04 课与第 11 课、时长约 45 分钟）；一节 The Problem 三段逐句全译；二节按原文顺序全译 The Concept 四个要点（共享词表含英语／意大利语 `anti-`、共享表示含 mBERT／XLM-R／NLLB 与 cat／chat／gato、零样本迁移、少样本微调 100—500 条与 95%—98%），并把原文两个额外 H2 全译续编为 2.2 模型谱系（mBERT／XLM-R／XLM-V／mT5／NLLB-200／BLOOM／Aya-23 七行表与选型段）与 2.3 源语言的选择（语言相似度胜语料规模、斯拉夫语系／印度语系例子、qWALS 与 LANGRANK、实用规则与 `n5-crosslingual-bridge` figure）；三节补入“原课 Build It 无前置说明”的一句交代；四节 3 个 Step 的代码前后说明（一个模型三种语言与 NLI 蕴含技巧、翻译句落得近、5 epoch／2e-5 默认与高学习率风险）；六节先译入原文 `## Evaluation that actually works` 四条作为 6.1，再译 Use It 技术栈表与“零样本只是起点”收尾段作为 6.2，最后译 `### The tokenization tax` 三种税、实际症状与缓解办法作为 6.3；七节续编原文边界 3 条（第 7—9 条）；八节 Ship It 产出文件名 `outputs/skill-multilingual-picker.md` 与提示词正文中译；九节 3 道练习完整题面（Easy/Medium/Hard）；十节 Key Terms 7 行三列表；十一节 Further Reading 5 条中译。公式：新增 2 处 `$$…$$` 并各配“公式解读”（4.1 节 NLI 蕴含分数 = softmax 后取下标 2；4.2 节归一化句向量的余弦 = 点积），原文其余数字（104／100／200 语言、270M／550M／176B、1M／250k 词表、100—500 条、95%—98%、3—5 倍）均按原文照录，属原课参考，不是本机实测。插图：原文 `multilingual.svg` 图片 1 处、`n5-crosslingual-bridge` 一个 figure 1 处，共 2 处文字提及（原课本节无 mermaid 图）。旧内容归位：零节 0.1—0.5 整节与结尾分隔线原样保留；一节旧概括放在全译之后标“（补充，既有概括保留）”；二节旧概念段与 2026-11-06 各补充（共享子词→共享语义链、两层 zero-shot 对照表、few-shot 最划算、模型谱系、源语言不必永远英文、源语言直觉版）逐字保留并按主题归入 2.1／2.2／2.3，旧 `### 2.9 用一个小例子把概念串起来（补充）` 顺延为 `### 2.4`（标题文字未改）；旧分词 fertility 段与 tokenization 三税表及症状段两段原有内容移入 6.3 原文之后（标“（补充，既有内容保留）”）；旧 Use It 概括段仍留在六节末尾；三节旧准备与安装块原样；四节 3 个旧代码块逐字保留（旧块已含原文代码并多出注释，故不重复贴原文代码）与 3 段旧讲解原样；五节旧入口与动态 padding 补充版原样；七节旧 6 条原样并续编 7—9；八节旧模板原样；九节旧练习简述与验收标准原样；十节旧术语速览与完成检查原样；十一节旧验证段落与 MIT 许可块逐字保留。交叉引用同步修正 2 处：零节 0.3“（呼应2.9）”改为“（呼应2.4）”；零节 0.2“见2.2补充”改为“见2.1补充”（旧稿此处指向的“两层 zero-shot 对照表”原本并不在任何编号小节内，归位后位于 2.1）。本次重写未运行任何代码、未下载或训练任何模型，旧验证记录（2026-11-06）原样保留，不代表本次执行结果。

原文 Further Reading 部分的中译：

- Conneau 等（2019），《Unsupervised Cross-lingual Representation Learning at Scale》——XLM-R 的论文。
- Pires、Schlinger、Garrette（2019），《How Multilingual is Multilingual BERT?》——开启跨语言迁移研究路线的分析论文。
- Costa-jussà 等（2022），《No Language Left Behind》——NLLB-200 的论文。
- Üstün 等（2024），《Aya Model: An Instruction Finetuned Open-Access Multilingual Language Model》——Aya，Cohere 的多语言大语言模型。
- 《Language Similarity Predicts Cross-Lingual Transfer Learning Performance》（2026）——qWALS／LANGRANK 源语言那篇论文。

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