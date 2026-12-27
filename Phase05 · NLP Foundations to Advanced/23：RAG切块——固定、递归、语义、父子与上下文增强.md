# 23：RAG切块——固定、递归、语义、父子与上下文增强

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。
> 2026-11-06 增补「零、初学者先读」与正文概念补充；当日与原课网页版核对，五步结构与原课一致。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/05-nlp-foundations-to-advanced/23-chunking-strategies-rag) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/23-chunking-strategies-rag/docs/en.md)。原题：Chunking Strategies for RAG。原课原文一句话导语：“切块配置对检索质量的影响不亚于嵌入模型的选择（Vectara NAACL 2025）。切块搞砸了，再多的重排也救不了你。”原文元信息：类型 构建（Build）；语言 Python；前置 第 5 阶段第 14 课（信息检索）、第 5 阶段第 22 课（嵌入模型）；时长约 60 分钟。

## 零、初学者先读：RAG流水线里最不起眼却最先出错的一刀

> 2026-11-06 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。前置衔接：[第14课](<14：信息检索——BM25、稠密向量、RRF与重排.md>)选好了检索器、[第22课](<22：现代Embedding——稠密、稀疏、多向量与降维评估.md>)选好了embedding，本课在它们上游——切块切坏了，再好的检索器和向量也救不回来（原课引用的结论：切块配置对检索质量的影响不亚于embedding选型）。

### 0.1 先理解这一课在做什么

一份50页的合同塞进RAG，用户问“终止条款是什么”，检索器却递回首封面。为什么？证据在第20页、跨了页边界、块里没有和查询呼应的局部词。修复办法不是“买更好的embedding模型”，是切块（chunking）：决定“证据以什么形状进入索引”。它在流水线里的位置：

~~~text
文档 ──切块──▶ 块 ──embedding──▶ 向量入库 ──检索──▶ 重排 ──▶ 生成回答
  ↑本课        （第22课）        （第14课）
~~~

切块决定三件事：证据能不能被**完整**召回（一条证据被切成两半，哪一半都不够用）、块里的意思**连不连贯**（半句话的向量说不清自己是什么）、以及**成本**（块越多越大，索引和上下文账单越贵）。类比：把一本食谱拍成照片放进检索柜——按固定长度拍（fixed）可能把一道菜拍成两张半截照片；按“一道菜一张”拍（semantic）照片完整但大小不一；父子方案是“卡片记菜名、翻背面看整道菜”（检索小卡片、返回大照片）。

### 0.2 本课术语先翻成白话

- chunk（块）=被embedding、被索引、被检索的文档片段——RAG的最小作战单位
- fixed（固定切块）=每N个字符/token切一刀，不管断在哪
- recursive（递归切块）=先用大分隔符（\n\n）试，不行再降级到小分隔符（\n、句号、空格）
- semantic（语义切块）=给每句算向量，相邻句相似度骤降处下刀
- parent-child（父子）=检索小块（child）、返回大块（parent）
- late chunking（迟切块）=先让整文token在长上下文里“认识彼此”，再按块池化成向量
- contextual retrieval（上下文检索）=给每块前置一段LLM生成的“我在全文哪里”说明
- overlap（重叠）=相邻块共享的长度，像给边界证据上双保险——但2026年的一些基准常发现它没收益（原课参考）
- 字符 vs token=本课源码len()数的是字符；策略表里的512是token——单位不同，数字不能直接对齐（[第19课](<19：子词分词——BPE、WordPiece、Unigram与SentencePiece.md>)）
- hit rate=至少命中一条gold的查询占比（本课recall_at_k的真身）
- 查询分层=事实型/分析型/多跳查询适合的块大小不同，评估集也要按此分层
- min/max enforcement=块长的下限/上限硬约束，防40字碎片和5000字巨块（Ship It的检查项）

### 0.3 用小数字走一遍

一段12句话的文本（S1～S12），设每句恰好20字、全文240字（长度为设定值）；话题边界在S4/S5（行星→恒星）与S8/S9（恒星→彗星）。固定切块size=70、overlap=0，边界落在第70、140、210字：

| 固定块 | 覆盖内容 | 问题 |
|---|---|---|
| 块1（0–70字） | S1、S2、S3完整 + S4的前10字 | S4被腰斩 |
| 块2（70–140字） | S4的后10字 + S5、S6、S7完整 | 开头是半句 |
| 块3（140–210字） | S8、S9、S10完整 + S11的前10字 | S11被腰斩 |
| 块4（210–240字） | S11的后10字 + S12完整 | 只有30字，开头还是半句 |

“腰斩”的代价具体化：设S4讲土星、关键数字“82颗卫星”恰好落在后半句——查询命中这个数字时，块2开头是缺了主语的半句话，embedding对它的编码既缺上下文又不完整；反过来查S4前半句，块1里那半句同样残缺。块1的S1–S4本是同一个话题（行星），却在70字处被硬生生切开——**固定切块对齐的是“长度”，不是“话题”**。尾块只有30字：语义切块要用min_chars防碎片，fixed连“块太短”都察觉不了。

顺带一问：加overlap能救S4吗？size=70、overlap=10时步长变成60，边界挪到60/120/180/240——这次恰好没有句子被腰斩，但救场的其实是“步长60恰好是句长20的整数倍”这个巧合，不是overlap本身；换成size=75、overlap=10（步长65），S4照样在65字处被斩。overlap只是挪动边界、并让相邻块重复存一份内容（0.5问题3的成本账），不是万能保险。

语义切块在同样的文本上下刀：相邻句相似度在S4/S5和S8/S9两处骤降（话题换了），于是切成三块{S1–S4}、{S5–S8}、{S9–S12}——每块80字、句句完整、一块一个话题。代价：每句要过一次encoder（比固定切贵），阈值调太高会碎、太低会连成一坨（4.2的threshold=0.6）。六种策略的关系一句话收拢：recursive是fixed与semantic的折中（尊重段落/句子边界但不看语义），父子是“检索用小块的精度、返回大块的上下文”，late chunking和contextual都是在给块“补上文”——一个用长上下文模型在向量层补，一个用LLM生成的说明在文本层补。

以上是用于理解的算例，不是新增的训练或性能实测（句子长度为设定值）。读下面的公式时，把每个符号先对应回这里的对象。

### 0.4 怎样连接到正文代码

4.1 chunk_fixed/chunk_recursive是0.3固定块的源码（注意：len和切片单位是字符；recursive不支持overlap——第七节第1条）。4.2 chunk_semantic是0.3语义块（embs[i] @ embs[i-1]算相邻句相似度，低于threshold且当前组够长才下刀）。4.3 chunk_parent_child/retrieve_parent是父子方案（检索child、按parent_idx去重后返回parent——top3可能只返回2个父块）。4.4 contextualize_chunks给每块生成“我在全文哪里”的前缀。4.5 recall_at_k评测（实际是hit rate）。第五节split_sentences补中文标点、checked_fixed校验参数；assert checked_fixed("abcdefghij",4,1)==[...]就是2.3那个例子的落地。

### 0.5 理解检查（含参考答案）

**问题1：** 本课源码里的512是字符还是token？

**参考答案：** 字符——chunk_fixed/chunk_recursive用len()和字符串切片；原文512token策略表不能直接当512字符的等价说明，需要目标tokenizer另行计数（第19课）。

**问题2：** top_k=3的父子检索，为什么可能只返回2个父块？

**参考答案：** 多个child可能映射同一个parent，retrieve_parent对parent_idx去重——“检索k个孩子”和“送模型的父块数”不是同一个数（2.3）。

**问题3：** overlap是不是越大越保险？

**参考答案：** 不是。它让边界证据两块各有一份，但索引变大、重复召回变多、上下文成本翻倍；2026年的一些基准发现overlap收益接近零（原课参考）——要不要用必须消融，不能当默认美德。

能解释这个小例后，继续阅读下文“核心概念与推导”。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

你把一份 50 页的合同放进 RAG 系统。用户问：“终止条款是什么？”检索器返回的是封面页。为什么？因为模型是在 512 token 的块上训练的，而终止条款在往里 20 页的地方，被一个分页劈成两半，周围又没有能把它和查询拴在一起的局部关键词。

修复办法不是“买个更好的嵌入模型”。修复办法是切块（chunking）。多大？要不要重叠？在哪里切？要不要带上下文？

2026 年 2 月的基准给出了令人惊讶的结果：

- Vectara 2026 年的研究：递归 512 token 切块以 69% 对 54% 的准确率击败了语义切块（原课参考）。
- SPLADE + Mistral-8B 在 Natural Questions 上：重叠没有带来任何可测量的收益。
- 上下文悬崖（context cliff）：上下文约 2,500 token 时，回答质量急剧下降（原课参考）。

那个“显而易见”的答案（语义切块、20% 重叠、1000 token）往往是错的。本课为六种策略建立直觉，并告诉你什么时候该拿哪一种。

（补充，既有概括保留）

长文不能整篇直接塞进短窗口embedding。切块决定答案证据能否被召回、是否被拆断以及上下文成本。本课比较策略，并把字符数和token数严格分开。

## 二、核心概念与推导

原课 The Concept 一节先以加粗小标题依次介绍七种策略（固定、递归、语义、句子、父子、迟切块、上下文检索），随后是一个 ### 小节（按查询类型定块大小的规则）；以下整理为 2.1—2.2，旧 2.9 顺延为 2.3 保留在末尾。

### 2.1 切块策略总览：固定、递归、语义、句子、父子、迟切块、上下文检索

原文导语：原文的概念部分从下面这张图开始。

（原文插图：`chunking.svg`——六种切块策略在同一段文字上的可视化。）

原文：**固定切块（Fixed chunking）。** 每 N 个字符或 token 切一刀。最简单的基线。会把句子从中间切断。压缩（compression）好，连贯性（coherence）差。

原文：**递归（Recursive）。** LangChain 的 `RecursiveCharacterTextSplitter`。先尝试按 `\n\n` 切，再试 `\n`，再试 `.`，再试空格。层层回退很干净。2026 年的默认做法。

原文：**语义（Semantic）。** 给每个句子算嵌入。计算相邻句子的余弦相似度。在相似度掉到阈值以下的地方切开。保住话题连贯。更慢；有时会产出 40 token 的极小碎片，反而伤害检索。

原文：**句子（Sentence）。** 在句子边界处切。一句一块，或取 N 句的滑窗。在约 5k token 以内，效果与语义切块相当，成本却只是它的一小部分（原课参考）。

原文：**父子文档（Parent-document）。** 同时存下小块子块用于检索、较大的父块用于上下文。按子块检索，返回父块。退化得很优雅：子块切坏了，返回的父块仍然合理。

原文：**迟切块（Late chunking，2024）。** 先在 token 级别嵌入整篇文档，再把 token 嵌入池化成块的嵌入。保住跨块的上下文。可与长上下文嵌入模型（BGE-M3、Jina v3）配合。计算量更高。

原文：**上下文检索（Contextual retrieval，Anthropic，2024）。** 给每块前置一段 LLM 生成的摘要，说明它在文档中的位置（“This chunk is section 3.2 of the termination clauses...”）。在 Anthropic 自己的基准里，检索提升 35-50%（原课参考）。索引成本高。

关键公式（固定切块的步长与切片，对应原课第 1 步的 `chunk_fixed`）：

$$\text{step} = \text{size} - \text{overlap}, \qquad \text{chunk}_k = \text{text}\big[\,k \cdot \text{step} \;:\; k \cdot \text{step} + \text{size}\,\big], \qquad k = 0, 1, 2, \dots$$

公式解读：`size` 是每块的长度（原课默认 512），`overlap` 是相邻两块共享的长度，`step` 是下一块起点的前进步长。`overlap` 越大，步长越小、块数越多、相邻块重复的内容越多；`overlap = 0` 时步长就等于 `size`，块与块首尾相接。$k$ 从 0 起每次加 1，每块从 $k \cdot \text{step}$ 切到 $k \cdot \text{step} + \text{size}$；最后一块的右端可能超出文本末尾（切片自然截短）——这正是 0.3 节尾块只有 30 字、2.3 节 `abcdefghij` 切出只有 1 字符的 `j` 的来源。原课第 1 步代码里的 `range(0, len(text), step)` 就是对 $k \cdot \text{step} < \text{len(text)}$ 的迭代写法；`overlap` 必须满足 $0 \le \text{overlap} < \text{size}$，否则 `step` 为 0 或负数（第七节第 2 条）。

关键公式（语义切块的下刀条件，对应原课第 2 步的 `chunk_semantic`）：

$$\text{sim}_i = e_i \cdot e_{i-1}, \qquad \text{若 } \text{sim}_i < \tau \ \text{且}\ \text{len}(\text{当前块}) \ge \text{min\_chars} \text{，则第 } i \text{ 句另起一块}$$

公式解读：$e_i$ 是第 $i$ 句的归一化嵌入（`normalize_embeddings=True` 之后），$\text{sim}_i$ 是相邻两句的点积，也就是余弦相似度（与[第22课](<22：现代Embedding——稠密、稀疏、多向量与降维评估.md>) 2.1 节的余弦公式是同一个东西）。$\tau$ 是阈值 `threshold`（原课默认 0.6）：相似度掉到它以下说明话题换了；`min_chars`（原课默认 200）防止切出极短碎片。两个条件同时满足才下刀，否则把当前句并进当前块。原文“给每个句子算嵌入、算相邻句相似度、在相似度掉到阈值以下的地方切开”加上代码里的 `min_chars` 守卫，合起来就是这条式子。

（补充，既有概括保留）

fixed按长度切，简单但可能断句；recursive先大分隔符再小分隔符；sentence按句或句窗；semantic在相邻句向量相似度下降处切；parent-child检索小块后返回大父块；late chunking先做整文token级上下文化再按块pool；contextual retrieval为块补充其在全文中的位置说明。

（补充，既有内容保留）

（补充 2026-11-06）六种策略按“下刀依据”排个谱，就不容易混：

| 策略 | 下刀依据 | 一句话 |
|---|---|---|
| fixed | 长度 | 到数就切，不管断哪 |
| recursive | 分隔符层级 | 段落→句子→词，逐级妥协 |
| sentence | 句子边界 | 一句一块或滑窗几块 |
| semantic | 相邻句向量相似度 | 话题变了才切 |
| parent-child | 两级粒度 | 小块检索、大块送模型 |
| late chunking / contextual | 给块补上下文 | 前者在向量层、后者在文本层 |

前四种决定“边界在哪”，后两种决定“块里带多少上文”——它们可以组合（比如recursive切块再加contextual前缀）。选哪个的第一问题是query类型：事实型（CEO是谁）块要小，分析型/多跳要大，整节理解更大——原课的256–512/512–1024/1024–2048是NVIDIA基准的参考值，不是定律。

late chunking不是先对整文求一个单向量再拆分；需模型支持长上下文及token级输出。contextual前缀是索引时生成，可能有错，要保留原文与来源。

本课chunk_fixed/chunk_recursive使用Python字符串len与切片，单位是字符，不是token。原文512token策略表不能直接作为这段代码512字符的等价说明。需要目标tokenizer另行计数。

（补充 2026-11-06）字符和token为什么不能混着数，用[第19课](<19：子词分词——BPE、WordPiece、Unigram与SentencePiece.md>)的数字就有感觉：英文1个token平均约4个字符，512字符大约才128token出头；而一个汉字在英文为主的词表里常要2～3个token，中文512字符可能接近上千token。所以“512字符”和“512token”在中文语料上可能差出一倍的上下文预算——评估切块前先统一单位（数token就用目标tokenizer数），否则块数、边界、成本全对不上账。另一头还要对齐[第22课](<22：现代Embedding——稠密、稀疏、多向量与降维评估.md>)的模型最大长度：那是token长度，切块的size如果是字符，两边的“512”根本不是一回事，超长还会被模型静默截断（第22课第七节的坑）。

chunk应携带doc_id、chunk_id、位置、父ID、版本与权限。评估gold最好定位原文证据区间，改变切块后重新映射，不能沿用旧chunk编号。原文固定2500token悬崖/69%对54%等属于特定研究描述，不是普遍阈值。

（补充 2026-11-06）元数据清单逐项展开成“为什么”：doc_id——跨文档拼块是事故（第七节第5条），先有doc_id才能保证块不出自己的文档；chunk_id+位置——答案要能引回原文，“见第3块”不如“见第14页第2段”可核查；父ID——父子方案里检索的是child、返回的是parent，没有父ID就对不上账；版本——切块参数或分词器变了，同一段文字的块集合就变（与[第19课](<19：子词分词——BPE、WordPiece、Unigram与SentencePiece.md>)tokenizer drift同族的问题）；权限——检索阶段就要能按用户权限过滤，不能等返回父块后才想起来。gold重映射的原因也具体化：gold如果存的是“chunk 7”，换一次切块后chunk 7已经是另一段文字——所以gold要存“原文证据区间”，每次切块后重新映射成新的chunk编号（2.3最后一句的展开）。

### 2.2 打败一切默认值的规则：按查询类型定块大小

原文：有一条规则能打败所有默认值——把块大小和查询类型匹配起来：

| 查询类型 | 块大小 |
|------------|-----------|
| 事实型（“CEO 叫什么名字？”） | 256-512 token |
| 分析型 / 多跳 | 512-1024 token |
| 整节理解 | 1024-2048 token |

原文：NVIDIA 2026 年的基准（原课参考）。块要大到能装下答案加上局部上下文，又要小到让检索器的 top-K 结果聚焦在答案上，而不是上下文噪声上。

（原文插图 `n5-chunk-cuts`：同一份文档用三种切法各切一遍——fixed 512 是等宽窗口、会在句中下刀，recursive 先试段落分隔符 `\n\n` 再退到句子与空格，semantic 在相邻句相似度下降处下刀——三行的切点互不相同。）

### 2.3 用一个小例子把概念串起来（补充）

abcdefghij按size=4、overlap=1会得到abcd、defg、ghij、j，最后一块只有1字符。父子方案若top3孩子有两个来自同一父块，去重后可能仅返回2父块；检索k与送模型的父块数不是同一个数。每次改变切块都要重映射原文证据。

## 三、操作前准备

原课 Build It 一节没有写前置步骤说明，直接进入第 1 步的代码；以下为既有准备说明，原样保留。

固定/递归/父子映射仅用标准库；语义检索需numpy和encoder。
~~~bash
python -m pip install numpy sentence-transformers
~~~
需补split_sentences，中文标点要单独处理。contextualize_chunks的llm.batch是自定义适配器，不是任意SDK都支持。

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：固定切块与递归切块（原小节标题：固定与递归切分）

原文导语：原课第 1 步直接给出代码，没有另写导语。

~~~python
# 字符级切片，先校验size和overlap。
def chunk_fixed(text, size=512, overlap=0):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)]


# 字符级递归，不支持overlap且不保留精确原文offset。
def chunk_recursive(text, size=512, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text]
    for sep in seps:
        if sep not in text:
            continue
        parts = text.split(sep)
        chunks = []
        buf = ""
        for p in parts:
            if len(p) > size:
                if buf:
                    chunks.append(buf)
                    buf = ""
                chunks.extend(chunk_recursive(p, size=size, seps=seps[1:] or (" ",)))
                continue
            candidate = buf + sep + p if buf else p
            if len(candidate) <= size:
                buf = candidate
            else:
                if buf:
                    chunks.append(buf)
                buf = p
        if buf:
            chunks.append(buf)
        return [c for c in chunks if c.strip()]
    return chunk_fixed(text, size)
~~~

原文：原课在第 1 步代码之后没有另写解释，直接进入第 2 步。

（补充，既有内容保留）

固定步长=size-overlap，必须0≤overlap<size且size>0。递归尝试分隔符、积累buf、超长片段继续细分；源码不保留所有原分隔符和位置，所以不能假定join后逐字还原。原recursive没有overlap参数。

### 4.2 第 2 步：语义切块（原小节标题：按相邻句相似度切）

原文导语：原课第 2 步直接给出代码，没有另写导语。

~~~python
# 相邻句相似度切组，min_chars不是严格最短块保证。
def chunk_semantic(text, encoder, threshold=0.6, min_chars=200, max_chars=2048):
    sentences = split_sentences(text)
    if not sentences:
        return []
    embs = encoder.encode(sentences, normalize_embeddings=True)
    chunks = [[sentences[0]]]
    for i in range(1, len(sentences)):
        sim = float(embs[i] @ embs[i - 1])
        current_len = sum(len(s) for s in chunks[-1])
        if sim < threshold and current_len >= min_chars:
            chunks.append([sentences[i]])
        else:
            chunks[-1].append(sentences[i])

    result = []
    for group in chunks:
        text_group = " ".join(group)
        if len(text_group) > max_chars:
            result.extend(chunk_recursive(text_group, size=max_chars))
        else:
            result.append(text_group)
    return result
~~~

原文：在你自己的领域上调 `threshold`。太高 → 碎片。太低 → 一整块巨无霸。

（补充，既有内容保留）

split_sentences后编码，在相似度低且当前组长度达到min_chars时新建组，最后超过max_chars再递归拆。min_chars并非严格保证最终每块都够长，当前长度也没计空格；末组可能很短。

### 4.3 第 3 步：父子文档（原小节标题：父子检索与去重）

原文导语：原课第 3 步直接给出代码，没有另写导语。

~~~python
def chunk_parent_child(text, parent_size=2048, child_size=256):
    parents = chunk_recursive(text, size=parent_size)
    mapping = []
    for p_idx, parent in enumerate(parents):
        children = chunk_recursive(parent, size=child_size)
        for child in children:
            mapping.append({"child": child, "parent_idx": p_idx, "parent": parent})
    return mapping


def retrieve_parent(child_query, mapping, encoder, top_k=3):
    child_embs = encoder.encode([m["child"] for m in mapping], normalize_embeddings=True)
    q_emb = encoder.encode([child_query], normalize_embeddings=True)[0]
    scores = child_embs @ q_emb
    top = np.argsort(-scores)[:top_k]
    seen, parents = set(), []
    for i in top:
        if mapping[i]["parent_idx"] not in seen:
            parents.append(mapping[i]["parent"])
            seen.add(mapping[i]["parent_idx"])
    return parents
~~~

原文：关键洞察：给父块去重。多个子块可能映射到同一个父块；把它们全部返回只会浪费上下文。

（补充，既有内容保留）

mapping存child、parent_idx、parent。检索top_k个子块后父文档去重，返回父块数可能少于k。原实现每次query重编码全部children，仅为教学，应在索引时预计算。

### 4.4 第 4 步：上下文检索（Anthropic 模式）（原小节标题：生成上下文说明）

原文导语：原课第 4 步直接给出代码，没有另写导语。

~~~python
def contextualize_chunks(document, chunks, llm):
    context_prompts = [
        f"""<document>{document}</document>
Here is the chunk to situate: <chunk>{c}</chunk>
Write 50-100 words placing this chunk in the document's context."""
        for c in chunks
    ]
    contexts = llm.batch(context_prompts)
    return [f"{ctx}\n\n{c}" for ctx, c in zip(contexts, chunks)]
~~~

原文：把上下文化后的块建入索引。查询时，检索会从这些额外的周边信号中获益。

（补充，既有内容保留）

每chunk将整文与该块交给llm.batch，返回说明+原块。zip会在两列表长度不同时静默截断，要校验；文档需控制长度、隐私、费用与注入风险。

### 4.5 第 5 步：评估（原小节标题：评价检索）

原文导语：原课第 5 步直接给出代码，没有另写导语。

~~~python
# 源码实际是至少命中一条gold的query命中率。
def recall_at_k(queries, corpus_chunks, encoder, k=5):
    chunk_embs = encoder.encode(corpus_chunks, normalize_embeddings=True)
    hits = 0
    for q_text, gold_idxs in queries:
        q_emb = encoder.encode([q_text], normalize_embeddings=True)[0]
        top = np.argsort(-(chunk_embs @ q_emb))[:k]
        if any(i in gold_idxs for i in top):
            hits += 1
    return hits / len(queries)
~~~

原文：永远要做基准测试。你的语料上的“最佳”策略，可能跟任何一篇博客文章都对不上。

关键公式（`recall_at_k` 的算术，对应原课第 5 步代码）：

$$\text{recall@}k = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{1}\big[\,\text{top-}k(q) \cap G_q \neq \varnothing\,\big]$$

公式解读：$Q$ 是查询集合（`queries`），$|Q|$ 是查询条数；$G_q$ 是查询 $q$ 的金标块编号集合（`gold_idxs`），$\text{top-}k(q)$ 是按余弦分排序后取前 $k$ 的块编号（$k$ 默认 5）；$\mathbb{1}[\cdot]$ 是指示函数——只要 top-k 里**至少有一个**编号落在 $G_q$ 里就记 1，否则记 0，最后除以 $|Q|$。原课代码 `hits / len(queries)` 就是这条式子。注意如旧补充所说，这条式子数的是“至少命中一条金标的查询占比”（query hit rate / any-hit@k），不是严格意义上的 Recall@k（当一个问题有多条金标块时，后者要看命中了多少条）。

（补充，既有内容保留）

原recall_at_k只要任一gold在topk就加1，是query hit rate/any-hit@k；多个相关块时不是严格Recall@k。空query会除零；不同切块策略要重建gold。

## 五、把代码运行起来：补充入口与检查

补充句子切分和参数检查：
~~~python
import re

def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?。！？])\s*", text) if s.strip()]

def checked_fixed(text, size, overlap=0):
    if not (size > 0 and 0 <= overlap < size):
        raise ValueError("需要size>0且0<=overlap<size")
    return chunk_fixed(text, size, overlap)

assert checked_fixed("abcdefghij", 4, 1) == ["abcd", "defg", "ghij", "j"]
print(chunk_recursive("One sentence. Another sentence. Final sentence.", size=20))
print(chunk_parent_child("a b c d e f g h i j", parent_size=10, child_size=4))
~~~
固定切法可能出现极短尾块，检查结果后决定合并策略，而非声称min严格满足。真实语义检索未运行。

## 六、Use It：使用现成工具

原文：2026 年的技术栈：

| 情形 | 策略 |
|-----------|----------|
| 首次搭建、语料未知 | 递归，512 token，不重叠 |
| 事实型问答 | 递归，256-512 token |
| 分析型 / 多跳 | 递归，512-1024 token + 父子文档 |
| 大量交叉引用（合同、论文） | 迟切块或上下文检索 |
| 对话 / 会话语料 | 按轮次切块 + 说话人（speaker）元数据 |
| 短话语（推文、评论） | 一篇文档 = 一块 |

原文：从递归 512 起步。在一个 50 条查询的评测集上测 recall@5。然后从那里开始调。

（补充，既有内容保留）

先用可解释基线，再按factoid、分析、多跳、整节理解分层评价；512、256～2048与0overlap是候选超参，不是标准答案。对话可按轮次并保留speaker，短文本可整文一块，交叉引用多可试父子/late/contextual。必须衡量索引体积、证据完整性和最终回答，而非只比块数量。



## 七、失败模式、原文边界与工程注意

1. 原练习recursive(512,100)不能直接调用源码：第三个参数是seps不是overlap，传100会报错。需改用支持overlap的库或明确补实现。
2. 固定切分overlap=size时步长0报错，大于size可产生空列表，必须先校验。
3. recursive会改变分隔符，原文精确offset需独立维护。
4. overlap可增大索引、重复召回与上下文成本，也可能帮助边界证据，必须消融。
5. parent返回仍需权限过滤、去重及预算，不能跨文档拼块。
6. 语义相似不是事实关联完整性，合同/表格/代码要结构化处理。
7. contextual前缀不能替换原文，生成内容不应冒充证据。

原文（Pitfalls 一节）：

8. **只在事实型查询上评估切块。** 多跳查询会给出完全不同的赢家。用按查询类型分层的评测集。
9. **语义切块没有最小尺寸。** 会产生 40 token 的碎片、伤害检索。永远强制 `min_tokens`。
10. **把重叠当仪式（cargo cult）。** 2026 年的研究发现重叠常常零收益，还会让索引成本翻倍。要测量，不要假设。
11. **没有强制最小/最大尺寸。** 5 token 的块和 5000 token 的块都会破坏检索。夹住（clamp）。
12. **跨文档切块。** 绝不要让一个块横跨两篇文档。永远按文档切块，然后再合并。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节：保存为 `outputs/skill-chunker.md`：

~~~markdown
---
name: chunker
description: 为给定语料与查询分布挑选切块策略、块大小与重叠。
version: 1.0.0
phase: 5
lesson: 23
tags: [nlp, rag, chunking]
---

给定一份语料（文档类型、平均长度、领域）与查询分布（事实型 / 分析型 / 多跳），输出：

1. 策略。递归 / 句子 / 语义 / 父子文档 / 迟切块 / 上下文。理由。
2. 块大小。token 数。理由与查询类型挂钩。
3. 重叠。默认 0；大于 0 就要给理由。
4. 最小/最大强制。`min_tokens`、`max_tokens` 守卫。
5. 评估计划。在 50 条查询的分层评测集（事实型、分析型、多跳）上测 Recall@5。

拒绝任何没有最小/最大块长强制的切块策略。拒绝没有消融实验证明其有效、却超过 20% 的重叠。标记没有最小 token 下限的语义切块建议。
~~~

（补充，既有内容保留）

下面是原课 Ship It 的中文学习版，直接保存在本篇，不另外创建输出文件。原文中的固定样本数禁令、性能保证等，只能作为待验证建议，不能当作普遍定律。

~~~markdown
列文档结构、query类型与证据粒度；明确字符或token单位、策略、size、overlap和尾块政策。保存来源位置与父子ID，建立分层gold，比较hit/Recall/MRR、答案支持度、索引与生成成本，并做overlap消融。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译：

1. （Easy）用 fixed(512, 0)、recursive(512, 0) 和 recursive(512, 100) 切一份 20 页的文档。比较块数量与边界质量。
2. （Medium）在 5 篇文档上建立一个 30 条查询的评测集。测量递归、语义、父子文档三种策略的 recall@5。谁赢？和博客文章说的一致吗？
3. （Hard）实现上下文检索。测量相对递归基线的 MRR 提升。报告索引成本（LLM 调用）与准确率收益的对比。

（补充，既有练习与验收标准保留）

1. Easy：20页文档比较fixed(512,0)、recursive无重叠与支持100重叠的递归实现；说明源码原函数不支持overlap，统一长度单位后对比块数与边界。
2. Medium：5文档30查询，比较recursive/semantic/parent的hit@5及严格Recall@5；为每策略重新映射原文证据。
3. Hard：实现contextual retrieval，对比递归基线MRR与答案支持度，记录索引LLM调用数/token成本、失败、生成前缀错误及隐私处理。

## 十、术语与完成标准

原课 Key Terms 表（7 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 块（Chunk） | 文档的一小片 | 被嵌入、被索引、被检索的子文档单元。 |
| 重叠（Overlap） | 安全边距 | 相邻块共享的 N 个 token；在 2026 年的基准里常常没用。 |
| 语义切块（Semantic chunking） | 聪明地切 | 在相邻句嵌入相似度下降的地方切开。 |
| 父子文档（Parent-document） | 两级检索 | 检索小子块，返回大父块。 |
| 迟切块（Late chunking） | 先嵌入再切 | 在 token 级嵌入整篇文档，再池化成块的向量。 |
| 上下文检索（Contextual retrieval） | Anthropic 的小把戏 | 建索引前给每块前置一段 LLM 生成的摘要。 |
| 上下文悬崖（Context cliff） | 2500 token 的墙 | RAG 中上下文约 2.5k token 处观察到的质量下降（2026 年 1 月）。 |

（补充，既有术语速览保留）

chunk：检索单元；overlap：相邻块重叠；parent-child：检索子块返回父块；late chunking：上下文化后pool；contextual：生成索引说明；hit rate：至少命中一条的查询占比。

完成检查：

- 能指出源码长度是字符。
- 能解释父块返回数少于k。
- 能区分hit与Recall。
- 能发现recursive不支持overlap。

## 十一、验证范围与来源许可

原课 Build It 共 5 个分段，相关代码和示例均嵌入本篇；Use It 的代码也保留。正文必要的补充入口会明确标为补充，不冒充原文代码。Python 代码做静态语法检查；含交互提示符、展示输出或占位的片段单独标识，不假装可以直接作为完整脚本运行。具体执行结果以第五节及章节导航的验证记录为准；未执行的训练、下载、外部模型/API 结果不写成实测。

2026-12-26 重写记录：按“原文完整翻译＋补充，只多不少”的规范重写本篇。补译内容：篇首原课一句话导语与元信息（类型 构建、语言 Python、前置第 5 阶段第 14/22 课、时长约 60 分钟）；第一节 The Problem 的 50 页合同场景、三条“2026 年 2 月基准”结果与收束句逐句译文；第二节 2.1 七种策略逐条译文（含 `chunking.svg` 插图提及）、2.2 “按查询类型定块大小”的规则表与 NVIDIA 说明（含 `n5-chunk-cuts` 插图提及），旧 2.9 顺延为 2.3 并保留原标题文字；第四节 4.1—4.5 五步的原文步骤名（括注在新标题后的“原小节标题”里）与代码后说明全译，第 1 步原文没有代码后说明已如实注明；第六节 Use It 的 2026 技术栈表与“从递归 512 起步”段；第七节原文 Pitfalls 五条（续编为第 8—12 条）；第八节 Ship It 说明与 `skill-chunker` 技能内容中译（含产出文件名 `outputs/skill-chunker.md`）；第九节 3 道练习题面（保留 Easy/Medium/Hard 标注）；第十节 Key Terms 7 个术语三列表；第十一节 Further Reading 5 条中译。公式：把原文以文字或代码给出的关系转写为 3 处 `$$…$$` 并各配“公式解读”——2.1 固定切块步长与切片（对应原文第 1 步 `chunk_fixed`）、2.1 语义切块下刀条件（对应原文第 2 步 `chunk_semantic`）、4.5 `recall_at_k` 命中率（对应原文第 5 步代码）；原文数字均标“原课参考”。图：原文 1 张 SVG 以文字提及（`chunking.svg`），1 张 `figure`（`n5-chunk-cuts`）按注册图内容写出一句话说明。旧内容归位：零节（0.1—0.5）原位保留，其中 0.4 的“2.9那个例子”与 0.5 的“（2.9）”随旧 2.9 顺延同步改为 2.3；第一节旧概括移至原文全译之后并标“（补充，既有概括保留）”；旧第二节总概括归入 2.1 并标“（补充，既有概括保留）”，旧补充（“下刀依据”排谱表、迟切块边界、字符与 token 两段、元数据两段）全部归入 2.1 并各加“（补充，既有内容保留）”，其中“（2.9最后一句的展开）”同步改为“（2.3最后一句的展开）”；第三、五节旧内容原样保留；第四节旧代码块与原课代码一致或为其超集（仅多中文注释），未重复贴两份，旧讲解移至原文译文之后标“（补充，既有内容保留）”；第六节旧补充、第七节旧 1—7 条、第八节旧模板、第九节旧练习与验收、第十节旧术语速览与完成检查、第十一节旧验证段与 MIT 许可块均逐字保留。本次未运行代码、训练、下载或安装。

原文 Further Reading 部分的中译：

- Yepes 等 / LangChain——《Recursive Character Splitting 文档》——生产环境里的默认做法。
- Vectara（2024，NAACL 2025）——《切块配置分析》——切块与嵌入选型同等重要。
- Jina AI——《Late Chunking in Long-Context Embedding Models》（2024）——迟切块论文。
- Anthropic——《Contextual Retrieval》——用 LLM 生成的上下文前缀带来 35-50% 的检索提升。
- NVIDIA 2026 切块大小基准——Premai 的总结——按查询类型定块大小。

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

