# 16：Transformer之前的文本生成——N-gram、平滑与困惑度

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。
> 2026-11-06 增补「零、初学者先读」与正文概念补充（平滑阶梯、KN的continuation直觉、困惑度单位）；当日与原课网页版核对。零节手算例（bigram计数、加一平滑、困惑度）已用本机Python标准库复核。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/05-nlp-foundations-to-advanced/16-text-generation-pre-transformer) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/16-text-generation-pre-transformer/docs/en.md)。原题：Text Generation Before Transformers — N-gram Language Models。原文一句话导语：“如果一个词令人意外，说明模型很差。困惑度把‘意外’变成一个数。平滑则让它保持有限。”原文元信息：类型 Build；语言 Python；前置 第五阶段第 01 课（文本处理）、第二阶段第 14 课（朴素贝叶斯）；时长约 45 分钟。

## 零、初学者先读：数数也能预测下一个词——语言模型的史前史

> 2026-11-06 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。本课处在[第19课](<19：子词分词——BPE、WordPiece、Unigram与SentencePiece.md>)（分词，决定“词”是什么）与[第10课](<10：注意力机制——Bahdanau、Luong与QKV.md>)（注意力，让模型看到长上下文）之间的史前史：注意力机制登场之前，语言模型就是一张查表数频次的计数表。但“困惑度”这个词活到了今天——评估 LLM 仍天天说它，源头就在本课。

### 0.1 先理解这一课在做什么

“语言模型”听起来高深，最古老的版本只做一件事：**查表数频次**。见过“the cat”后面跟"sat"47次、"jumped"12次、"refrigerator"0次，就把计数归一化成概率：P(sat|the cat)=47/59。1980到2015年间的语音识别、拼写纠错、机器翻译，底下全是这张表。类比老式手机输入法：打出“今天”就弹出“天气”，因为语料里这么接的最多。

查表的死穴是**没见过的组合**：句子一长，几乎每句话都含至少一个训练时没见过的 n-gram，而计数模型给它们零概率——整句概率连乘直接归零。五十年的平滑（smoothing）研究就是给零概率擦屁股，终点是 Kneser-Ney。本课把这条线从最简单的“加一”走到 KN，最后用**困惑度**（perplexity，PPL）给语言模型打分——这个指标今天仍是评估 LLM 的标准词汇，理解它的最短路径就是本课的手算。

还有一个实用理由：原课 Use It 的建议——宣布神经模型好之前，先算一个 n-gram 基线 PPL；神经模型不大幅超过 KN，说明哪里出了问题。

### 0.2 本课术语先翻成白话

- 语言模型（language model, LM）=给一段历史，给下一个词打概率分布的东西
- N-gram=连续n个token的序列；bigram二元（看1个前词）、trigram三元（看2个前词）
- 马尔科夫假设=只看最近n−1个词、更早的历史全部扔掉
- BOS/EOS（`<s>`/`</s>`）=句首/句尾哨兵，防止把上句结尾当下句开头
- MLE（最大似然估计）=直接用计数除以总数，没见过的就是0
- 零概率问题=未见n-gram概率为0，连乘一句就全盘归零
- 平滑（smoothing）=从见过的事件匀一点概率给没见过的事件
- Laplace加一（add-one）=所有计数加一再归一化，最简单也最粗糙
- Kneser-Ney（KN）=n-gram时代的最强平滑：绝对折扣＋continuation
- continuation probability=按“出现在多少种不同前文里”而非词频算的低阶分布
- 回退（backoff）/插值（interpolation）=计数为零降级用短上下文／多阶加权混合
- 交叉熵（cross-entropy）=平均每个token的负对数概率
- 困惑度（perplexity, PPL）=交叉熵取指数；“等效均匀分支数”，越低越好
- 采样（sampling）=按概率分布随机抽下一个词；贪心=永远挑最大概率

### 0.3 用小数字走一遍

**第一步：数bigram。** 微型中文语料三句（已分好词）：

~~~text
今天 天气 很好
今天 天气 不错
明天 天气 如何
~~~

加边界后数相邻对：`(<s>,今天)`×2、`(今天,天气)`×2、`(天气,很好)`、`(很好,</s>)`、`(天气,不错)`、`(不错,</s>)`、`(<s>,明天)`、`(明天,天气)`、`(天气,如何)`、`(如何,</s>)`。上下文计数：`<s>`3次、`今天`2次、`天气`3次。

**第二步：不加平滑的尴尬。** 问“今天天气___”：bigram 只看最后一个词“天气”，其后3次（很好/不错/如何各1）。原始概率 P(很好|天气)=1/3、P(不错|天气)=1/3、P(下雨|天气)=**0**——“今天天气下雨”整句概率归零，负对数损失无穷大，PPL 根本算不出来。这就是必须平滑的原因。

**第三步：加一平滑。** 词表 V={今天,天气,很好,不错,明天,如何,`</s>`}共7个（含EOS不含BOS，与正文源码约定一致）。每个计数加一、分母加V：

~~~text
P(很好|天气) = (1+1)/(3+7) = 2/10 = 0.2   ← 原来是 1/3≈0.33，被压低
P(下雨|天气) = (0+1)/(3+7) = 1/10 = 0.1   ← 原来是 0，被救活
全部7个候选概率和 = 0.2×3 + 0.1×4 = 1.0   ← 仍然归一化
~~~

代价立刻可见：更狠的是“今天”后面，语料里2次全是“天气”，未平滑 P(天气|今天)=1.0 是必然事件；加一后变成 (2+1)/(2+7)=3/9≈0.33——**十拿九稳的事被打成三成把握**，匀出去的份额全给了从没见过的6个词。这就是“Laplace挪走常见词概率”的手算版。

**第四步：困惑度。** 用加一平滑给句子“今天 天气 很好”打分（含边界共4步转移）：

~~~text
P(今天|<s>)   = (2+1)/(3+7) = 0.30
P(天气|今天)  = (2+1)/(2+7) = 0.333
P(很好|天气)  = (1+1)/(3+7) = 0.20
P(</s>|很好)  = (1+1)/(1+7) = 0.25
PPL = exp( −(ln0.30+ln0.333+ln0.20+ln0.25)/4 ) = exp(1.325) ≈ 3.76
~~~

PPL≈3.76 的读法：这个模型每走一步，等效于在约3.8个词里均匀犹豫。PPL=1 是先知（每步都确定），均匀瞎猜7个词的模型 PPL=7；真实大模型在大赛料上把这个词降到个位数。注意这是**训练集自测**，只能验证“概率表连不连通”，不能当泛化能力。

以上是用于理解的算例，不是新增的模型训练或性能实测。读下面的公式时，把每个符号先对应回这里的对象。

### 0.4 怎样连接到正文代码

五个 Build It 函数与0.3一一对应：train_ngram 就是第一步的数数（自动加 `<s>`/`</s>`）；raw_probability 是第二步的除法（未见上下文返回0）；laplace_probability 是第三步——分母 contexts+vocab_size 正是0.3的 3+7，V 怎么选（含不含EOS）直接改变结果；kneser_ney_bigram_model 是平滑的完全体，三块零件：continuation_prob（0.2的升级版，按“多少种前文”分配）、固定折扣 discount、腾出的质量按 lambda_prev 重新分配；perplexity 是第四步的代码化——逐句加边界、累加自然对数、取指数，与0.3手算完全同型。generate 则是在这张概率表上按分布抽词。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么计数语言模型必须平滑，不能用原始计数直接评估？

**参考答案：** 测试集里几乎必有训练时没见过的 n-gram，原始概率为0；整句概率连乘归零，负对数损失无穷大，PPL 无法计算。平滑把见过的事件匀一点概率给没见过的，保证处处非零。

**问题2：** Kneser-Ney 的 continuation probability 和普通词频差在哪？用“旧金山”说明。

**参考答案：** 词频只看出现次数：“Francisco”出现25次全是跟在“San”后面，词频很高；continuation 看出现在多少种不同前文里：只有1种，continuation 很低。于是新上下文后接“Francisco”的概率被正确压低——高频≠百搭。0.3里Laplace的教训同理：只看次数会错配信任。

**问题3：** PPL=3.76 是什么意思？训练PPL和测试PPL能混用吗？

**参考答案：** 模型每预测一个词，等效于在约3.76个均匀候选里犹豫，是“平均分支数”的度量。不能混用：训练PPL只检验概率表连通性（背书能力），测试PPL才衡量对没见过文本的泛化，后者一定更高。

能解释这个小例后，继续阅读下文“核心概念与推导”。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

在 Transformer 之前，在 RNN（循环神经网络）之前，在词嵌入之前，语言模型预测下一个词的办法，是数一数它跟在前面 `n-1` 个词后面出现过多少次。数一数：“the cat”→“sat”出现 47 次，“the cat”→“jumped”出现 12 次，“the cat”→“refrigerator”出现 0 次。做归一化，就得到一个概率分布。

这就是 n-gram（N 元）语言模型。从 1980 年到 2015 年，每一个语音识别器、每一个拼写检查器、每一个基于短语的机器翻译系统，跑的都是它。当你需要便宜的设备端语言建模时，今天它仍然在跑。

真正有趣的问题是：对没见过的 n-gram 该怎么办。一个原始的计数模型会给它没见过的任何东西分配零概率，这是灾难性的，因为句子很长，而几乎每一个长句都至少包含一个没见过的序列。五十年的平滑（smoothing）研究解决了这个问题。Kneser-Ney 平滑就是这一研究的成果，而现代深度学习继承了它的经验主义传统。

（补充，既有概括保留）

不用神经网络也能预测下一个词。本课从计数语言模型理解条件概率、零概率问题和文本采样，为后续神经语言模型建立可解释基线。

## 二、核心概念与推导

（原文插图：`ngram.svg`——N-gram 模型：计数、平滑、生成。）

### 2.1 预测游戏（原文 The prediction game）

原文导语：在这一切机器出现之前，有一个实验就定义了什么是语言模型。盖住一个英文句子的下一个字母。请一个人一次猜一个字母，直到猜对为止。把猜测次数记下来。对几百个字母重复这个过程。

原文：猜测次数不是无用的花边。它们是对文本的一种无损重编码：把计数序列交给第二个完全相同的猜家，他就能重建每一个字母，因为在每个位置，他们都确切知道哪些猜测排在最前面。一段能用更少的符号重新编码的消息，每个符号承载的信息就更少，所以猜测次数的统计给英语的熵（entropy）划出了上限。

原文：香农（Shannon）在 1951 年做了这个实验，得到一个至今仍然统辖这个领域的数字。一个 27 个符号的字母表（26 个字母加空格）每个字母可承载 `log2(27) ≈ 4.75` 比特。拥有 100 个字母上下文的人类猜家，落在每字母 0.6 到 1.3 比特之间。英语大约有四分之三是被逼出来的走法。一个模型必须学会的结构，在任何模型有能力学会它之前就已被测量过了。

原文：此后的每一个语言模型都是这场游戏的机械选手，而本课里的每一个评估数字都是这场游戏的得分：

- **交叉熵损失（Cross-entropy loss）** 是模型每个符号平均需要的比特数。训练一个语言模型，字面上就是最小化它在这场猜谜游戏中的得分。
- **困惑度（Perplexity）** 是 `2^bits`（或 `e^nats`）：模型在猜完一轮之后仍然面对的分支数。在 27 个符号上均匀瞎猜的困惑度是 27；一个每字母 1 比特的选手，困惑度是 2。
- **上下文长度是选手的记忆力。** trigram 模型带着两个 token 的记忆在玩。Transformer 带着 100K 个 token 玩同一个游戏。规则从未改变；是选手变强了。

对第一条（交叉熵损失）写出式子：

$$H_{\text{bits}} = -\frac{1}{N}\sum_{i=1}^{N} \log_2 P(w_i \mid \text{context}_i)$$

公式解读：$P(w_i \mid \text{context}_i)$ 是模型在位置 $i$ 给真实的下一个符号（按本课约定，下文按词 token 计；香农的猜字母游戏按字母计）的概率；取以 2 为底的对数再取负，得到这一个符号的“意外程度”有多少比特；对 $N$ 个位置求平均，就是模型平均每个符号要花的比特数。原文说“训练一个语言模型字面上就是最小化这场猜谜游戏的得分”，最小化的正是这条平均负对数似然。

对第二条（困惑度）写出式子：

$$\text{PPL} = 2^{H_{\text{bits}}} = e^{H_{\text{nats}}}$$

公式解读：把平均意外程度放回指数，就得到“等效分支数”——模型每一步相当于在多少个等概率候选里犹豫。原课的两个标定值：27 个符号均匀瞎猜时 $H_{\text{bits}}=\log_2 27$，于是 $\text{PPL}=2^{\log_2 27}=27$；每字母 1 比特的选手 $\text{PPL}=2^1=2$。式中 $H_{\text{bits}}$ 是以 2 为底的对数，$H_{\text{nats}}$ 是以自然对数 $e$ 为底的对数，两者描述同一件事、只是单位不同。

原文：有一个单位切换要留意：这场游戏是按字母、以比特（`log2`）计分，而下面的 n-gram 公式是按词 token、以 nat（自然对数）计分——又因为以 nat 计的困惑度 `e^H` 等于以比特计的 `2^H`，所以这两种视角是同一种测量、只是单位不同。

（补充，既有内容保留）

平均负对数概率是交叉熵：使用自然对数时困惑度PPL=exp(loss)，使用log2时PPL=2^bits。Shannon的字母猜测实验是历史背景；字符与词是不同预测单位，不能仅换对数底就直接比较。原文历史压缩/困惑度数值不代表本次结果。

（原文插图 `prediction-game`：一块“猜下一个字母”的演示图——把“THE·CAT·SAT·ON·THE·MAT”逐格揭开，在每格上方显示猜中所需的次数，底部的熵条随揭示而收缩。）

原文：**N-gram 概率：** `P(w_i | w_{i-n+1}, ..., w_{i-1})`。固定 `n`（trigram 通常取 3，4-gram 取 4）。用计数来计算：

$$P(w_i \mid w_{i-n+1}, \dots, w_{i-1})$$

公式解读：这是在给定前 $n-1$ 个词（从 $w_{i-n+1}$ 到 $w_{i-1}$）的条件下，第 $i$ 个词 $w_i$ 的条件概率。竖线右边就是模型能看到的全部上下文；$n$ 越大，上下文越长、要数的组合也越多。旧笔记 0.2 节的“马尔科夫假设”说的正是这条式子：只看这 $n-1$ 个词，更早的历史被截断在竖线之外。

原文（把上面的概率用计数写出来）：

$$P(w \mid \text{context}) = \frac{\text{count}(\text{context}, w)}{\text{count}(\text{context})}$$

公式解读：分子是“context 后面跟着 w”在语料中出现的次数，分母是“context 出现”的总次数；两者相除就是最大似然估计（MLE）。这一步没有加任何平滑，所以只要分子为 0，概率就是 0——这正是下面“零计数问题”的根源，也是 4.1 节 `raw_probability` 的公式。

（补充，既有内容保留）

N-gram近似P(w_t|全部历史)≈P(w_t|前n−1个词)。bigram看一个前词，trigram看两个。BOS/EOS标记句子边界，训练和评估必须一致。

（补充 2026-11-06）“扔掉更早的历史”是**马尔科夫假设**：预测下一个词只看最近n−1个词，之前的一概不管。这是被迫的精打细算——上下文每加一个词，要数的组合就多一个数量级，小语料根本喂不饱（这就是第二节要讲的稀疏问题）；但代价也很直白：“The bank of the river”里 bank 的意思由很远的 river 决定，bigram 看不见。Transformer 的注意力机制（[第10课](<10：注意力机制——Bahdanau、Luong与QKV.md>)）后来的突破，本质就是打破这条截断线、让每个词直接看全部历史——但预测游戏本身（给历史、猜下一个词）从没变过。BOS/EOS 的作用用0.3的语料看最清楚：不加边界，“很好”后面会偷偷接上下一句的“明天”，数出根本不存在的转移。

原文：**零计数问题（The zero-count problem）。** 任何在训练中没见过的 n-gram 都会得到零概率。2007 年一项针对 Brown 语料的研究发现，即使是一个 4-gram 模型，也有 30% 的留出（held-out）4-gram 在训练中没见过。不做平滑，你无法在任何真实文本上做评估。

原文：**平滑方法，按精巧程度排序：**

1. **Laplace（加一）。** 给每个计数加 1。简单，但对罕见事件来说很糟糕。
2. **Good-Turing。** 根据“频次的频次”（frequency-of-frequencies），把概率质量从高频事件重新分配给没见过的事件。
3. **插值（Interpolation）。** 把 n-gram、(n-1)-gram 等各阶估计用可调的权重组合起来。
4. **回退（Backoff）。** 如果 n-gram 的计数为零，就退回 (n-1)-gram。Katz 回退把这件事归一化。
5. **绝对折扣（Absolute discounting）。** 从所有计数里减去一个固定的折扣 `D`，把腾出来的质量重新分配给没见过的。
6. **Kneser-Ney。** 绝对折扣，外加为低阶模型做一个聪明的选择：用*续接概率*（continuation probability，一个词出现在多少种上下文里）代替原始词频。

（补充，既有内容保留）

Laplace加一平滑：(count(context,w)+1)/(count(context)+V)。它给未见词留概率，但会挪走很多常见词的概率。Good-Turing、插值、回退、Katz、绝对折扣都是处理稀疏统计的路线。

（补充 2026-11-06）平滑方法的阶梯，一行为一个“更聪明的挪法”（0.3 的手算是第一级）：

| 方法 | 一句话白话 | 相对上一级的进步 |
|---|---|---|
| Laplace加一 | 每个计数加一 | 有下限，但一刀切太狠 |
| Good-Turing | 按“频次的频次”整体重分配 | 匀多少由统计决定，不是拍脑袋 |
| 插值 | 高阶低阶加权混合 | 高阶计数少时自动信低阶 |
| 回退（Katz） | 高阶计数为零才降级 | 高阶证据充分时不被稀释 |
| 绝对折扣 | 所有非零计数减固定D | 比“加一”温和得多 |
| Kneser-Ney | 折扣＋continuation低阶 | 低阶看“百搭程度”不看词频 |

（补充 2026-11-06）Laplace 的代价在0.3已经手算过：必然事件 P(天气|今天) 从1.0跌到1/3。根子是它**把匀出去的份额按候选词数平分**——V=7 时每个未见词各拿1/10，哪怕语料里它们从未露面。词表越大（真实任务几十万词），分母被 V 撑得越大，常见词被压得越惨，所以原课说它“simple, terrible on rare events”。

原文：**Kneser-Ney 的洞见很深。** “San Francisco”是一个常见的 bigram。unigram “Francisco”大多出现在“San”之后。天真的绝对折扣会给“Francisco”一个很高的 unigram 概率（因为计数高）。Kneser-Ney 注意到“Francisco”只出现在一种上下文里，于是相应地调低它的续接概率。结果：一个以“Francisco”结尾的新 bigram 得到了恰到好处的低概率。

（补充，既有内容保留）

Kneser-Ney的核心是低阶分布采用“出现在多少种不同左上下文中”，而非单纯词频。例如固定搭配中高频的词，不一定适合任何上下文。源码仅演示固定折扣bigram，不是完整Modified Kneser-Ney实现。

（补充 2026-11-06）把“旧金山”例子数化：设语料里 Francisco 出现25次、**全部**跟在 San 后面；city 出现20次、前面跟着 big/small/beautiful/quiet……共20种不同的词。新上下文 "a lovely ___" 要接词时：按词频回退会选 Francisco（25>20）；按 continuation 会选 city（20种前文>1种前文）。城市赢——因为“跟着什么都行”才配得上未知的新上下文。源码里 continuation_prob 的分母 total_unique_bigrams（不同bigram对的总数）正是“多少种前文”的计数，lambda_prev 是每个上下文折扣腾出的总质量，两者相乘把匀出的概率按“百搭程度”分配。

原文：**评估：困惑度（perplexity）。** 留出测试集上每个词的“平均负对数似然”的指数。越低越好。困惑度为 100 意味着模型的困惑程度，相当于在 100 个词里均匀选择。

$$\text{PPL} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \log P(w_i \mid \text{context}_i)\right)$$

公式解读：先对每个位置的 $\log P(w_i \mid \text{context}_i)$ 求和再除以总 token 数 $N$，得到平均负对数似然（取负号后），最后整体取指数。自然对数下它就是 $e^{H_{\text{nats}}}$，与前面 $2^{H_{\text{bits}}}$ 是同一件事。原课的数值读法：PPL=100 表示模型每一步像在 100 个词里均匀瞎猜；越低说明每步越确定。4.5 节的 `perplexity` 函数就是按这条式子写的（并带一个数值截断）。

（补充，既有内容保留）

（补充 2026-11-06）PPL 的两种读法，都从0.3的 exp(1.325)≈3.76 出发：**等效分支数**——每步像在3.76个等概率候选里掷骰子；**几何平均概率的倒数**——模型给每个真实词的平均概率约 1/3.76≈0.27。两个读法同一件事，前者好讲，后者好算。今天评估 LLM 报的 PPL 就是这个数（词级、指定分词器下），三个不可比陷阱要背下来：**分词器不同不可比**（token 单位不同）、**对数底不同不可比**（nats 与 bits 只差常数但别混着报）、**语料不同不可比**。原课 Use It 的规矩：比较两个系统，必须同切词、同大小写、同边界、同测试集。

（补充 2026-11-06）Shannon 1951 年的猜字母实验（历史背景）：把英文句子的下一个字母盖住，让人逐个猜直到猜中，记录猜测次数。有趣的是猜测次数序列本身就是文本的无损编码——第二个猜家能按同样顺序还原每个字母。实验测出英文每字母约0.6~1.3比特（27个符号的均匀上限是 log2(27)≈4.75比特），说明四分之三的结构是“强制步”。每个语言模型都是这场猜谜游戏的机械选手：交叉熵是它的得分，困惑度是得分的另一种写法，上下文长度是选手的记忆——trigram 只有两词记忆，Transformer（[第10课](<10：注意力机制——Bahdanau、Luong与QKV.md>)）带着几万词的记忆玩同一个游戏。原课参考：调好的4-gram KN 在 Brown 语料上 PPL 约140，同测试集 Transformer 约15~30，约10倍差距就是领域转向神经的原因。

（原文插图 `ngram-backoff`：一张带 $n$ 滑块的可交互演示——语料中实际观测到的 n-gram 占全部可能 n-gram（词表的 $n$ 次方）的比例，随 $n$ 升高而塌缩，$n\ge4$ 时大部分上下文从未见过，必须回退到更短、更密的阶。）

### 2.2 用一个小例子把概念串起来（补充）

若上下文like后cats出现2次、dogs出现1次，不平滑的概率为2/3和1/3。Laplace在预测词表大小V时分母变3+V；KN则先折扣已有计数，再按词拥有的不同前驱分配剩余质量。文本生成是在这个分布上采样，所以小语料也可能生成语法很奇怪的句子；概率平滑不是语法规则。

## 三、操作前准备

原课 Build It 一节在标题后没有额外的前置说明，直接进入第 1 步；本节保留旧笔记的环境与数据准备提示。

本课Build It仅需标准库。准备“每个句子是一串token”的列表，而不是把所有句子连成一个字符串。固定训练/测试划分、词表和UNK映射，避免测试词偷偷进入训练统计。

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 5 步（trigram 计数 → Laplace 平滑 → Kneser-Ney → 采样生成 → 困惑度），每步先给代码、再给说明。旧笔记的 5 个代码块已含原课代码（并多出少量中文注释），下列各节逐字保留旧代码块，只补译原课代码前后的说明；同一段代码不重复贴两份。

### 4.1 第 1 步：trigram 计数——统计N-gram与上下文

原文导语：原课本步代码前没有说明文字，直接给出计数与原始概率两个函数。

~~~python
from collections import Counter, defaultdict


# 按句添加边界，避免把句尾与下一句开头当正常转移。
def train_ngram(corpus_tokens, n=3):
    ngrams = Counter()
    contexts = Counter()
    for sentence in corpus_tokens:
        padded = ["<s>"] * (n - 1) + sentence + ["</s>"]
        for i in range(len(padded) - n + 1):
            ctx = tuple(padded[i:i + n - 1])
            word = padded[i + n - 1]
            ngrams[ctx + (word,)] += 1
            contexts[ctx] += 1
    return ngrams, contexts


def raw_probability(ngrams, contexts, context, word):
    ctx = tuple(context)
    if contexts.get(ctx, 0) == 0:
        return 0.0
    return ngrams.get(ctx + (word,), 0) / contexts[ctx]
~~~

原文：输入是一个已分词的句子列表。输出是 n-gram 计数与上下文计数。`<s>` 与 `</s>` 是句子边界。

（补充，既有内容保留）

train_ngram为每句添加边界并累计计数。raw_probability用联合计数/上下文计数，未见上下文返回0；若测试中出现0，真实负对数损失为无穷。

### 4.2 第 2 步：Laplace 平滑——用Laplace平滑

原文导语：原课本步代码前没有说明文字，直接给出加一平滑函数。

~~~python
def laplace_probability(ngrams, contexts, vocab_size, context, word):
    ctx = tuple(context)
    numerator = ngrams.get(ctx + (word,), 0) + 1
    denominator = contexts.get(ctx, 0) + vocab_size
    return numerator / denominator
~~~

原文：给每个计数加一。它做到了平滑，但把过多的概率质量分给了没见过的事件，连“罕见但已知”的事件也跟着受伤。

$$P_{\text{Laplace}}(w \mid \text{context}) = \frac{\text{count}(\text{context}, w) + 1}{\text{count}(\text{context}) + |V|}$$

公式解读：对应 4.2 代码的两行——`numerator = ngrams.get(ctx + (word,), 0) + 1`、`denominator = contexts.get(ctx, 0) + vocab_size`。每个候选词的计数先加 1；分母要给词表里的 $|V|$ 个候选各留一份“虚拟计数”，所以是 count(context) 加上 `vocab_size`（$|V|$）。这正是 0.3 节手算里 “3+7” 的来历。原课对它的评价就是上面那句：简单，但对罕见事件很糟糕。

（补充，既有内容保留）

V必须与预测词表一致，例如是否包含EOS、是否排除BOS。给词表之外的任意字符串也使用同一公式，会破坏归一化语义，因此需要先映射UNK。

### 4.3 第 3 步：Kneser-Ney（bigram，插值）——构造bigram Kneser-Ney

原文导语：原课本步代码前没有说明文字，直接给出固定折扣、插值形式的 bigram Kneser-Ney 函数。

~~~python
# 教学版固定折扣bigram模型，不是完整Modified KN。
def kneser_ney_bigram_model(corpus_tokens, discount=0.75):
    unigrams = Counter()
    bigrams = Counter()
    unigram_contexts = defaultdict(set)

    for sentence in corpus_tokens:
        padded = ["<s>"] + sentence + ["</s>"]
        for i, w in enumerate(padded):
            unigrams[w] += 1
            if i > 0:
                prev = padded[i - 1]
                bigrams[(prev, w)] += 1
                unigram_contexts[w].add(prev)

    total_unique_bigrams = sum(len(ctx_set) for ctx_set in unigram_contexts.values())
    continuation_prob = {
        w: len(ctx_set) / total_unique_bigrams for w, ctx_set in unigram_contexts.items()
    }

    context_totals = Counter()
    for (prev, w), count in bigrams.items():
        context_totals[prev] += count

    unique_follow = defaultdict(set)
    for (prev, w) in bigrams:
        unique_follow[prev].add(w)

    def prob(prev, w):
        count = bigrams.get((prev, w), 0)
        denom = context_totals.get(prev, 0)
        if denom == 0:
            return continuation_prob.get(w, 1e-9)
        first_term = max(count - discount, 0) / denom
        lambda_prev = discount * len(unique_follow[prev]) / denom
        return first_term + lambda_prev * continuation_prob.get(w, 1e-9)

    return prob
~~~

原文：三个活动部件。`continuation_prob` 捕捉的是“这个词出现在多少种不同的上下文里？”（这正是 Kneser-Ney 的创新）。`lambda_prev` 是折扣释放出来的概率质量，用来给回退项（backoff）加权。最终概率等于打了折的主项，加上加权后的续接项。

$$\begin{aligned}
P(w \mid \text{prev}) &= \frac{\max(\text{count}(\text{prev}, w) - D,\, 0)}{\text{count}(\text{prev})} + \lambda_{\text{prev}} \cdot P_{\text{cont}}(w) \\
\lambda_{\text{prev}} &= \frac{D \cdot \left|\{w : (\text{prev}, w) \in \text{bigrams}\}\right|}{\text{count}(\text{prev})} \\
P_{\text{cont}}(w) &= \frac{\left|\text{contexts}(w)\right|}{\sum_{w'} \left|\text{contexts}(w')\right|}
\end{aligned}$$

公式解读：第一条对应 `first_term + lambda_prev * continuation_prob.get(w, 1e-9)`——第一项是“打了折的主项”：把 $(\text{prev}, w)$ 的计数减掉固定折扣 $D$（`discount`，默认 0.75），结果不为负（`max(..., 0)`），再除以 prev 这个上下文的总计数 `denom`；第二项是“加权后的续接项”：$\lambda_{\text{prev}}$ 乘以 $P_{\text{cont}}(w)$。第二条对应 `lambda_prev = discount * len(unique_follow[prev]) / denom`：上下文 prev 后面出现过的每种不同后继词（`unique_follow[prev]`）各被折扣腾出一点质量 $D$，乘起来就是被释放的总质量，再除以 count(prev)；这个 $\lambda_{\text{prev}}$ 就是原课说的“折扣释放出来、用来给回退项加权的质量”。第三条对应 `w: len(ctx_set) / total_unique_bigrams`：分子是词 $w$ 出现过的不同前驱（左上下文）个数，分母是所有词的“不同前驱—词对”总数——不按原始词频，而按“这个词出现在多少种不同上下文里”分配（即 2.1 节“旧金山”例子与旧节 2.2 like/cats 例的数学化）。`continuation_prob.get(w, 1e-9)` 中的 `1e-9` 是缺失词的演示兜底，不是严格的 OOV 处理；若某上下文的 `denom == 0`，函数直接返回该续接概率。

（补充，既有内容保留）

continuation看每个词拥有多少种前驱；折扣腾出的质量按continuation重新分配。源码对缺失词给1e-9，是演示兜底，不是严格的完整OOV处理。

### 4.4 第 4 步：用采样生成文本——按概率采样文本

原文导语：原课本步代码前没有说明文字，直接给出采样生成函数（`prob_fn` 接收前一个词 `tokens[-1]` 与候选词）。

~~~python
import random


# 按候选概率采样，需非空prefix与正的概率总和。
def generate(prob_fn, vocab, prefix, max_len=30, seed=0):
    rng = random.Random(seed)
    tokens = list(prefix)
    for _ in range(max_len):
        candidates = [(w, prob_fn(tokens[-1], w)) for w in vocab]
        total = sum(p for _, p in candidates)
        r = rng.random() * total
        acc = 0.0
        for w, p in candidates:
            acc += p
            if r <= acc:
                tokens.append(w)
                break
        if tokens[-1] == "</s>":
            break
    return tokens
~~~

原文：按概率成比例地采样。不同的种子总能给出不同的输出。要得到类似束搜索（beam search）的输出，就在每一步取 argmax（贪心），再加一个小小的随机旋钮（温度，temperature）。

$$p(w \mid \text{prev}) = \frac{\mathrm{prob\_fn}(\text{prev}, w)}{\sum_{w' \in V} \mathrm{prob\_fn}(\text{prev}, w')}, \qquad r \sim U(0, \text{total}),\ \text{取累加和首个} \ge r \text{的候选}$$

公式解读：代码先算 `candidates = [(w, prob_fn(tokens[-1], w)) ...]` 与 `total = sum(p for _, p in candidates)`，即把每个候选的原始分归一到总质量 $\text{total}$ 上；再抽一个 $[0, \text{total})$ 内的随机数 $r$，按候选顺序累加 `acc`，命中第一个 `acc >= r` 的词（等价于以 $p(w \mid \text{prev})$ 成比例的概率抽中它）。词表 $V$ 应包含 `</s>` 而不含 `<s>`（见本节下方保留的旧讲解；旧第七节第 1 条另提醒，候选全为 0 时这段代码可能误选首词）。原课提到的贪心（每步取 argmax）与“温度”随机旋钮在这里只是点名、没有给出公式；旧第七节第 5 条提醒：温度缩放与 argmax、beam search 不是同一种解码。

（补充，既有内容保留）

generate要求非空prefix，prob_fn接受前一个词与候选词，所以原接口是bigram，不能直接接trigram。候选词表应包含EOS而不是BOS；max_len限制新增token数，随机种子只保证相同条件可复现。

### 4.5 第 5 步：困惑度——计算困惑度

原文导语：原课本步代码前没有说明文字，直接给出困惑度函数。

~~~python
import math


# 用自然对数累加损失，再取指数；注意零概率截断。
def perplexity(prob_fn, sentences):
    total_log_prob = 0.0
    total_tokens = 0
    for sentence in sentences:
        padded = ["<s>"] + sentence + ["</s>"]
        for i in range(1, len(padded)):
            p = prob_fn(padded[i - 1], padded[i])
            total_log_prob += math.log(max(p, 1e-12))
            total_tokens += 1
    return math.exp(-total_log_prob / total_tokens)
~~~

原文：越低越好。在 Brown 语料上，一个调好的 4-gram KN 模型困惑度大约 140。在同一个测试集上，一个 Transformer 语言模型能达到 15—30。差距约 10 倍。正是这个差距促使这个领域往前走了。

$$\text{PPL}_{\text{code}} = \exp\left(-\frac{1}{N}\sum \log \max\!\left(p_i,\, 10^{-12}\right)\right)$$

公式解读：与 2.1 节的理论式同型，唯一差别是每个 $p_i$ 先经过 `max(p, 1e-12)` 的数值截断再取自然对数；$N$ 是逐句加边界后所有相邻转移的总数（代码里的 `total_tokens`）。若真实概率为 0，严格的 PPL 是无穷大，截断后得到的是一个有限的教学演示值（旧讲解已指出这一点）。原课参考数字（140 与 15—30、约 10 倍）只作量级说明，不是本机实测。

（补充，既有内容保留）

源码逐句加入BOS/EOS，以bigram概率累加自然对数。max(p,1e-12)是数值截断，遇到真实0概率时得到的是截断后的指标，不能冒充严格PPL；空测试集也需先检查。

## 五、把代码运行起来：补充入口与检查

补充标准库入口，按上文定义完成后运行：
~~~python
sentences = [["i", "like", "cats"], ["i", "like", "dogs"], ["you", "like", "cats"]]
prob = kneser_ney_bigram_model(sentences)
vocab = sorted({w for sent in sentences for w in sent} | {"</s>"})
# 源码EOS使用字符串</s>，与这里词表保持一致。
print("词表：", vocab)
print("like后的概率和：", sum(prob("like", w) for w in vocab))
print(generate(prob, vocab, prefix=["i"], max_len=10, seed=0))
print(perplexity(prob, sentences))
~~~
上面prob是训练函数返回的bigram概率闭包。概率和应接近1的前提是覆盖了全部训练后继词。训练集PPL只作连通性检查，不能当泛化评估。没有承诺固定生成句子或性能提升幅度。

## 六、Use It：使用现成工具

原文导语：原课 Use It 一节没有引导段，直接列出四个适用场景。

原文：

- **古典 NLP 教学。** 这是你能得到的、对平滑、MLE 与困惑度最清晰的接触。
- **KenLM。** 生产级 n-gram 库。在对延迟敏感、要求低延迟的语音与机器翻译系统里被用作重打分器（rescorer）。
- **设备端自动补全。** 键盘里的 trigram 模型。到今天仍然是。
- **基线。** 在宣布你的神经语言模型很好之前，永远先算一个 n-gram 语言模型的困惑度。如果你的 Transformer 没有大幅胜出 KN，那说明哪里出了问题。

（补充，既有内容保留）

原文推荐KenLM和nltk.lm实现更成熟的N-gram基线。KenLM适合高效查询/模型存储；nltk.lm便于教学。保持相同切词、大小写、边界、UNK和测试数据后再比较，避免拿词级PPL与字符级PPL或不同语料分数混比。

## 七、失败模式、原文边界与工程注意

1. generate中若全部候选概率为0，原代码可能误选首词，应显式报错或回退，不能视为正常采样。
2. 空prefix会访问tokens[-1]报错；空评估集会除零。
3. 固定seed不表示换seed必然得到不同文本。
4. 原文生成入口仅看最后一个词；要做trigram必须传递完整上下文并相应改写函数。
5. 温度缩放与argmax、beam search不是同一种解码。
6. 在测试集上构词表/调平滑参数会泄漏信息。
7. 底数转换只改变熵单位，不解决不同tokenization的可比性。

原文边界（续编为第 8—11 条；原课没有独立的失败模式小节，以下均取自原课正文中的边界表述）：

8. 原文边界（第 4 步的采样说明）：原课说“按概率成比例地采样。不同的种子总能给出不同的输出。”——这是定性表述；当概率分布退化为单点、候选词表只剩一项，或随机数恰好落进同一区段时，换种子也可能给出相同输出（与旧第 3 条一致）。
9. 原文边界（第 5 步代码）：`max(p, 1e-12)` 是一次数值截断：真实零概率时严格 PPL 为无穷大，截断后算出的是有限值（与 4.5 旧讲解一致）；原课参考的 Brown 语料 140 与 Transformer 15—30 只是一组量级参照，不是本机实测。
10. 原文边界（Key Terms 的“困惑度”）：“困惑度为 100 意味着模型的困惑程度相当于在 100 个词里均匀选择。”——这是读法上的比喻（等效分支数），不是“PPL 超过 100 即不合格”的阈值；PPL 只有在同分词、同测试集下才可比较（见 2.1 节旧补充与 Use It 旧段）。
11. 原文边界（Use It 的“基线”）：“在宣布你的神经语言模型很好之前，永远先算一个 n-gram 语言模型的困惑度。”——这是原课给工程实践的建议；旧第七节第 6、7 条已提醒测试集泄漏与底数／分词的可比性问题，照做时需一并遵守。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节说明：保存为 `outputs/prompt-lm-baseline.md`——一份“在训练神经语言模型之前，构建一个可复现的 n-gram 语言模型基线”的提示词。其 frontmatter 为 `name: lm-baseline`、`description: Build a reproducible n-gram language model baseline before training a neural LM.`、`phase: 5`、`lesson: 16`。原文提示词正文（给定一个语料与目标任务：下一个词预测、重打分、困惑度基线）的中译：

1. **n-gram 阶数。** 通用英语用 trigram；语料大就用 4-gram；语音重打分用 5-gram。
2. **平滑。** Modified Kneser-Ney 是默认选择；Laplace 只用于教学。
3. **库。** 生产用 `kenlm`，教学用 `nltk.lm`，只有为了学习才自己手写。
4. **评估。** 在训练集与测试集切词一致的前提下，报告留出困惑度。

原文剩余要求：拒绝报告“被比较的两个系统用了不同切词”而算出来的困惑度——困惑度数字只有在切词完全相同时才可比。标出测试集的 OOV（未登录词）率；除非在训练时为 `<UNK>` 预留一个特殊 token，否则 KN 对 OOV 处理得很差。

（以上是对原文提示词的中译；下面保留旧笔记的中文自查模板。）

下面是原课 Ship It 的中文学习版，直接保存在本篇，不另外创建输出文件。原文中的固定样本数禁令、性能保证等，只能作为待验证建议，不能当作普遍定律。

~~~markdown
建立计数语言模型基线，说明阶数、边界、分词、UNK、平滑方法和折扣；先验证各已见上下文概率和，再在固定测试集测PPL与采样质量。报告截断零概率的处理，不预先保证比另一方法降低多少。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译：

1. （Easy）在一个 1,000 句的莎士比亚语料上训练一个 trigram 语言模型。生成 20 个句子。它们会局部可信、整体不连贯。这是最经典的演示。
2. （Medium）在留出的莎士比亚数据划分上，为你的 KN 模型实现困惑度。与 Laplace 对比。你应该会看到 KN 的困惑度比 Laplace 低 30%—50%。
3. （Hard）构建一个 trigram 拼写纠错器：给定一个拼错的词及其上下文，生成候选纠正，并按它们在语言模型下的上下文概率排序。在 Birkbeck 拼写语料（公开）上评估。

（补充，既有练习与验收标准保留）

1. Easy：收集1000句Shakespeare文本，训练trigram并生成20段。需要补充支持两词上下文的生成函数，不能直接调用原bigram入口冒充trigram。
2. Medium：在相同bigram阶数与词表下比较Laplace和Kneser-Ney的held-out PPL，报告实测，不把原文30%～50%改善当保证。
3. Hard：实现编辑距离候选拼写纠错器，用语言模型给候选上下文打分；在Birkbeck等公开拼写错误数据上评价，区分候选召回与排序准确率。

## 十、术语与完成标准

原课 Key Terms 表（7 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| N-gram（N 元语法） | 词序列 | 连续 `n` 个 token 构成的序列。 |
| 平滑（Smoothing） | 避免零概率 | 重新分配概率质量，使没见过的事件获得非零概率。 |
| 困惑度（Perplexity） | 语言模型质量指标 | 留出数据上的 `exp(-平均对数概率)`。越低越好。 |
| 回退（Backoff） | 回退到更短的上下文 | 如果 trigram 计数为零，就用 bigram。Katz 回退把这件事形式化。 |
| Kneser-Ney | n-gram 的最好平滑 | 绝对折扣 + 为低阶模型采用续接概率。 |
| 续接概率（Continuation probability） | KN 专属 | `P(w)` 按 `w` 出现过的上下文数量加权，而不是按原始计数。 |
| 文本熵（Entropy of text） | 每个符号的信息量 | 在给定上下文时编码下一个符号平均需要的比特数。香农 1951 年对印刷体英语的估计（最多 100 个字母的上下文）：0.6—1.3 比特/字母，在任何模型存在之前测得。 |

（补充，既有术语速览保留）

N-gram：局部计数语言模型；backoff：回退低阶；interpolation：多阶插值；continuation probability：上下文多样性概率；cross-entropy：平均负对数概率；perplexity：困惑度。

完成检查：

- 能手算bigram计数与加一平滑。
- 能解释KN不是按词频回退。
- 能区分训练PPL和测试PPL。
- 能指出原生成器的上下文阶数。

## 十一、验证范围与来源许可

原课 Build It 共 5 个分段，相关代码和示例均嵌入本篇；Use It 的代码也保留。正文必要的补充入口会明确标为补充，不冒充原文代码。Python 代码做静态语法检查；含交互提示符、展示输出或占位的片段单独标识，不假装可以直接作为完整脚本运行。具体执行结果以第五节及章节导航的验证记录为准；未执行的训练、下载、外部模型/API 结果不写成实测。

2026-12-26 重写记录：按“原文完整翻译＋补充，只多不少”的规范重写本篇。补译内容：篇首一句话导语与元信息（类型 Build、语言 Python、前置第五阶段第 01 课与第二阶段第 14 课、时长约 45 分钟）；一节 The Problem 三段逐句全译；二节 The Concept 的原文唯一小节“The prediction game”全文逐句全译（含 Shannon 1951 猜字母实验与 27 符号 `log2(27) ≈ 4.75` 比特、交叉熵／困惑度／上下文长度三点、比特与 nat 单位切换、n-gram 概率与计数公式、零计数问题与 2007 年 Brown 语料 30% 未见 4-gram、六种平滑方法列表、Kneser-Ney 的“San Francisco”洞见、困惑度的定义与代码公式）；三节补入“原课 Build It 无前置说明”的一句交代；四节 5 个 Step 的全部代码前后说明（<s>/</s> 边界、加一过分配、KN 三块零件、按概率采样与贪心／温度、Brown 140 对比 Transformer 15—30）；六节 Use It 四条全文；七节原文边界续编 4 条；八节 Ship It 产出文件名 `outputs/prompt-lm-baseline.md` 与提示词正文中译；九节 3 道练习完整题面（Easy/Medium/Hard）；十节 Key Terms 7 行三列表；十一节 Further Reading 5 条中译。公式：新增 9 处 `$$…$$` 并各配“公式解读”（2.1 节 n-gram 条件概率、MLE 计数比、交叉熵比特式、困惑度 `2^bits = e^nats`、留出困惑度共 5 处；4.2 节 Laplace 1 处；4.3 节 KN 主式+λ+续接概率合并为 1 个对齐式 1 处；4.4 节采样 1 处；4.5 节带截断的困惑度 1 处），原文数字均作“原课参考”。插图：原文 `ngram.svg` 图片 1 处、`prediction-game` 与 `ngram-backoff` 两个 figure 各 1 处，共 3 处文字提及（原课本节无 mermaid 图）。旧内容归位：零节 0.1—0.5 整节与结尾分隔线原样保留；一节旧概括放在全译之后标“（补充，既有概括保留）”；二节旧概念段与 2026-11-06 各补充（马尔科夫假设、平滑阶梯表、Laplace 代价、旧金山数化、PPL 两种读法、Shannon 历史背景）逐字保留并按主题插到对应译文之后，旧 `### 2.9 用一个小例子把概念串起来（补充）` 顺延为 `### 2.2`（标题文字未改）；三节旧准备文字原样；四节 5 个旧代码块逐字保留（旧块已含原文代码并多出注释，故不重复贴原文代码）与 5 段旧讲解原样；五节旧入口原样；六节旧段原样；七节旧 7 条原样并续编 8—11；八节旧模板原样；九节旧练习简述与验收标准原样；十节旧术语速览与完成检查原样；十一节旧验证段落与 MIT 许可块逐字保留。交叉引用：旧文仅“第二节要讲的稀疏问题”一处，仍指本节（二、核心概念与推导），未改。本次重写未运行任何代码、未下载或训练任何模型，旧验证记录（2026-11-06）原样保留，不代表本次执行结果。

原文 Further Reading 部分的中译：

- 香农（Shannon, 1951），《Prediction and Entropy of Printed English》（印刷英语的预测与熵）——那场猜谜游戏实验，定义了至今每个语言模型仍在优化的目标。
- Jurafsky 与 Martin，《Speech and Language Processing》第 3 章（2026 草案）——n-gram 语言模型与平滑的经典论述。
- Chen 与 Goodman（1998），《An Empirical Study of Smoothing Techniques for Language Modeling》——确定 Kneser-Ney 为最佳 n-gram 平滑器的论文。
- Kneser 与 Ney（1995），《Improved Backing-off for M-gram Language Modeling》——Kneser-Ney 的原始论文。
- KenLM——快速的生产级 n-gram 语言模型，到 2026 年仍用于对延迟敏感的应用。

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
