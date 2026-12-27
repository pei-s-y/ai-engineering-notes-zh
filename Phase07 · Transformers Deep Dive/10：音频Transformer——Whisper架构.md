# 10：音频Transformer——Whisper架构

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases%2F07-transformers-deep-dive%2F10-audio-transformers-whisper) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/07-transformers-deep-dive/10-audio-transformers-whisper/docs/en.md)。原题：Audio Transformers — Whisper Architecture。原文一句话导语：“音频是频率随时间变化的图像。Whisper 就是一个吃 mel 频谱图、然后开口说话的 ViT。”原文元信息：类型 Learn；语言 Python（仓库 `code/` 仅含 `main.py`）；前置第 7 阶段第 05 课（完整 Transformer）、第 08 课（编码器-解码器）、第 09 课（ViT）；时长约 45 分钟。

## 零、初学者先读：把声音先变成“图”，再交给 Transformer 转述

> 2026-11-06 整理的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。[第09课](<09：视觉Transformer——ViT与图像块.md>)刚证明"图像切块就能喂 Transformer"，本课把同一招用在音频上：先把声音画成"频率×时间"的图（mel 谱），再让一个编码器-解码器（[第05课](<05：完整Transformer——编码器与解码器.md>)、[第08课](<08：T5与BART——编码器-解码器模型.md>)）把它转述成文字。

### 0.1 先理解这一课在做什么

Whisper（OpenAI，2022）干的事：听 30 秒音频，输出这段话的文字。它没有发明新架构——编码器读"声音的图"，解码器自回归地写文字，就是 [第05课](<05：完整Transformer——编码器与解码器.md>) 的教科书结构。真正特别的是三件事：一，音频先变成 log-mel 频谱图，这张"图"就是编码器的输入序列（第09课思路的音频版）；二，解码器的开头几个特殊 token（任务 token）告诉模型"这次是转写还是翻译、什么语言"；三，一个模型同时学会了转写、翻译、语种识别、时间戳，靠 68 万小时的弱标注音频喂出来。原课的口号：**音频是"频率随时间变化的图像"，Whisper 就是一个吃 mel 谱图、然后开口说话的 ViT。**

整条流水线用一行伪代码概括（数字全部来自 0.3 的手算）：

~~~
30秒音频 → 480,000采样点 → 3,000帧×80mel格（图） → 卷积茎 → 1,500 token
        → 24层编码器 → 1,500个隐藏状态
        → 解码器（提示：<|startoftranscript|><|en|><|transcribe|><|0.00|>）→ 逐token输出文字
~~~

看不懂中间的数字没关系，0.3 节会一个一个算给你看。

### 0.2 本课术语先翻成白话

- 采样率（sample rate）=每秒记录多少个空气压强数值；语音标准是 16 kHz，即每秒 16,000 个数
- 帧（frame）=一个 25 毫秒的采样窗口；步进（hop/stride）=相邻帧起点相隔的 10 毫秒
- mel 频率格（mel bin）=纵轴上的一格频带；Whisper 用 80 格，mel 刻度按人耳分辨力压扁高频
- mel 频谱（mel spectrogram）=一张二维图：横轴时间帧、纵轴频率格、格子里是能量
- log-mel=对 mel 谱取对数，更贴近人耳对响度的感知；"Whisper 看到的图"就是它
- 卷积茎（convolutional stem）=编码器前的两层一维卷积，把 3,000 帧降采样到 1,500
- 自回归（autoregressive）=每次用已生成的全部 token 预测下一个 token，见 [第07课](<07：GPT——因果语言建模.md>)
- 多任务学习（multi-task learning）=一个模型同时学转写、翻译、语种识别等，靠任务 token 区分
- 任务 token（task token）=解码器开头的特殊词，如 `<|transcribe|>`、`<|en|>`，告诉模型干什么
- BPE（Byte Pair Encoding）=把文本切成子词单元的词表方案；Whisper 的词表是 GPT-2 的超集
- 束搜索（beam search）=每步保留 5 个候选句子的解码策略（beam 宽度 5）
- VAD（Voice Activity Detection，语音活动检测）=先找出"有人在说话"的段落，把静音切掉
- CTC=经典 ASR 的对齐无关损失函数；**Whisper 不用它**，这是它与老式 ASR 的分水岭
- 说话人分离（diarization）=标注"谁在什么时候说"；Whisper 不做，要配 pyannote
- WER（Word Error Rate，词错误率）=转写结果与标准答案的编辑距离百分比
- 弱标注（weakly-labeled）=从互联网上抓的、质量参差的字幕/配文，不是人工精标
- （补充）音素（phoneme）=语言里能区分词义的最小语音单位（例如英语里的 /k/、/æ/、/t/）；传统 ASR 常需要先标注音素序列，Whisper 跳过这一步
- （补充）声码器（vocoder）=把频谱/声学特征还原成可播放音频波形的模块；Whisper 只做“声音→文字”，不需要声码器
- （补充）HMM（Hidden Markov Model，隐马尔可夫模型）=经典语音识别中用于把声学帧对齐到音素与词序列的概率图模型；Whisper 用端到端编码器-解码器彻底取代了它
- （补充）FFT（Fast Fourier Transform，快速傅里叶变换）=把一帧时域波形分解成各频率分量的高效算法，是计算真实 mel 频谱的前置步骤

### 0.3 用小数字走一遍

Whisper 的输入约定：16 kHz 采样、25 ms 窗、10 ms 步进、80 个 mel 频率格、固定 30 秒。

1. **30 秒有多少个采样点？** 16,000 × 30 = 480,000 个。
2. **一帧多长？** 25 ms × 16,000/ms = 400 个采样点；步进 10 ms = 160 个采样点。
   （核对：上行 `16,000/ms` 为原笔记笔误，16 kHz 是 `16,000/s` 即 `16/ms`，故 25 ms × 16/ms = 400 个采样点、10 ms × 16/ms = 160 个采样点。）
3. **有多少帧？** 按"每 10 ms 一个帧起点"的口径：480,000 ÷ 160 = **3,000 帧**（原课的 ~3,000 即此）。若严格按原课 `frame_signal` 的切片规则（起点从 0 到 480,000−400，步进 160，且不许最后一帧越界），则是 floor((480,000−400)/160)+1 = **2,998 帧**——差的 2 帧是尾部边界处理，量级不变。
4. **输入"图"有多少格？** 3,000 帧 × 80 mel 格 = **240,000 个输入数值**。这就是 Whisper 眼里的"一张 3,000×80 的图"。
5. **编码器实际处理多少 token？** 卷积茎两层 stride-2 卷积把 3,000 帧砍半再砍半 → **1,500 个 token** 进入 24 层编码器（large 模型，d_model=1,280）。

序列长度的量级感（补充，接 [第09课](<09：视觉Transformer——ViT与图像块.md>)）：一句话约 30 个词；ViT 一张图 197 个 token；**Whisper 30 秒音频 1,500 个 token**——比 ViT 还长 7 倍多，这就是音频任务天然更贵的原因。

再验一下 1 秒的小情形（原课 Easy 练习）：16,000 个采样点，严格切片是 floor((16,000−400)/160)+1 = **98 帧**，原课口径"约 100 帧"=16,000÷160。手算对得上。

时间戳粒度：0.02 秒一个 → 30 秒共 30/0.02 = 1,500 个可能的时间戳位置，恰好与编码器 token 数同量级。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

这是 **Learn 型课**：原课没有完整 Build It 代码，只有两个短函数——`frame_signal`（分帧）和 `whisper_prompt`（任务 token 拼接），其余步骤是文字描述。读的顺序：先看 `frame_signal` 对应 0.3 的第 2、3 步（400/160 的由来）；再看 `whisper_prompt` 对应第二节的"任务 token"（Step 5）；架构本身（mel 谱、卷积茎、编码器、解码器）在第二节按概念理解，不敲代码。原课明说：生产里你真正会碰的就是这两段——分帧流水线和提示词格式。Learn 型课的学法与 Build 型不同：动手的分量减少，把时间花在"每个架构决策为什么这么做"上——本节的 0.5 检查题就是为此设计的。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么 mel 频谱说是一张"图"？它的"行、列、像素值"分别是什么？

**参考答案：** 列是时间帧（每 10 ms 一帧），行是 80 个 mel 频率格，像素值是那一帧里该频带的能量（取过对数）。3,000 列 × 80 行 = 240,000 个格子——一张长条形的灰度图，所以原课说 Whisper 是"吃 mel 谱图的 ViT"。

**问题2：** 同一段法语音频，想要英语文字输出，解码器开头要放什么 token？

**参考答案：** `<|startoftranscript|>`、`<|fr|>`、`<|translate|>`、`<|0.00|>`——语种 token 标音频的语言（fr），任务 token 选"翻译"而不是"转写"。模型在训练时就见过这种组合，等于用前缀控制任务。

**问题3：** 为什么 Whisper 处理 1,500 个 token 而 30 秒音频明明有 3,000 帧？

**参考答案：** 编码器前的卷积茎（两层 Conv1D）把帧数从 3,000 降到 1,500，1,500 是进入编码器的数量。这个降采样很便宜，却让注意力开销降到四分之一。（核对：原课正文写"两层 kernel 3、stride 2"，但两层都取 stride 2 应得 3,000→1,500→750；真实 Whisper 的卷积茎是第一层 stride 1、第二层 stride 2，结果 3,000→1,500。原课的 1,500 与真实模型一致，"两层都是 stride 2"应为其笔误，以 1,500 为准。）

能自己算出 480,000 → 3,000 帧 → 1,500 token 这条链后，进入正文。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

在 Whisper（OpenAI，Radford et al. 2022）出现之前，最先进的自动语音识别（automatic speech recognition，ASR）意味着 wav2vec 2.0 和 HuBERT——自监督特征提取器加上一个微调后的输出头（补充：两者都先在大量无标注语音上做掩码预测学声学表征，再在特定语种的标注数据上微调解码头）。质量高、数据管线昂贵、对领域变化脆弱。多语言语音识别需要为每个语系分别建立模型。

Whisper 押了三个赌注：

1. **用一切数据训练（Train on everything）。** 从互联网上抓取的、横跨 97 种语言的 680,000 小时弱标注音频。没有干净的学术语料库。没有音素标注（phoneme labels）。
2. **多任务单模型（Multi-task single model）。** 一个解码器通过任务 token（task tokens）在转写（transcription）、翻译（translation）、语音活动检测（voice activity detection）、语种识别（language ID）和时间戳标注（timestamping）上联合训练。
3. **标准编码器-解码器 Transformer（Standard encoder-decoder transformer）。** 编码器吃 log-mel 频谱图（log-mel spectrograms）。解码器自回归地生成文本 token。没有声码器（vocoder），没有 CTC，没有 HMM。

结果是：Whisper large-v3 在不同口音、噪声以及零干净标注数据的语言上都非常稳健。它在 2026 年是每个开源语音助手和大多数商业语音助手的默认语音前端。

（补充，既有概括保留）

Whisper 之前，最先进的自动语音识别（ASR）是 wav2vec 2.0 和 HuBERT 路线：先自监督学特征提取器，再微调一个输出头。质量高，但数据管线昂贵、换个领域就脆，多语言要按语系分别建模型。Whisper 押了三个赌注：一，**用一切数据训练**——从互联网抓的 68 万小时、覆盖 97 种语言的弱标注音频，不用干净学术语料、不用音素标注；二，**多任务单模型**——一个解码器联合学转写、翻译、语音活动检测、语种识别、时间戳，全靠任务 token 区分；三，**标准编码器-解码器 Transformer**——编码器吃 log-mel 谱，解码器自回归出文本，不要声码器、不要 CTC、不要 HMM。

三个赌注里最反直觉的是第一个。传统 ASR 的信仰是"数据质量决定一切"：音素级标注、安静录音棚、语言学家人工校对。Whisper 的发现（原课参考）是：互联网规模的弱标注（视频字幕、播客配文，带噪声、带错）在规模面前足够好——模型在 68 万小时里自己学会了过滤口音和噪声。这与 [第09课](<09：视觉Transformer——ViT与图像块.md>) ViT 的故事同构：砍掉手工先验（音素标注↔卷积归纳偏置），用规模换回来。结果（原课参考）：Whisper large-v3 对口音、噪声、以及零标注语言都很稳，是 2026 年开源语音助手和多数商业产品的默认语音前端。本课要回答的问题是：**这套架构为什么这么普通，却这么能打？** 答案不在结构里，在数据和对齐方式里。

（核对：原文 `docs/en.md` 无 `Learning Objectives` 小节，不另行虚构。）

## 二、核心概念与推导

原文此处配有架构示意图（`../assets/whisper.svg`，图注：Whisper 流水线：音频 → mel 谱 → 编码器 → 解码器 → 文本），本笔记未收录原图。

### 2.1 第 1 步：重采样与定窗（Step 1 — resample + window）

原文：音频统一到 16 kHz。裁剪/补零（clip/pad）到 30 秒。计算 log-mel 频谱图（log-mel spectrogram）：80 个 mel 频率格（mel bins）、10 ms 步进（stride）→ 约 3,000 帧 × 80 个特征。这就是 Whisper 看到的“输入图像”。

（补充公式）把一维波形切成固定窗长、固定步进的帧时，不越界的严格帧数公式为：

$$N_{\text{frames}} = \left\lfloor \frac{L - W}{H} \right\rfloor + 1$$

公式解读：$L$ 是总采样点数（30 秒 × 16,000 Hz = 480,000），$W$ 是单帧窗长（25 ms = 400 点），$H$ 是帧间步进（10 ms = 160 点）；$L - W$ 是最后一帧允许的最大起点位置，除以步进 $H$ 向下取整再加起点 0 本身，就得到 4.2 节 `frame_signal` 的精确输出帧数（1 秒得 98 帧，30 秒得 2,998 帧），与原文按 $L / H$ 估算的约 100 / 3,000 帧相差仅在尾部边界。

（补充公式）把物理频率 $f$（单位 Hz）映射到人耳感知的 mel 刻度，常用的经验变换为：

$$m(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right)$$

公式解读：输入 $f$ 是线性频率（Hz），输出 $m(f)$ 是 mel 值；低频时 $f/700$ 很小、对数近似线性（人耳对低频音高变化敏感），高频时对数把宽频带压扁（人耳对高频分辨率下降）。把 mel 轴等分为 80 格并在每帧能量上再取对数，就得到 Whisper 的 80 维 log-mel 特征。

### 2.2 第 2 步：卷积茎（Step 2 — convolutional stem）

原文：两层卷积核大小为 3、步长为 2（kernel 3 and stride 2）的一维卷积（Conv1D）层，将 3,000 帧缩减为 1,500 帧。在不增加太多参数的情况下将序列长度减半。

（核对：此处两层都取 stride 2 会得到 3,000 → 1,500 → 750 而非 1,500；真实 Whisper 的卷积茎是第一层 stride 1、第二层 stride 2，结果恰为 1,500，详见 0.5 与 2.7 的核对说明。）

### 2.3 第 3 步：编码器（Step 3 — encoder）

原文：一个 24 层（针对 large 模型）的 Transformer 编码器，作用在 1,500 个时间步上。采用正弦位置编码（sinusoidal positional encoding）、自注意力（self-attention）和 GELU FFN。输出 1,500 × 1,280 的隐藏状态（hidden states）。

（核对：原文在 Step 3 与 Step 4 写“24 层（针对 large）”，但下方 2.8 节原文尺寸表及真实 Whisper 架构中，24 层对应的是 Medium，Large / Large-v3 的层数为 32 层；具体参数以 2.8 节尺寸表为准。）

### 2.4 第 4 步：解码器（Step 4 — decoder）

原文：一个 24 层的 Transformer 解码器。它从 BPE 词表中自回归地生成 token——该词表是 GPT-2 词表的超集，并额外加入了若干音频专用的特殊 token。

### 2.5 第 5 步：任务 token（Step 5 — task tokens）

原文导语：解码器提示以控制 token 开头，告诉模型要做什么：

~~~
<|startoftranscript|>  <|en|>  <|transcribe|>  <|0.00|>
~~~

原文：或者：

~~~
<|startoftranscript|>  <|fr|>  <|translate|>   <|0.00|>
~~~

原文：模型就是按这套约定训练出来的。你通过前缀来控制任务。这相当于 2026 年的指令微调（instruction-tuning），只是应用在了语音领域。

（补充，既有内容保留）

解码器提示的两种典型开头（原课例子，原样转录）：

第一组：英语音频、转写成英语文字。第二组：法语音频、翻译成英语文字。模型训练时就见过这些约定，你靠前缀控制任务——原课称这是"指令微调的 2026 等价物，只是用在语音上"。（补充：与 [第07课](<07：GPT——因果语言建模.md>) 的差别在于，GPT 的"指令"是自然语言，Whisper 的指令是保留的特殊 token，更短且无歧义。）

为什么 4 个 token 就够（补充，拆开看每一格）：

| 位置 | token | 回答的问题 |
|------|-------|-----------|
| 1 | `<\|startoftranscript\|>` | "开始了"，同时充当解码序列的起始符 |
| 2 | `<\|en\|>` / `<\|fr\|>` | 音频是什么语言（97 选 1） |
| 3 | `<\|transcribe\|>` / `<\|translate\|>` | 原样转写还是译成英语 |
| 4 | `<\|0.00\|>` / `<\|notimestamps\|>` | 要不要带时间戳，从哪个时刻起 |

关键在于：这些组合在 68 万小时训练数据里出现过足够多次，模型把它们当成"任务的语法"学了下来——所以同一个解码器能身兼数职，而不会互相打架。

### 2.6 第 6 步：输出（Step 6 — output）

原文：采用宽度为 5 的束搜索（beam search，width 5），配合对数概率阈值（log-prob threshold）。当提示中不含 `<|notimestamps|>` token 时，模型每 0.02 秒音频预测一次时间戳。

（补充）对数概率阈值（log-prob threshold）是解码时的防幻觉护栏：如果整段生成 token 的平均对数概率低于阈值，说明模型“没听清却在硬编”，推理框架会触发温度回退（temperature fallback）重解或判定为静音。

### 2.7 流水线总览（补充，既有六步概括保留）

原课把 Whisper 的前向过程拆成六步，对应 0.3 的手算链：

1. **重采样+定窗**：音频统一到 16 kHz，裁剪/补零到 30 秒，算 log-mel 谱：80 个 mel 格、10 ms 步进 → 约 3,000 帧 × 80 特征。这就是"Whisper 看到的输入图"。
2. **卷积茎**：两层 kernel=3、stride=2 的 Conv1D，把 3,000 帧降到 1,500——序列减半，参数增加很少。（核对：两层都取 stride 2 会得到 750 而非 1,500；真实 Whisper 是第一层 stride 1、第二层 stride 2。原课结果 1,500 与真实模型一致，步长描述以其结果为准。）
3. **编码器**：24 层（large）Transformer 编码器处理 1,500 个时间步，正弦位置编码 + 自注意力 + GELU FFN，输出 1,500 × 1,280 的隐藏状态。结构与 [第05课](<05：完整Transformer——编码器与解码器.md>) 的编码器一致，只是序列更长、没有 [CLS]。
4. **解码器**：24 层 Transformer 解码器，从 BPE 词表（GPT-2 词表的超集，外加几个音频专用特殊 token）里自回归地生成文本 token。交叉注意力每次都看编码器全部 1,500 个隐藏状态——这是"边听边写"的连接点。
5. **任务 token**：解码器提示以控制 token 开头，告诉模型做什么（下详）。
6. **输出**：beam 宽度 5 的束搜索加对数概率阈值；没有 `<|notimestamps|>` token 时，每 0.02 秒预测一次时间戳。

（补充）把六步分成两半记：第 1—3 步是"把声音变成编码器能吃的序列"，全是第09课见过的把戏（非文本数据 → 二维图 → token 序列）；第 4—6 步是"按指令写文字"，全是第07—08课见过的把戏（自回归解码器+提示控制）。Whisper 的"新"，从头到尾只有数据和对齐方式。

### 2.8 模型家族尺寸表（Whisper sizes）

原文表格中译：

| 模型 | 参数量 | 层数 | d_model | 头数 | 显存（fp16） |
|------|--------|------|---------|------|--------------|
| Tiny | 39M | 4 | 384 | 6 | ~1 GB |
| Base | 74M | 6 | 512 | 8 | ~1 GB |
| Small | 244M | 12 | 768 | 12 | ~2 GB |
| Medium | 769M | 24 | 1024 | 16 | ~5 GB |
| Large | 1550M | 32 | 1280 | 20 | ~10 GB |
| Large-v3 | 1550M | 32 | 1280 | 20 | ~10 GB |
| Large-v3-turbo | 809M | 32 | 1280 | 20 | ~6 GB（4 层解码器） |

原文：Large-v3-turbo（2024）将解码器从 32 层削减到 4 层。解码速度提升 8 倍，而词错误率（WER）回退不到 1 个百分点。正是这项解码速度的释放，使 Whisper-turbo 成为 2026 年实时语音智能体（real-time voice agents）的默认选择。

（补充，既有内容保留）

表内数字均为原课参考。注意 turbo 的行：参数量 809M、层数 32——因为它的**解码器只有 4 层**（原课表格备注），编码器仍是 large-v3 的 32 层。2024 年的 turbo 把解码器从 32 层砍到 4 层，解码快 8 倍，词错误率回退不到 1 个点（原课参考）——这个解码速度的解锁正是它在 2026 年成为实时语音助手默认选择的原因。（补充：解码是逐 token 的串行过程，砍解码器层数直接砍每步延迟；编码器只需对 30 秒窗跑一遍，且可以被 KV 缓存复用，见 [第12课](<12：KV缓存与Flash Attention——推理优化.md>)。）

### 2.9 Whisper 不做的事（What Whisper does not do）

原文逐条翻译：

- 不做说话人分离（diarization，即谁在说话）。需要配合 pyannote 来完成。
- 原生不支持实时流式（real-time streaming）——30 秒窗口是固定的。现代封装（`faster-whisper`、`WhisperX`）通过 VAD ＋ 重叠（overlap）外挂了流式能力。
- 若无外部切块，不支持超过 30 秒的长程上下文。在实践中效果依然不错，因为人类语音转写很少需要长程上下文。

（补充，既有内容保留）

- **不做说话人分离**（谁在说）：要配 pyannote。
- **不原生支持实时流式**：30 秒窗口是固定的。现代封装（faster-whisper、WhisperX）用 VAD+重叠分块外挂了流式。
- **超过 30 秒没有长程上下文**：要外部切块。原课说实践上问题不大——人类语音的转写很少需要超长程上下文。

（补充）把这三条放在一起读，能看到一个共同根源：Whisper 的训练单位是"30 秒窗+窗内文本"。说话人信息、跨窗上下文、逐样本递进都不在这个目标函数里，所以都不是模型的能力——要么外挂工具补，要么接受边界。选型时先问"我的任务能不能塞进 30 秒窗"，答案决定后面全部工程。

### 2.10 2026 年的任务格局（2026 landscape）

原文表格中译：

| 任务 | 模型 | 备注 |
|------|------|------|
| 英语 ASR | Whisper-turbo、Moonshine | Moonshine 在边缘端快 4 倍 |
| 多语言 ASR | Whisper-large-v3 | 97 种语言 |
| 流式 ASR | faster-whisper + VAD | 可达 150 ms 延迟目标 |
| TTS | Piper、XTTS-v2、Kokoro | 编码器-解码器模式，但形状同 Whisper |
| 音频+语言 | AudioLM、SeamlessM4T | 文本 token 与音频 token 同处一个 Transformer |

原文此处配有注册插图 `n5-mel-decode`（演示从音频到 mel 频谱、再经编码器-解码器解码成文本的完整流程；本笔记未收录原图）。

（补充）读表方法：注意每个"替代品"赢的维度都不同——Moonshine 赢在边缘端速度，faster-whisper 赢在工程化延迟，pyannote 赢在 Whisper 没有的能力。没有任何一行是"全面替代 Whisper"，所以选型题永远是"你的约束落在哪一行"。TTS 一行还提示一个有趣的事实：文字转语音（Piper 等）与语音转文字（Whisper）是同一副编码器-解码器骨架的两个方向。

### 2.11 把 0.3 的数字串回架构（补充）

480,000 个采样点 →（400/160 分帧）→ 3,000 帧 × 80 mel 格 →（两层 stride-2 卷积茎）→ 1,500 token × 1,280 维 →（24 层编码器）→ 1,500 个隐藏状态；解码器每步生成一个文本 token，提示以 `<|startoftranscript|> <|en|> <|transcribe|> <|0.00|>` 开头。0.02 秒的时间戳粒度 × 1,500 = 30 秒，正好铺满整个窗口。每个数字都能在 2.1—2.6 的六步（总览见 2.7）里找到落点。

## 三、操作前准备

Build It 部分只用 Python 标准库（math、random），无需第三方依赖——原课的简化版分帧不要求 librosa。Use It 部分需要 OpenAI 官方包或 faster-whisper：

~~~bash
python -m pip install openai-whisper        # 官方参考实现
python -m pip install faster-whisper        # 生产推荐封装
~~~

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供按需执行，本次没有替你安装或下载模型（模型权重在首次调用时才下载，体积从 Tiny 的约 39M 到 large-v3 的约 1.5B 参数不等）。（补充）两个包不必都装：学原理、跑对照选官方包；做任何实际转写任务直接选 faster-whisper——int8 量化、CTranslate2 后端、VAD 集成都是现成的。Medium 练习的完整 mel 实现另需 `numpy`（FFT）与 `librosa`（对照），也按需安装。

## 四、Build It：原课分步代码与中文讲解

原文导语：参见 `code/main.py`。我们不去训练 Whisper——我们构建的是 log-mel 频谱图流水线 ＋ 任务 token 提示格式化器。这些才是你在生产环境中真正会动手碰的部分。

（核对）本课为 **Learn 型**：原课 Build It 只展示了两个代码块（`frame_signal` 与 `whisper_prompt`），第 1、3 步为文字描述，未随页展示完整 `main.py`。本节如实转录这两个代码块并讲解，文字步骤用中文转述，不虚构代码。

### 4.1 第 1 步：合成音频（文字步骤）

原文：生成一个 1 秒、440 Hz 的正弦波，以 16 kHz 采样。共 16,000 个采样点。

（补充，既有内容保留）

生成 1 秒、440 Hz 的正弦波，16 kHz 采样，共 16,000 个采样点。440 Hz 是标准音 A4——每秒 440 个完整振动周期，16,000 个采样点里约有 440 个周期。（补充：为什么用正弦波？它是纯音，mel 谱上会在对应的频率格亮起一条横线，是检查特征提取管线的"已知答案"信号——你若做 Medium 练习实现完整 FFT 版 mel 谱，应该能在 440 Hz 附近看到能量集中，这是天然的验收标准。）

### 4.2 第 2 步：简化版 log-mel 谱（原课代码，原样转录）

原文导语：完整的 mel 频谱图需要 FFT。我们做一个简化的“分帧 ＋ 逐帧能量”版本，在不要求 `librosa` 的前提下展示整条流水线：

完整的 mel 频谱需要 FFT。原课做一个简化的"分帧+逐帧能量"版本，展示流水线而不依赖 librosa：

~~~python
# 本块中文说明：把一维采样序列切成重叠的帧，帧长 25ms（400 样本）、步进 10ms（160 样本）。
def frame_signal(x, frame_size=400, hop=160):
    frames = []
    for start in range(0, len(x) - frame_size + 1, hop):
        frames.append(x[start:start + frame_size])
    return frames
~~~

原文：帧长 = 25 ms，步进 = 10 ms。与 Whisper 的加窗参数一致。出于教学目的，用逐帧能量代替 mel 频率格。

（补充，既有内容保留）

逐行看：`range(0, len(x) - frame_size + 1, hop)` 枚举所有不越界的帧起点——0、160、320……；每帧切出连续的 400 个采样点。原课说明：帧=25 ms、步进=10 ms，与 Whisper 的窗口参数一致；逐帧能量在教学中代替 80 个 mel 频格（核对：真实 Whisper 用 FFT 把每帧分解到 80 个频带，本函数只保留"分帧"这一步，是教学简化，不是可用的特征提取器）。

0.3 节的手算可以直接验证：1 秒（16,000 样本）→ floor((16,000−400)/160)+1 = 98 帧；30 秒（480,000 样本）→ 2,998 帧，约等于原课口径的 3,000。

### 4.3 第 3 步：补齐到 30 秒（文字步骤）

原文：Whisper 总是处理 30 秒的音频块。将频谱图补零（pad）或裁剪（clip）到 3,000 帧。

（补充，既有内容保留）

Whisper 永远按 30 秒块处理：把频谱补零（或裁剪）到 3,000 帧。短音频不会报错，只是后半段全是用零填充的帧。

### 4.4 第 4 步：构造提示 token（原课代码，原样转录）

~~~python
# 本块中文说明：拼出 Whisper 解码器开头的任务控制前缀。
def whisper_prompt(lang="en", task="transcribe", timestamps=True):
    tokens = ["<|startoftranscript|>", f"<|{lang}|>", f"<|{task}|>"]
    if not timestamps:
        tokens.append("<|notimestamps|>")
    return tokens
~~~

原文：这就是整个任务控制面。一个 4 token 的前缀。

（补充，既有内容保留）

原课的原话：这就是任务控制的全部表面——一个 4 token 的前缀。（补充：默认参数对应"英语转写带时间戳"；法语翻译就是 `whisper_prompt(lang="fr", task="translate")`，与 2.5 节的第二组例子一致。）

## 五、把代码运行起来：补充入口与检查

（补充）按 4.2 + 4.4 的两个函数即可在本机跑最小检查。以下是本机实际执行过的验证（纯标准库，不下载模型）：

~~~python
# 本块中文说明：（补充）分帧数量检查——0.3 节手算的落地。
def frame_signal(x, frame_size=400, hop=160):
    frames = []
    for start in range(0, len(x) - frame_size + 1, hop):
        frames.append(x[start:start + frame_size])
    return frames

one_sec = [0.0] * 16000        # 1 秒静音（16 kHz 采样）
thirty_sec = [0.0] * 480000    # 30 秒静音
# 手算预期：1 秒 → 98 帧；30 秒 → 2998 帧（严格切片口径，原课说 ~100 / ~3000）。
assert len(frame_signal(one_sec)) == 98
assert len(frame_signal(thirty_sec)) == 2998
# 每 10ms 一个起点的口径：16000/160 = 100，480000/160 = 3000。
assert 16000 // 160 == 100 and 480000 // 160 == 3000
~~~

（补充）补充检查方法：给 `frame_signal` 喂 0 到 999 的整数序列、frame_size=100、hop=50，手算预期 `len(frames) == 19` 且 `frames[1]` 从 50 开始——验证"起点枚举不越界"的边界行为。`whisper_prompt` 则检查三种组合的 token 数（3 或 4）。（补充）三个组合的手算预期：`whisper_prompt()` → 3 个 token（默认英语转写带时间戳）；`whisper_prompt(timestamps=False)` → 4 个（多了 `<|notimestamps|>`）；`whisper_prompt(lang="fr", task="translate")` → 3 个。`frame_signal` 的 19 帧来自 floor((1,000−100)/50)+1 = 19。

## 六、Use It：使用现成工具

原课给出两段用法（原样转录）。官方参考实现：

~~~python
# 本块中文说明：官方 whisper 包的最小转写。
import whisper
model = whisper.load_model("large-v3-turbo")
result = model.transcribe("meeting.wav", language="en", task="transcribe")
print(result["text"])
print(result["segments"][0]["start"], result["segments"][0]["end"])
~~~

更快、与 OpenAI 兼容的 faster-whisper：

~~~python
# 本块中文说明：faster-whisper 的 int8 量化推理，带 VAD 过滤。
from faster_whisper import WhisperModel
model = WhisperModel("large-v3-turbo", compute_type="int8_float16")
segments, info = model.transcribe("meeting.wav", vad_filter=True)
for s in segments:
    print(f"{s.start:.2f} - {s.end:.2f}: {s.text}")
~~~

（补充）`compute_type="int8_float16"` 表示权重量化为 8 位整数存储、计算与激活使用 16 位浮点（混合精度），可在几乎不损精度的前提下大幅压缩显存并提速；底层引擎 CTranslate2 是专为 Transformer 推理优化的 C++ 运行时。

（补充）读这两段代码时注意三个对应：`language=` 和 `task=` 参数最终会被拼成 2.5 节那 4 个 token 的前缀——你在使用 4.4 的 `whisper_prompt` 所做的事的现成版；`vad_filter=True` 就是先跑 VAD 切静音，直接对应第七节的降本手段；`segments` 里的 `start/end` 是 0.02 秒粒度时间戳的聚合成句版本。两段代码做同一件事，差别是后者用 CTranslate2 重实现、int8 量化，比官方参考实现快约 4 倍（原课参考）。

原文选型建议逐条翻译：

**2026 年何时选择 Whisper：**

- 用单个模型处理多语言 ASR。
- 对嘈杂、多样化的音频做稳健转写。
- 研究或原型阶段的 ASR——最快的起步选择。

**何时选择其他方案：**

- 边缘端超低延迟流式识别——同等质量下 Moonshine 胜过 Whisper。
- 需要 <200 ms 延迟的实时对话 AI——使用专用流式 ASR。
- 说话人分离（speaker diarization）——Whisper 不具备此功能，需外挂 pyannote。

（补充，既有概括保留）

原课给的 2026 选型建议——**选 Whisper**：多语言 ASR 只想维护一个模型；嘈杂、多样音频的稳健转写；研究/原型最快起点。**选别的**：边缘端超低延迟流式（Moonshine 同质量下更快）；实时对话 AI 要 <200 ms（专用流式 ASR）；说话人分离（Whisper 不做，外挂 pyannote）。

## 七、失败模式、原文边界与工程注意

1. **30 秒窗口是硬边界**：长音频必须外部切块；有长程依赖的转写（跨段指代、术语）会在切块处断掉。faster-whisper/WhisperX 的 VAD+重叠方案是补丁，不是架构能力。
2. **没有说话人分离**：多人对话场景直接转写会混在一起；先过 pyannote 再对每段跑 Whisper 是标准组合（原课建议）。
3. **简化分帧不是 mel 谱**（核对边界）：4.2 的 `frame_signal` 只展示"切窗"这一步，逐帧能量只是教学的替身；真实输入必须走 FFT+mel 滤波器组，Medium 练习就是让你补这一块。
4. **任务 token 拼错不报错**（补充）：`whisper_prompt(lang="english")` 这类写法不在 97 个语言 token 里，行为未定义——错误前缀只会让输出变差，不会有显式报错，排查时要先检查前缀。
5. **流式延迟不是 Whisper 的原生能力**（原课边界）：150 ms 目标靠的是 faster-whisper + VAD 的工程封装；直接循环调用官方 `transcribe` 达不到。
6. **词表是 GPT-2 超集**（补充）：意味着解码侧的文本处理（分词、特殊 token）与 GPT-2 工具链兼容，但也继承其多语言分词粒度不均的问题。
7. **turbo 的取舍**（原课参考）：<1 个 WER 点的回退换 8× 解码加速，对实时场景几乎总是划算；对离线高精度场景，large-v3 完整解码器仍是首选。
8. **时间戳粒度 0.02 秒**（补充）：需要更细对齐（如字幕逐字）时要用专门的对齐工具，Whisper 原生粒度到此为止。
9. **mel 谱是"有损照片"**（补充）：相位信息在取能量时就丢了——Whisper 永远无法从输出恢复原始波形，它只做"听写"，不做"录音"。这也是 TTS 需要另一套模型（2.10 表）的原因之一。
10. **编码器 1,500 token 的推理成本不可忽略**（补充，接 [第12课](<12：KV缓存与Flash Attention——推理优化.md>)）：每 30 秒窗的编码器前向是 1,500 个 token 的自注意力，长音频分块处理时这是主要算力开销之一；好在编码器输出在同一窗内可复用，真正逐 token 增长的是解码器一侧。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节翻译：参见 `outputs/skill-asr-configurator.md`。该技能文档为新的语音应用挑选 ASR 模型、解码参数以及预处理流水线。

原课 Ship It 产出 `outputs/skill-asr-configurator.md`（一个"给新语音应用选 ASR 模型、解码参数与预处理流水线"的技能文档）。改写成中文自查模板，直接保存在本篇，不另建输出文件：

~~~markdown
检查 ASR 选型：说明音频语言数量与是否需要翻译（多语言→Whisper，仅英语边缘端→Moonshine/小模型）；说明延迟目标（离线/近实时/<200ms 流式）并指出流式靠 VAD+分块封装而非原生能力；是否需要说话人分离（需要则加 pyannote）；预处理是否包含 16kHz 重采样与 VAD；解码参数（beam 宽度、温度回退、时间戳开关）是否说明依据；所有未实测的 WER/速度数字标为参考。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **原课 Easy**：运行 `code/main.py`，确认 1 秒、16 kHz、10 ms 步进的信号约 100 帧，30 秒约 3,000 帧。验收标准：能报出严格切片口径的 98 与 2,998，并解释与 100/3,000 的差异来自尾部边界处理（本篇第五节的断言已实际执行覆盖此题）。
2. **原课 Medium**：用 `numpy.fft` 实现完整的 log-mel 频谱，验证 80 个 mel 格与 `librosa.feature.melspectrogram(n_mels=80)` 在数值误差内一致。验收标准：给出两者输出形状一致（帧数 × 80）且逐格误差小于你声明的阈值，并指出差异来源（mel 滤波器组实现、对数底数）。
3. **原课 Hard**：实现流式推理：音频切成 10 秒窗、2 秒重叠，逐窗跑 Whisper 后合并转写，在 5 分钟播客样本上与单次整段推理比词错误率。验收标准：报告两种方式各自的 WER 与耗时（自己实测），并解释重叠区去重的策略（如按时间戳中点切分）。

（补充）做 Hard 题时的一个已知坑：重叠区同一个词会被两个窗口各转写一次，直接拼接会出现重复词——先按时间戳丢弃重叠区的一半再拼，WER 才有意义。这正好复现了第七节"30 秒窗是硬边界"的工程后果。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|------|-----------|---------|
| Mel 频谱图（Mel spectrogram） | “音频图像” | 二维表示：一轴是频率格，另一轴是时间帧；每个格子记录对数尺度的能量。 |
| Log-mel | “Whisper 看到的东西” | 取过对数的 mel 频谱图；近似人类对响度的感知。 |
| 帧（Frame） | “一个时间切片” | 一个 25 ms 的采样点窗口，按 10 ms 步进彼此重叠。 |
| 任务 token（Task token） | “语音的提示前缀” | 解码器提示中像 `<\|transcribe\|>` / `<\|translate\|>` 这样的特殊 token。 |
| 语音活动检测（Voice activity detection，VAD） | “找出说话的部分” | 在 ASR 之前切掉静音的门控模块，可大幅降低开销。 |
| CTC | “连接主义时间分类” | 经典 ASR 用于免对齐训练的损失函数；Whisper **不**使用它。 |
| Whisper-turbo | “小解码器、完整编码器” | large-v3 的编码器配上 4 层解码器；解码速度提升 8 倍。 |
| Faster-whisper | “生产级封装” | 基于 CTranslate2 的重实现，支持 int8 量化，比 OpenAI 参考实现快 4 倍。 |

（补充，既有扩展术语整理保留）

mel 频谱：时间×频率的能量图，音频的"图像"表示；log-mel：取对数的 mel 谱，Whisper 的实际输入；帧：25 ms 窗口，10 ms 步进；卷积茎：编码器前的两层 stride-2 Conv1D，序列 3,000→1,500；任务 token：解码器开头的控制前缀（语种+任务+时间戳开关）；BPE：子词词表，Whisper 的是 GPT-2 超集；束搜索：每步保留 5 个候选的解码；VAD：切掉静音的预处理；CTC：老式 ASR 损失，Whisper 不用；弱标注：互联网字幕级质量的训练数据；说话人分离：标注谁在说，需外挂；WER：转写词错误率；turbo：4 层解码器的 large-v3 变体。

完成检查：

- 能手算 30 秒音频 → 480,000 采样 → 3,000 帧 → 1,500 token 这条链。
- 能说清 98 与 100、2,998 与 3,000 两组数的差异来源。
- 能写出"法语音频翻成英语"的正确任务 token 前缀。
- 能解释 Whisper 为什么不用 CTC、不做流式、不做说话人分离，以及各自的补法。
- 能说出 turbo 砍掉的是解码器还是编码器，以及为什么砍它最划算。
- 能解释"弱标注 + 大规模"为什么能赢"精标 + 小规模"，以及这个结论与第09课 ViT 的哪个教训同构。
- 能把 80 个 mel 格、1,280 维、0.02 秒这三个数各自挂到流水线的哪一步上。

## 十一、验证范围与来源许可

原课 Build It 共 4 个步骤，其中 `frame_signal` 与 `whisper_prompt` 两个代码块逐字转录嵌入本篇（仅按本篇格式添加中文说明，未改逻辑）；第 1、3 步为课程页文字描述，本篇如实转述。Use It 的 whisper / faster_whisper 代码原样保留。本课为 Learn 型，课程页未展示训练或运行输出，本篇未虚构任何"原课参考"数值（模型表、8× 加速、<1 WER 点回退、68 万小时、97 语言、faster-whisper 4× 等均为原课参考）。另：本篇在 2.2/2.7/0.5 处显式标注了原课"两层 stride-2 卷积把 3,000 帧降到 1,500"的自相矛盾（按真实 Whisper 应为 stride 1+2），以原课结果数字 1,500 为准。

本机验证记录（2026-11-06，纯标准库脚本，不构成性能实验）：

- 抓取课程页成功，以原文为准整理。
- 第五节标注"手算预期"的断言（98 帧、2,998 帧、100、3,000）已实际执行通过；0.3 节全部算例与之互证。
- 已转录的原课两个函数通过语法检查。
- 未做：下载 Whisper 模型、真实音频转写、FFT/mel 实现、WER 测量。

2026-12-27 重写记录：按「原文完整翻译＋公式解读＋相关概念补充，只多不少」规范重写本篇。补齐的原文内容：篇首一句话导语与元信息（含核对 `code/` 仅 Python `main.py`）、一节 The Problem 逐句翻译（并核对原文无 Learning Objectives）、二节按原文顺序拆为 2.1—2.6（Step 1—6 逐句翻译）＋2.8 Whisper sizes 原文段＋2.9 What Whisper does not do 逐条翻译＋2.10 2026 landscape 表及 `whisper.svg` 与 `n5-mel-decode` 插图文字提及、四节 Build It 导语与 Step 1—4 原文说明逐句翻译、六节 Use It 2026 选型建议两张列表逐条翻译、八节 Ship It 产出说明逐句翻译、十节原课 Key Terms 三列表（8 项完整中译）、十一节 Further Reading 全部 8 条中译与链接；另在 0.2/正文补充音素、声码器、HMM、FFT、对数概率阈值、`int8_float16`/CTranslate2 等概念解释。图：原文无 mermaid 图，已在二节首与 2.10 处以文字提及原文 `../assets/whisper.svg` 与 `n5-mel-decode` 插图。公式：原文无独立公式，在 2.1 补充 2 条独立公式（严格分帧数公式与 mel 刻度变换公式）并各附“公式解读：”。小节重排：原 2.1—2.6 重编为 2.1—2.11（原 2.1 六步总览移至 2.7、原 2.2—2.6 依次顺延为 2.5/2.8/2.9/2.10/2.11），并同步更新 2.11、4.4、六节、七节第 9 条、十一节全部 5 处交叉引用。勘误 3 处：① 修复 0.3 节 `[第09课](<09：视觉Transformer——ViT与图像块.md)` 缺失右尖括号 `>` 的损坏链接；② 在 0.3 第 2 条后以核对注指出原笔记 `16,000/ms` 单位笔误（应为 `16,000/s` 即 `16/ms`）；③ 在 2.3 后以核对注指出原文 Step 3/4 写“24 层（large）”与 2.8 尺寸表（Medium 24 层、Large 32 层）的差异。全部 11 个既有代码块零改动，既有补充零删减；本次未运行代码，历史验证记录（2026-11-06）原样保留。

原文 Further Reading 部分的中译：

- [Radford et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)——Whisper 原始论文。
- [OpenAI Whisper repo](https://github.com/openai/whisper)——参考代码与模型权重。读 `whisper/model.py` 可用约 400 行从头到尾看清 Conv1D 卷积茎 ＋ 编码器 ＋ 解码器。
- [OpenAI Whisper — `whisper/decoding.py`](https://github.com/openai/whisper/blob/main/whisper/decoding.py)——第 5—6 步所述的束搜索 ＋ 任务 token 逻辑就在这里；约 500 行，完整可读。
- [Baevski et al. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477)——前代代表作，在某些场景下仍是最先进（SOTA）的特征提取器。
- [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)——生产级封装，比参考实现快 4 倍。
- [Jia et al. (2024). Moonshine: Speech Recognition for Live Transcription and Voice Commands](https://arxiv.org/abs/2410.15608)——2024 年面向边缘设备的 ASR，结构类似 Whisper 但更小。
- [HuggingFace blog — "Fine-Tune Whisper For Multilingual ASR with 🤗 Transformers"](https://huggingface.co/blog/fine-tune-whisper)——经典微调教程，包含 mel 频谱预处理器与 token-时间戳处理。
- [HuggingFace `modeling_whisper.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/modeling_whisper.py)——完整实现（编码器、解码器、交叉注意力、生成），与本课的架构图一一对应。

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
