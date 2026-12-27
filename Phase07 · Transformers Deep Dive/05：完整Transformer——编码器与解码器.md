# 05：完整Transformer——编码器与解码器

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases%2F07-transformers-deep-dive%2F05-full-transformer) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/07-transformers-deep-dive/05-full-transformer/docs/en.md)。原题：The Full Transformer — Encoder + Decoder。原文一句话导语：“注意力是主角。其他一切——残差连接、归一化、前馈网络、交叉注意力——都是让你能把它堆深的脚手架。”原文元信息：类型 Build；语言 Python（仓库 `code/` 另有 Julia 实现 `main.jl`）；前置 Phase 7 第 02 课（自注意力）、第 03 课（多头注意力）、第 04 课（位置编码）；时长约 75 分钟。

## 零、初学者先读：把零件组装成整栋楼

> 2026-11-06 整理的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。前几课（[第02课](<02：从零实现自注意力——Q、K、V与缩放点积.md>)、[第03课](<03：多头注意力——并行的视角子空间.md>)、[第04课](<04：位置编码——正弦、RoPE与ALiBi.md>)）已经造好了零件，本课讲怎么把零件组装成一栋能盖很高的楼；后面三课分别是这座楼的两种“减配版”和“完整版”。

### 0.1 先理解这一课在做什么

单层的自注意力再精巧，也只是一个“特征提取器”，不是一个模型——一次矩阵乘法撑不起语言所需的容量，你需要**深度**（很多层堆起来）。但层数一深，训练就会崩：梯度消失、数值爆炸、学不动。2017 年的 Vaswani 论文给出的答案是六个设计决策，把一层注意力变成一个可以无限堆叠的“块”（block）。此后所有 Transformer——编码器型的 BERT、解码器型的 GPT、编码器-解码器型的 T5——都继承这同一副骨架。到 2026 年，块内的零件被翻新过（RMSNorm、SwiGLU、pre-norm、RoPE），但骨架一模一样。本课就是讲这副骨架。

### 0.2 本课术语先翻成白话

- 块（block）=一层 Transformer：归一化 + 注意力 + 归一化 + 前馈网络，外面包着残差连接
- 编码器（encoder）=双向看输入的堆叠块：任何位置能看到所有位置，用来“理解”
- 解码器（decoder）=单向看输入的堆叠块：每个位置只能看到自己和更早的位置，用来“生成”
- 残差连接（residual connection）=`x + 子层(x)`：给信息留一条“高速公路”，没有它约 6 层以上梯度就消失
- 层归一化（LayerNorm）=每个向量自己减均值、除标准差，把数值稳定住
- RMSNorm=LayerNorm 的简化版：不减均值，只除均方根，少一次减法
- 前馈网络（feed-forward network, FFN）=作用在每个位置各自身上的两层 MLP：`W2 · 激活(W1 · x)`
- 扩展率（expansion ratio）=FFN 中间层比 d_model 宽几倍，经典 4 倍，SwiGLU 时代约 2.6 倍
- 交叉注意力（cross-attention）=Q 来自解码器、K/V 来自编码器输出的注意力——编码器信息进入解码器的唯一通道
- pre-norm / post-norm=归一化放在子层之前（`x + 子层(LN(x))`）还是之后（`LN(x + 子层(x))`）；2026 年默认 pre-norm
- SwiGLU=现代 FFN 激活：`Swish(W1x) ⊙ W3x` 再乘 W2，用三个矩阵
- GQA（grouped-query attention）=多组查询共享一组 K/V 的注意力省钱变体（本课只在选型表里出现名字）
- MLA（Multi-Head Latent Attention，多头潜在注意力）=把 K/V 投影到低维潜在向量再还原的注意力变体，用于大幅压缩推理时的 KV 缓存（补充，本课仅在选型表出现名字）
- 困惑度（perplexity，ppl）=语言模型对测试文本预测不确定性的指标，越低代表语言建模质量越好（补充）
- 学习率预热（warmup）=训练最初若干步把学习率从接近 0 逐步升到目标值，用来防止深层网络初始梯度爆炸（补充）

### 0.3 用小数字走一遍

设一个玩具配置：3 个 token 的句子、d_model=4、2 个头（每头 d_k=2）、FFN 中间维度 8（扩展率 r=2）、词表大小 10。看一个向量如何流过**一层编码器**：

| 步骤 | 变换 | 形状变化 | 参数（本例大小） |
|---|---|---|---|
| 1 词嵌入查表 | token ID → 向量 | (3,) → (3,4) | emb: (10,4)，40 个 |
| 2 加位置编码 | x + pos | (3,4) | 0（正弦无参数） |
| 3 pre-norm | LN(x) | (3,4) | 本课简化版 0 |
| 4 Q/K/V 投影 | x·W_Q 等 | (3,4) → 三个 (3,4) | W_Q、W_K、W_V 各 (4,4)，共 48 |
| 5 拆 2 头 | (3,4) → 2 × (3,2) | 每头 d_k=2 | 0 |
| 6 注意力打分 | Q·Kᵀ | 每头 (3,3) | 0 |
| 7 softmax+加权 | A·V | 每头 (3,2) | 0 |
| 8 拼回+输出投影 | concat → ·W_O | (3,4) | W_O: (4,4)，16 |
| 9 残差 | x + attn(x) | (3,4) | 0 |
| 10 FFN（SwiGLU） | Swish(xW1)⊙xW3 → ·W2 | (3,4)→(3,8)→(3,4) | W1、W3 各 (4,8)，W2 (8,4)，共 96 |
| 11 残差 | x + ffn(x) | (3,4) | 0 |

参数量核对（这是本课公式在玩具尺度上的自洽检查）：注意力部分 4·d² = 4×16 = 64（即 48+16）；FFN（SwiGLU）3·d·(r·d) = 3×4×8 = 96；归一化忽略不计。一个块共 160 个参数，与公式 4d²+3rd² 一致。2 层编码器 + 2 层解码器 = 4 块 ≈ 640 个参数（不算嵌入表）——所以别被“175B 参数”吓到，它只是同一块重复堆了几百次。

再手算两个块内零件。**LayerNorm**：取向量 [1,2,3,4]，均值 2.5，方差 (2.25+0.25+0.25+2.25)/4 = 1.25，标准差 ≈1.118，输出 ≈ [-1.342, -0.447, 0.447, 1.342]。**RMSNorm**：均方根 = √((1+4+9+16)/4) = √7.5 ≈ 2.739，输出 ≈ [0.365, 0.730, 1.096, 1.461]——注意它不做减均值，所以中心偏了但形状（相对大小关系）没变。**残差**：若 x=[1,0,0,0]、注意力输出 [0,1,0,0]，则相加得 [1,1,0,0]——原来那个 1 永远在，子层只往里“添东西”。

**嵌入、编码、解码：三个名字到底指什么。** “编码器把 token 变成向量”只对了一小半：把字变成向量的是**嵌入层（embedding）**——一次查表，不带任何语境，同一个词走到哪都一样；编码器＝查表之后那一整摞块，把“这个字自己是什么意思”加工成“这个字在这句话里是什么意思”。解码器也不是“把向量变回词”的机器，它同样是一摞块（掩码自注意力＋FFN），输入是自己的“已写部分”、输出还是向量；真正把 d 维变成词表打分的是**输出头（线性投影层）**，它贴在解码器后面、不在块里。全课的形状主线：编码器 N 进 N 出（(N,d)→(N,d)），解码器 M 进 M 出（(M,d)→(M,d)），唯一一次形状变化发生在最后的输出头（(M,d)→(M,词表)）。

**玩具翻译机：一台完整模型、两类输入输出（本机复核）。** 把“小白 追 球”译成玩具英语 “dog chase ball”。设 d=3，三个维度＝[狗味, 动作味, 圆物味]；编码器输出（玩具设定，内部就是第02课那套注意力）＝小白 [3,0,0]、追 [0,3,0]、球 [0,0,3]。目标词表 5 词：START [0,0,0]、dog [3,0,0]、chase [0,3,0]、ball [0,0,3]（翻译对共享同一个语义向量）、END [1.8,1.8,1.8]（平均脸）。交叉注意力权重当作已学会的对齐（玩具设定：第 t 步 90% 看第 t 个源词、各 5% 瞟前后）：

- 第 1 步：输入 [START]；90% 看小白 ⇒ h₁＝0.9×[3,0,0]＋0.05×[0,3,0]＋0.05×[0,0,3]＝[2.7, 0.15, 0.15]；输出头打分（状态·词嵌入）：dog 得 8.1、END 得 5.4、chase 与 ball 各 0.45 ⇒ softmax 后 P(dog)≈0.936，蹦出 dog；
- 第 2 步：输入 [START, dog]；90% 看追 ⇒ h₂＝[0.15, 2.7, 0.15] ⇒ P(chase)≈0.936；
- 第 3 步：输入 [START, dog, chase]；90% 看球 ⇒ h₃＝[0.15, 0.15, 2.7] ⇒ P(ball)≈0.936；
- 第 4 步：输入 [START, dog, chase, ball]；三个都译完了、注意力摊平 [1/3, 1/3, 1/3] ⇒ h₄＝[1, 1, 1]，这个“平均脸”状态恰好匹配 END 的嵌入 ⇒ P(END)≈0.783，停机。

读法：编码器三词进、三向量出（N 进 N 出，形状不变、内容全换新）；解码器每步输入“自己已写出的部分”（一步步变长），经交叉注意力看编码器输出，输出头给出词表打分（全模型唯一变形状的地方），选一个词拼回输入继续循环。“理解”从交叉注意力进解码器，不从输入端进。

**交叉注意力：源文进解码器的唯一通道（本机复核）。** 上面翻译机的“对齐”是手工设定的（第 t 步 90% 看第 t 个源词），真正的机关是交叉注意力：公式与第02课的自注意力完全相同——打分 Q·K → 除 √d_k → softmax → 加权求和 V——只是三路输入各司其职：**Q 来自解码器（我正在写的状态），K/V 来自编码器输出（源文的理解）**。接着第 2 步演：编码器输出（K＝V）＝小白 [3,0,0]、追 [0,3,0]、球 [0,0,3]；解码器已写出 [START, dog]，此刻隐状态 Q＝[0,3,0]（玩具设定：它知道“下一个该要动作词”）：

- **打分**：Q·K＝[0, 9, 0]——追碰出 0×0＋3×3＋0×0＝9，另两个都是 0。**Q 和谁的 K 像，分数就高**；
- **缩放**（÷√3≈1.732）：[0, 5.196, 0]；
- **softmax**（e^5.196≈180.6）：**[0.0055, 0.989, 0.0055]**——约 99% 的注意力压在“追”上（Q 想找动作，追的 K 恰好是纯动作味）；
- **加权求和 V**：0.989×[0,3,0]＋0.0055×[3,0,0]＋0.0055×[0,0,3] ≈ **[0.016, 2.967, 0.016]**——追的意思几乎原封不动搬进解码器；
- **输出头打分**：chase 得 8.90 最高 ⇒ **P(chase)≈0.970**。

对比上面第 2 步的 P≈0.936：那里 [0.9, 0.05, 0.05] 是手工设定的近似权重，这里是 Q·K 真算出的 [0.0055, 0.989, 0.0055]——**设定是被机制取代，不是矛盾**。四个要点：① 交叉注意力**没有因果掩码**——源文早已写完，三个源词随便看，编码器输出是“已完成的成品”；② **Q/K/V 接反＝灾难**——Q 必须来自解码器、K/V 必须来自编码器，接反了解码器就“自己看自己”，翻译立刻崩（第七节坑 4）；③ 对齐是**训出来的**——真实语序会倒（日语动词在句尾），不是每步天生对上“第 t 个源词”；④ 工程红利——编码器输出在解码开始前就固定，交叉注意力的 K/V **算一次反复用**，每步只算新的 Q。谁有它：只有编码器-解码器架构（翻译、摘要）；BERT（第06课）没有解码器、GPT（第07课）删掉的正是这个子层。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按顺序读：先看第四节转录的 `encode`/`decode` 两个函数——它们就是上表第 1—2 步加一个“逐块循环”，编码器循环调 `encoder_block`，解码器循环调 `decoder_block` 且多传一个 `enc_out`（编码器输出，交叉注意力要用）。课程页把块的内部接线放在 `code/main.py`（页面未内嵌全文，见第七节的原文边界说明）。核心记忆点只有两个数据流：**残差流**（x 一路加下去）和**块间流**（前一层的输出是后一层的输入，编码器输出喂给每个解码器块）。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么残差连接是不可选的？

**参考答案：** 没有 `x + f(x)` 而只有 `f(x)` 时，梯度要逐层连乘 ∂f/∂x，乘几十次小数就消失——原课说约 6 层以上就训不动。有了残差，∂(x+f(x))/∂x = 1 + ∂f/∂x，那个常数 1 给梯度留了一条不衰减的直通高速公路。

**问题2：** pre-norm 和 post-norm 哪个是 2026 年的默认？为什么？

**参考答案：** pre-norm（LN 在子层之前）。post-norm 是 2017 原论文写法，深堆时需要精心设计的 warmup 才训得稳，2019 年前后失宠；Llama、Qwen、GPT-3+、Mistral 都是 pre-norm。

**问题3：** 解码器块比编码器块多什么？这个“多出来的东西”里张量从哪来？

**参考答案：** 多一个交叉注意力子层，所以解码器每块有三个子层（掩码自注意力、交叉注意力、FFN），编码器只有两个。交叉注意力里 Q 来自解码器，K 和 V 来自编码器的输出——这是编码器信息进入解码器的唯一通道。

**问题4：** 用 0.3 的配置算：把 d_model 换成 512、SwiGLU 扩展率 2.6，一个块多少参数？

**参考答案：** 4·d² + 3·r·d² = 4×512² + 3×2.6×512² ≈ 1.05M + 2.04M ≈ 3.1M。公式记不住没关系，记得“注意力占 4d²、FFN 占大头（SwiGLU 约 7.8d²）”即可。

**问题5：** 位置信息为什么必须在这一课注入，而不是留给注意力自己学？

**参考答案：** 第02课讲过：裸的自注意力对所有位置的置换是等变的——打乱 token 顺序，输出只是跟着打乱，内容不变。也就是说注意力本身“看不见顺序”，不注入位置信号的话“猫咬狗”和“狗咬猫”在模型眼里一模一样（第04课专题讲了正弦/RoPE/ALiBi 三种注法）。

能看懂这张维度表和三个小算例后，进入正文。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

单个注意力层（attention layer）只是一个特征提取器，而不是一个模型。每层做一次矩阵乘法不足以提供语言所需的容量。你需要深度——而没有合适的“管道”（plumbing），深度就会崩掉。

2017 年的 Vaswani 论文打包了六项设计决策，把单个注意力层变成了一个可堆叠的块（block）。此后每一个 Transformer——仅编码器（encoder-only，如 BERT）、仅解码器（decoder-only，如 GPT）、编码器-解码器（encoder-decoder，如 T5）——都继承同一副骨架。到了 2026 年，块内部已经历了精炼（RMSNorm、SwiGLU、pre-norm、RoPE），但骨架完全相同。

本课讲的就是这副骨架。接下来的几课会分别特化它——第 06 课讲编码器，第 07 课讲解码器，第 08 课讲编码器-解码器。

（补充，既有概括保留）

一层注意力不够，语言需要深度；但深度没有正确的“管道”就会崩。原课的话：注意力是明星，其他一切——残差、归一化、前馈网络、交叉注意力——都是让你能堆深的脚手架。2017 年 Vaswani 论文把六个设计决策打包成一个可堆叠的块，此后每个 Transformer（BERT、GPT、T5）都继承同一副骨架。2026 年块内零件翻新（RMSNorm、SwiGLU、pre-norm、RoPE），骨架未变。本课讲骨架本身，后面三课做特化：[第06课](<06：BERT——掩码语言建模.md>)只留编码器、[第07课](<07：GPT——因果语言建模.md>)只留解码器、[第08课](<08：T5与BART——编码器-解码器模型.md>)两个都留。

（注：原文无 Learning Objectives 一节。）

## 二、核心概念与推导

原文此处配有一张静态架构图（`../assets/full-transformer.svg`，图注“Encoder and decoder block internals, wired”，演示编码器块与解码器块的内部连线；本笔记未收录原图）。

### 2.1 六个部件

原文：

1. **嵌入 + 位置信号（Embedding + positional signal）。** 把 token 变成向量。位置信息通过 RoPE（现代）或正弦编码（经典）注入。
2. **自注意力（Self-attention）。** 每个位置都关注其他所有位置。在解码器中会加上掩码（masked）。
3. **前馈网络（Feed-forward network，FFN）。** 逐位置（position-wise）的两层 MLP，默认扩展率（expansion ratio）为 4×：

$$\text{FFN}(x) = W_2 \cdot \text{activation}(W_1 \cdot x)$$

公式解读：$x$ 是单个位置的 $d_{\text{model}}$ 维向量；$W_1$ 先把它升维到更宽的中间隐藏层（经典 4 倍宽度），经非线性激活函数（如 ReLU、GELU）变换后，再由 $W_2$ 投影回 $d_{\text{model}}$ 维；由于同一套 $(W_1, W_2)$ 独立作用在每个位置上，FFN 负责“位置内的非线性加工”，与跨位置混合信息的注意力形成分工。

4. **残差连接（Residual connection）。** 没有它，梯度大约在超过 6 层后就会消失：

$$y = x + \text{sublayer}(x)$$

公式解读：$x$ 是进入子层（注意力或 FFN）前的输入表示，$\text{sublayer}(x)$ 是子层算出的增量；把两者相加意味着子层只需学习“在原有表示上叠加什么修改”，反向传播时梯度 $\partial y / \partial x = I + \partial \text{sublayer}(x) / \partial x$ 中恒有一个单位阵通道，使深层堆叠不至于梯度消失。

5. **层归一化（Layer normalization）。** 使用 `LayerNorm` 或 `RMSNorm`（现代），用来稳定残差流（residual stream）。
6. **交叉注意力（Cross-attention，仅解码器）。** 查询（queries）来自解码器，键（keys）和值（values）来自编码器输出。

原文：观察一个向量流过一个块的过程：注意力跨位置混合它，残差把它向前传递，FFN 对它做变换，而归一化让整条流保持稳定。

原文此处有 `transformer-block` 插图，演示单个向量依次流过注意力、残差、FFN 与归一化的完整轨迹（本笔记未收录原图）。

（补充，既有内容保留）

1. **嵌入 + 位置信号**：token → 向量，位置经 RoPE（现代）或正弦（经典）注入。
2. **自注意力**：每个位置看到其他所有位置；解码器里要加掩码。
3. **前馈网络（FFN）**：逐位置的两层 MLP：`W2 · 激活(W1 · x)`，默认扩展率 4 倍。“逐位置”指每个 token 的向量独立过同一个 MLP，互相不串门——混合信息靠注意力，加工信息靠 FFN，分工明确。
4. **残差连接**：`x + 子层(x)`，没有它约 6 层以上梯度消失。
5. **层归一化**：LayerNorm 或 RMSNorm（现代），稳住残差流。
6. **交叉注意力（仅解码器）**：Q 来自解码器，K/V 来自编码器输出。

盯住一个向量流过一块的样子：注意力跨位置混合它，残差把它带下去，FFN 再加工它，归一化让整条流保持稳定。如此往复堆叠。

**每个决策治什么病。** 这六项不是零件的堆放清单，是六个**结构性选择**——每一个都堵死一个“深堆必崩”的坑，这也是开场白里说“设计决策”而非“零件”的确切含义：

| 决策 | 治什么病 |
|---|---|
| 1 位置信号 | 注意力对位置置换等变（第02课、0.5 问题5），不注入则“猫咬狗”＝“狗咬猫” |
| 2 自注意力 | 信息出不了自己的位置——跨位置混合的唯一通道 |
| 3 FFN | 注意力只会“搬别人的信息”、不会深加工——逐位置加工；混合靠注意力、加工靠 FFN |
| 4 残差 | 梯度逐层连乘，约 6 层以上消失；`x + 子层(x)` 给梯度留一条常数 1 的高速公路（小数字例见 0.3 末） |
| 5 层归一化 | 残差流一路加下去，数值越滚越大 |
| 6 交叉注意力 | 解码器生成时看不见编码器的理解——编码器信息进解码器的唯一通道 |

类比：一栋能盖很高的楼需要六样东西——门牌系统（位置信号：不然每层长得一样分不清）、走廊（自注意力：楼层之间通人）、每层自己的车间（FFN：货在自己屋里加工）、承重的原始结构（残差：地基的力一路传上来，不许任何一层拦腰截断）、抗震阻尼（归一化：楼越高晃得越厉害，得压住）、外接电梯（交叉注意力：从编码器那栋楼运货过来的唯一通道）——缺任何一样，楼都盖不过六层。两个提醒：其一，“六个”指槽位不指顺序，接线顺序见 2.2—2.3 的图；其二，第六个槽位只有编码器-解码器架构才配——GPT 类纯解码器只有前五个（自注意力加因果掩码，见 2.3）。2026 年换的是零件、不换骨架（2.5 的对照表）——**决策是结构，零件是耗材**。

### 2.2 编码器块（BERT、T5 编码器使用）

原文接线图（保留既有块零改动）：

编码器块（BERT、T5 编码器在用）：

```
x → LN → MHA(self) → + → LN → FFN → + → out
                     ^              ^
                     |              |
                     └── residual ──┘
```

原文：编码器是双向的（bidirectional）。没有掩码（no masking）。所有位置都能看到所有位置。

（补充，既有内容保留）

编码器是双向的，无掩码，所有位置互相可见。

### 2.3 解码器块（GPT、T5 解码器使用）

原文接线图（保留既有块零改动）：

解码器块（GPT、T5 解码器在用）：

```
x → LN → MHA(masked self) → + → LN → MHA(cross to encoder) → + → LN → FFN → + → out
```

原文：解码器每块有三个子层。中间那一个——交叉注意力——是信息从编码器流入解码器的唯一地方。在纯解码器架构（如 GPT）中，交叉注意力会被省去，你只剩下掩码自注意力 + FFN。

（补充，既有内容保留）

解码器每块有三个子层。中间那个交叉注意力是编码器信息流入解码器的唯一地方。纯解码器架构（GPT）没有交叉注意力子层，只剩“掩码自注意力 + FFN”两个子层。

### 2.4 pre-norm 对 post-norm

原文：原论文的两种写法对比如下：

$$\begin{aligned}
\text{Pre-norm：}\quad & y = x + \text{sublayer}(\text{LN}(x)) \\
\text{Post-norm：}\quad & y = \text{LN}(x + \text{sublayer}(x))
\end{aligned}$$

公式解读：Pre-norm 先对输入做归一化再送入子层，最后加回未经修改的主干 $x$，残差主干是一条干净的直通路径；Post-norm 则在残差相加之后再对整体做归一化，等于每过一层都对主干重新缩放一次。

原文：Post-norm 在 2019 年前后失宠——如果不做精心的学习率预热（warmup），它很难训练得很深。Pre-norm（把 `LN` 放在子层*之前*）是 2026 年的默认做法：Llama、Qwen、GPT-3+、Mistral 全都采用它。

（补充，既有内容保留）

原论文写法：`x + 子层(LN(x))`（pre）对 `LN(x + 子层(x))`（post）。原课表述：post-norm 约 2019 年失宠——不做精心 warmup 就很难训深；pre-norm（LN 在子层之前）是 2026 年默认，Llama、Qwen、GPT-3+、Mistral 都在用。直觉（补充）：pre-norm 把归一化放进残差分支里，主干 `x` 不被反复缩放，深堆时更稳。

### 2.5 2026 年的现代块：改了哪些零件

原文导语：Vaswani 2017 年的配置用的是 LayerNorm + ReLU。现代技术栈把这两者都换掉了。生产环境中的块实际长这样：

| 部件 | 2017 | 2026 |
|---|---|---|
| 归一化（Normalization） | LayerNorm | RMSNorm |
| FFN 激活（FFN activation） | ReLU | SwiGLU |
| FFN 扩展率（FFN expansion） | 4× | 2.6×（SwiGLU 用三个矩阵，总参数量匹配） |
| 位置（Position） | 正弦绝对位置（Sinusoidal absolute） | RoPE |
| 注意力（Attention） | 全量 MHA | GQA（或 MLA） |
| 偏置项（Bias terms） | 有（Yes） | 无（No） |

原文：RMSNorm 去掉了 LayerNorm 中的减均值中心化（少一次减法），这节省了计算量，而且在经验上至少同样稳定。SwiGLU 在 Llama、PaLM 和 Qwen 论文中稳定地比 ReLU/GELU FFN 在困惑度（ppl）上好约 0.5 个点：

$$\text{SwiGLU-FFN}(x) = \big(\text{Swish}(W_1 x) \odot (W_3 x)\big) W_2$$

公式解读：$W_1 x$ 与 $W_3 x$ 把 $x$ 并行投影到同一宽度的隐藏空间，其中 $\text{Swish}(W_1 x)$（即 $\text{SiLU}(z)=z\cdot\sigma(z)$）充当门控信号，与线性分支 $W_3 x$ 逐元素相乘（$\odot$），最后经 $W_2$ 投影回 $d_{\text{model}}$ 维；因为多了一个门控矩阵 $W_3$（共三个矩阵而非经典 FFN 的两个），隐藏宽度从 $4d$ 调到约 $2.6d$ 即可让总参数量与传统 $8d^2$ 基本持平。

（补充，既有内容保留）

Vaswani 2017 出厂配置是 LayerNorm + ReLU，现代生产块换掉了两者（原课对照表）：

| 部件 | 2017 | 2026 |
|------|------|------|
| 归一化 | LayerNorm | RMSNorm |
| FFN 激活 | ReLU | SwiGLU |
| FFN 扩展率 | 4× | 2.6×（SwiGLU 用三个矩阵，总参数量相当） |
| 位置 | 正弦绝对位置 | RoPE |
| 注意力 | 全量 MHA | GQA（或 MLA） |
| 偏置项 | 有 | 无 |

RMSNorm 砍掉 LayerNorm 的减均值（少一次减法），省计算且经验上至少同样稳。SwiGLU（`Swish(W1 x) ⊙ W3 x`）在 Llama、PaLM、Qwen 论文里比 ReLU/GELU FFN 稳定好约 0.5 点困惑度（原课参考，引用自论文，非本机复测）。注意扩展率的账：ReLU 版 2 个矩阵 × 4 倍 = 8d² 参数，SwiGLU 版 3 个矩阵 × 2.6 倍 = 7.8d²，所以“降到 2.6 倍”不是省参数，是换三个矩阵后总账差不多。

### 2.6 参数量怎么数

原文导语：对于一个 $d_{\text{model}} = d$、FFN 扩展率为 $r$ 的块：

- MHA：$4 \cdot d^2$（Q、K、V、O 四个投影）
- FFN（SwiGLU）：$3 \cdot d \cdot (r \cdot d) \approx 3 r d^2$
- 归一化（Norms）：可忽略

$$\begin{aligned}
P_{\text{MHA}} &= 4 d^2 \\
P_{\text{FFN, SwiGLU}} &= 3 \cdot d \cdot (r \cdot d) = 3 r d^2 \\
P_{\text{block}} &\approx 4 d^2 + 3 r d^2
\end{aligned}$$

公式解读：MHA 有 $W_Q, W_K, W_V, W_O$ 四个 $d \times d$ 矩阵，合计 $4 d^2$；SwiGLU FFN 有两个 $d \times rd$ 矩阵（$W_1, W_3$）和一个 $rd \times d$ 矩阵（$W_2$），合计 $3 r d^2$；归一化层只有 $O(d)$ 级缩放参数，在 $d^2$ 面前可以忽略。因此块参数量随 $d$ 呈平方增长，且在 $r \approx 2.6$ 时 FFN（$7.8 d^2$）接近注意力的两倍。

原文：取 `d = 4096, r = 2.6, layers = 32`（大致对应 Llama 3 8B），总计：`32 · (4·4096² + 3·2.6·4096²) ≈ 32 · (16 + 32) M = ~1.5B parameters per layer × 32 ≈ 7B`（再加上词嵌入与输出头）。与公开的参数量吻合。

核对（补充）：原文这一行的中间算术存在笔误——$4096^2 \approx 16.78\text{M}$，因此 $4 \cdot 4096^2 \approx 67.1\text{M}$、$3 \cdot 2.6 \cdot 4096^2 \approx 130.9\text{M}$，每层合计约 $198\text{M}$（不是 `16 + 32 M` 也不是 `~1.5B per layer`），乘以 32 层约为 $6.34\text{B}$，加上词嵌入与输出头落到约 7B–8B。下方既有验算已采用正确算术。

（补充，既有内容保留）

对 d_model=d、FFN 扩展率 r 的一个块：

- MHA：`4·d²`（Q、K、V、O 四个投影）
- FFN（SwiGLU）：`3·d·(r·d) ≈ 3rd²`
- 归一化：可忽略

用 d=4096、r=2.6、层数=32（大致 Llama 3 8B）验算：32 × (4×4096² + 3×2.6×4096²) ≈ 32 × (67M + 131M) ≈ 32 × 198M ≈ 6.3B 在块里，加上嵌入和输出头约 1B（128K 词表 × 4096，不共享），落到接近公开的 8B。真实模型用 GQA（K/V 投影更小）和更宽的 FFN（r=3.5），把参数从注意力挪到 FFN，总数仍在 8B 附近。（以上全部为原课参考的估算，非本机实测；0.3 节的玩具版 d=4、r=2 用同一公式核对过。）

### 2.7 把六个部件串成一段话（补充）

把 2.6 的参数账和 2.1—2.4 的接线合起来读一遍整栋楼：token 先变成向量（部件1），每进一块，注意力让它们互相“对齐意见”（部件2），残差把过去的自己原封不动带下去（部件4），归一化防止数值越滚越大（部件5），FFN 在每个位置独立做深加工（部件3）；如果是解码器，还会中途隔着栅栏看一眼编码器的笔记（部件6）。出楼后再过一个输出投影，得到对词表每个词的打分。参数几乎全花在注意力投影（4d²）和 FFN（约 8d²）上，层数乘上去就是十亿级——所以“堆多少层”本质上是在问“你有多少钱买 8d² 的倍数”。

## 三、操作前准备

原课 Build It 声称只用纯 Python——它复用第03课那个极简 `Matrix` 类（原话："copied to this file for independence"，即复制进本课文件以保持独立），无第三方依赖。Use It 部分涉及 PyTorch/HF `transformers`（按需安装）：

~~~bash
python -m pip install torch transformers
~~~

（核对/说明：课程页 Build It 只内嵌了 `encode`/`decode` 两个函数的代码，其余步骤以文字描述指向 `code/main.py`，页面未展示其全文；本篇按课程页实际内容整理，不虚构未见的代码，缺失部分用（补充）自写示意补足并显式标注。）

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：块内零件

原文：使用第 03 课里那个极简的 `Matrix` 类（为了保持独立而复制到了本文件中）：

- `layer_norm(x, eps=1e-5)`——减均值，除以标准差。
- `rms_norm(x, eps=1e-6)`——除以均方根（RMS）。不做减均值。
- `gelu(x)` 与 `silu(x) * W3 x`（SwiGLU）。
- `ffn_swiglu(x, W1, W2, W3)`。
- `encoder_block(x, params)` 与 `decoder_block(x, enc_out, params)`。

完整接线见 `code/main.py`。

（补充，既有内容保留）

原课列出的零件清单（见 `code/main.py`，页面未内嵌代码，此处如实转录清单）：`layer_norm(x, eps=1e-5)`（减均值除标准差）、`rms_norm(x, eps=1e-6)`（除 RMS、不减均值）、`gelu(x)` 与 `silu(x) * W3 x`（SwiGLU）、`ffn_swiglu(x, W1, W2, W3)`、`encoder_block(x, params)` 和 `decoder_block(x, enc_out, params)`。

（补充）为让上述清单可动手验证，下面给出等价功能的最小纯 Python 实现，**非原课代码**：

~~~python
# 本块中文说明：（补充）自写的最小归一化实现，用于核对 0.3 节手算，不是原课代码。
def layer_norm(x, eps=1e-5):
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / n
    return [(v - mean) / (var + eps) ** 0.5 for v in x]

def rms_norm(x, eps=1e-6):
    rms = (sum(v * v for v in x) / len(x) + eps) ** 0.5
    return [v / rms for v in x]

print([round(v, 3) for v in layer_norm([1, 2, 3, 4])])   # 预期约 [-1.342, -0.447, 0.447, 1.342]
print([round(v, 3) for v in rms_norm([1, 2, 3, 4])])     # 预期约 [0.365, 0.730, 1.096, 1.461]
~~~

### 4.2 第 2 步：接一个 2 层编码器 + 2 层解码器

原文：把它们堆叠起来。将编码器的输出传入每一个解码器的交叉注意力层。在输出投影之前加上一个最终的 LN。

原课代码（逐字转录，仅加中文注释）：堆叠两个编码器块、两个解码器块，把编码器输出传给**每一个**解码器块的交叉注意力，输出投影前再加一个最终 LN。

~~~python
def encode(tokens, params):
    x = embed(tokens, params.emb) + sinusoidal(len(tokens), params.d)
    # 中文注释：查嵌入表 + 正弦位置编码，得到 (N, d)。
    for block in params.encoder_blocks:
        x = encoder_block(x, block)
        # 中文注释：逐块过编码器；每块 = LN→自注意力→+残差→LN→FFN→+残差。
    return x

def decode(target_tokens, encoder_out, params):
    x = embed(target_tokens, params.emb) + sinusoidal(len(target_tokens), params.d)
    for block in params.decoder_blocks:
        x = decoder_block(x, encoder_out, block)
        # 中文注释：解码器块多一个入参 encoder_out——交叉注意力的 K/V 从这里来。
    return x
~~~

（核对/说明：`embed`、`sinusoidal`、`encoder_block`、`decoder_block` 与 `params` 的定义在课程页未展示；`encoder_blocks`/`decoder_blocks` 按上文是块参数的列表。）

### 4.3 第 3 步：玩具样例上前向

原文：把一个 6 个 token 的源序列和一个 5 个 token 的目标序列送进去前向传播。验证输出形状为 `(5, vocab)`。不做训练——本课关注的是架构，而不是损失函数。

（补充，既有内容保留）

喂一个 6 token 的源序列和一个 5 token 的目标序列，验证输出形状是 `(5, vocab)`。原课明确：不做训练——本课讲架构不讲损失。

### 4.4 第 4 步：换成 RMSNorm + SwiGLU

原文：把 LayerNorm 和 ReLU-FFN 替换为 RMSNorm 和 SwiGLU。确认形状仍然匹配。这就是仅靠一次函数替换完成的 2026 现代化改造。

（补充，既有内容保留）

把 LayerNorm 和 ReLU-FFN 换成 RMSNorm 和 SwiGLU，确认形状仍然对上。原课的话：这就是“一次函数替换”完成的 2026 现代化。

## 五、把代码运行起来：补充入口与检查

（补充）课程页未提供完整可运行脚本，以下自写最小形状检查，用 0.3 节同款配置（d_model=4、2 头、FFN=8、3 token）把维度流转表在 numpy 里走一遍，只验形状与归一化手算，不含任何训练：

~~~python
# 本块中文说明：（补充）自写的形状检查，非原课代码；只验形状与 0.3 节手算。
import numpy as np

np.random.seed(0)
N, d, h, ffn = 3, 4, 2, 8
x = np.random.randn(N, d)                      # 词嵌入+位置后的 (3,4)
Wq, Wk, Wv, Wo = (np.random.randn(d, d) for _ in range(4))
Q, K, V = x @ Wq, x @ Wk, x @ Wv               # 各 (3,4)
Qh = Q.reshape(N, h, d // h).transpose(1, 0, 2)  # (2,3,2)：拆 2 头
Kh = K.reshape(N, h, d // h).transpose(1, 0, 2)
Vh = V.reshape(N, h, d // h).transpose(1, 0, 2)
scores = Qh @ Kh.transpose(0, 2, 1) / (d // h) ** 0.5   # (2,3,3)：每头打分
A = np.exp(scores - scores.max(-1, keepdims=True))
A = A / A.sum(-1, keepdims=True)               # 每行和为 1
out_h = A @ Vh                                  # (2,3,2)
out = out_h.transpose(1, 0, 2).reshape(N, d) @ Wo  # 拼回 (3,4)
attn = x + out                                   # 残差
W1, W3 = np.random.randn(d, ffn), np.random.randn(d, ffn)
W2 = np.random.randn(ffn, d)
def silu(t): return t / (1 + np.exp(-t))
ffn_out = (silu(attn @ W1) * (attn @ W3)) @ W2  # SwiGLU：(3,4)→(3,8)→(3,4)
block_out = attn + ffn_out
assert block_out.shape == (N, d)                # 一层块进出形状不变
assert np.allclose(A.sum(-1), 1.0)              # 注意力行随机

# 归一化手算复核（0.3 节）：
xs = np.array([1.0, 2, 3, 4])
ln = (xs - xs.mean()) / (xs.var() + 1e-5) ** 0.5
rmsn = xs / ((xs ** 2).mean() + 1e-6) ** 0.5
assert np.allclose(ln, [-1.342, -0.447, 0.447, 1.342], atol=1e-3)
assert np.allclose(rmsn, [0.365, 0.730, 1.096, 1.461], atol=1e-3)
print("shape & norm checks passed:", block_out.shape)
~~~

检查要点：块进块出形状都是 (3,4)——这正是“块”可堆叠的前提；拆头/拼回是纯 reshape，参数量不变。

## 六、Use It：使用现成工具

原文 Use It 一节逐句翻译：

PyTorch/TF 的参考实现是 `nn.TransformerEncoderLayer` 和 `nn.TransformerDecoderLayer`。但 2026 年的大多数生产代码都会自己写块，原因是：

- Flash Attention 是在注意力内部调用的，而不是通过 `nn.MultiheadAttention`。
- GQA / MLA 不在标准库参考实现里。
- RoPE、RMSNorm、SwiGLU 都不是 PyTorch 的默认配置。

HuggingFace `transformers` 里有干净的参考块值得你去读：`modeling_llama.py` 是 2026 年标准的仅解码器（decoder-only）块范本。它大约 500 行，值得通读一遍。

**编码器 vs 解码器 vs 编码器-解码器——何时选哪一种：**

| 需求 | 选择 | 代表模型 |
|---|---|---|
| 分类、嵌入、文本问答 | 仅编码器（Encoder-only） | BERT、DeBERTa、ModernBERT |
| 文本生成、对话、代码、推理 | 仅解码器（Decoder-only） | GPT、Llama、Claude、Qwen |
| 结构化输入 → 结构化输出（翻译、摘要） | 编码器-解码器（Encoder-decoder） | T5、BART、Whisper |

仅解码器架构之所以在语言任务中胜出，是因为它的扩展性最干净，并且同时处理理解与生成。当输入具有明确的“源序列”身份时（翻译、语音识别、结构化任务），编码器-解码器仍然是最佳选择。

（补充，既有内容保留）

PyTorch/TF 的参考实现是 `nn.TransformerEncoderLayer`、`nn.TransformerDecoderLayer`。但原课指出，2026 年多数生产代码自己写块，因为：

- Flash Attention 要在注意力内部调用，不是走 `nn.MultiheadAttention`；
- GQA / MLA 不在标准库参考里；
- RoPE、RMSNorm、SwiGLU 都不是 PyTorch 默认。

HF `transformers` 里有干净的参考块值得读：`modeling_llama.py` 是 2026 解码器块的范本，约 500 行，值得通读一遍（原课建议）。

**编码器 / 解码器 / 编码器-解码器怎么选**（原课对照表）：

| 需求 | 选择 | 例子 |
|------|------|------|
| 分类、嵌入、文本问答 | 编码器-only | BERT、DeBERTa、ModernBERT |
| 文本生成、聊天、代码、推理 | 解码器-only | GPT、Llama、Claude、Qwen |
| 结构化输入→结构化输出（翻译、摘要） | 编码器-解码器 | T5、BART、Whisper |

原课的判断：解码器赢得语言建模是因为它扩展性最干净、且理解与生成通吃；编码器-解码器在输入有明确“源序列”身份时（翻译、语音识别、结构化任务）仍是最佳。

## 七、失败模式、原文边界与工程注意

1. 拿掉残差连接再堆深：约 6 层梯度消失，训练直接不动——这是本课第一失败模式（原课强调）。
2. post-norm 深堆不配 warmup：原课明说它“更难训深”，新手复现 2017 配置时容易在这里翻车。
3. SwiGLU 记错参数账：它有三个矩阵（W1、W2、W3），若顺手沿用 4× 扩展率，参数量会比预期多一半（4×3=12d² vs 传统 8d²）；正确做法是降到约 2.6×，总账才与传统相当（补充：由 2.5 的算式可直接推出）。
4. 交叉注意力方向接反：Q 必须来自解码器、K/V 来自编码器；接反后解码器会“自己看自己”，翻译任务立刻崩（补充提醒，原课在术语表里强调方向）。
5. 本课没有训练、没有损失函数——它只是架构前向。别把这里的输出当任何质量证据。
6. 原文边界：SwiGLU “好约 0.5 点困惑度”是原课引用 Llama/PaLM/Qwen 论文的参考数值；Llama 3 8B 的参数估算是原课的粗略对账（真实模型 GQA + r=3.5 的细节未在估算里完整展开）。均非本机实测。
7. 课程页 Build It 的块内代码（`layer_norm`、`encoder_block` 等）只给函数签名清单，全文在 `code/main.py` 且页面未展示；本篇以（补充）标注的自写代码示意，不等同原课实现（原文边界，如实说明）。
8. 偏置项：2026 块默认无偏置（对照表），从 2017 配置迁移时记得删掉 `+b`，参数和推理都略省（原课：“slight ppl improvement, smaller model”，原课参考）。
9. 本课的维度表只跟踪了形状、没跟踪数值范围：真实实现中若忘记 pre-norm 或残差，形状照样全对、代码照样能跑——形状检查抓不出训练稳定性问题，所以练习2才要你量激活范数（补充提醒）。
10. “一个块”不等于“一层 LSTM 意义上的层”（补充）：Transformer 的“层”内部有两个（编码器）或三个（解码器）子层各带自己的参数。看模型卡里的“32 层”时，心里要乘上 4d²+3rd²，而不是只想到一次矩阵乘法——参数预算错觉是读架构表的常见误判。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节逐句翻译：见 `outputs/skill-transformer-block-reviewer.md`。该技能会对照 2026 年默认配置审查一个新的 Transformer 块实现，并标出缺失部件（pre-norm、RoPE、RMSNorm、GQA、FFN 扩展率）。

原课产出 `outputs/skill-transformer-block-reviewer.md`（审查一个新 Transformer 块实现是否符合 2026 默认配置并标记缺失项）。中文学习版自查模板（直接保存在本篇，不另建文件）：

~~~markdown
审查一个 Transformer 块实现：是否 pre-norm（LN 在子层前）？归一化用 LayerNorm 还是 RMSNorm、是否漏掉残差分支？位置方案是 RoPE 还是可学习绝对位置？注意力是否支持 GQA/MLA、K/V 共享数是多少？FFN 激活是 SwiGLU（三个矩阵）还是 ReLU/GELU（两个矩阵）、扩展率多少、参数总量是否与 4d²+3rd² 对得上？偏置项是否按现代默认去掉？以上每项给出：现状、与 2026 默认的差距、是否需要改。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 逐题翻译（原课已标注 Easy / Medium / Hard 难度标签）：

1. **Easy。** 计算你的 `encoder_block` 在 `d_model=512, n_heads=8, ffn_expansion=4, swiglu=True` 时的参数量。通过实现该块并使用 `sum(p.numel() for p in block.parameters())` 来验证。
2. **Medium。** 从 post-norm 切换到 pre-norm。初始化两个版本，并在随机输入上测量堆叠 12 层之后的激活范数。post-norm 的激活值应当爆炸；pre-norm 的应当保持有界。
3. **Hard。** 在玩具复制任务（把 `x` 逆序复制出来）上实现一个 4 层编码器-解码器。训练 100 步并报告损失。再换成 RMSNorm + SwiGLU + RoPE——损失下降了吗？

（补充，既有验收标准保留）

1. 原课 Easy：数出你的 `encoder_block` 在 d_model=512、n_heads=8、ffn_expansion=4、swiglu=True 时的参数量。验收标准：动手实现该块并用 `sum(p.numel() for p in block.parameters())` 核对，与手算（4d² + 3·4·d² = 16d² = 4.19M）一致。
2. 原课 Medium：从 post-norm 切到 pre-norm，初始化两个版本，在随机输入上量 12 层堆叠后的激活范数。验收标准：post-norm 的激活应爆炸、pre-norm 应保持有界；能解释差异来自主干是否被反复归一化缩放。
3. 原课 Hard：在玩具复制任务（把 x 逆序复制出来）上实现 4 层编码器-解码器，训练 100 步并报告损失；再换成 RMSNorm + SwiGLU + RoPE，看损失是否下降。验收标准：两个配置的训练损失曲线各一条，能说明换零件带来的差异（或无差异）及可能原因。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 块（Block） | “一层 Transformer” | 归一化 + 注意力 + 归一化 + FFN 的堆叠，外包残差连接。 |
| 残差（Residual） | “跳跃连接（Skip connection）” | `x + f(x)` 输出；使梯度得以流过深层堆叠。 |
| Pre-norm | “在之前归一化，而不是之后” | 现代写法：`x + sublayer(LN(x))`。无需复杂的 warmup 技巧也能训得更深。 |
| RMSNorm | “不减均值的 LayerNorm” | 除以均方根（RMS）；少一步运算，经验稳定性相同。 |
| SwiGLU | “大家全都切过去的 FFN” | `Swish(W1 x) ⊙ W3 x → W2`。在语言模型困惑度（ppl）上胜过 ReLU/GELU。 |
| 交叉注意力（Cross-attention） | “解码器如何看到编码器” | Q 来自解码器、K/V 来自编码器输出的多头注意力（MHA）。 |
| FFN 扩展率（FFN expansion） | “中间层 MLP 有多宽” | 隐藏层维度与 `d_model` 之比，通常为 4（LayerNorm）或 2.6（SwiGLU）。 |
| 无偏置（Bias-free） | “去掉 `+b` 项” | 现代技术栈省略线性层中的偏置项；困惑度略有改善，模型更小。 |

（补充，既有速记版保留）

块（block）：归一化+注意力+归一化+FFN 外包残差的堆叠单元；残差（residual）：`x + f(x)`，让深堆可训练；pre-norm：`x + 子层(LN(x))`，2026 默认；RMSNorm：不减均值、只除均方根的归一化；SwiGLU：`Swish(W1 x) ⊙ W3 x → W2` 的 FFN；交叉注意力（cross-attention）：Q 来自解码器、K/V 来自编码器的注意力；FFN 扩展率：中间层与 d_model 之比（经典 4，SwiGLU 约 2.6）；无偏置（bias-free）：现代线性层省掉 +b。

完成检查：

- 能画出编码器块和解码器块的接线图，说清后者多出的子层及 K/V 来源。
- 能背出六个部件并各说一句“没有它会怎样”。
- 能用 d_model=4、2 头、ffn=8 走完 0.3 的维度表，并用 4d²+3rd² 算出块参数量。
- 能手算 [1,2,3,4] 的 LayerNorm 与 RMSNorm 输出。
- 能说出 2017→2026 的六项零件替换及 SwiGLU 扩展率降到 2.6 的参数账原因。
- 能说出三种架构（编码器/解码器/编码器-解码器）各自的适用场景与代表模型。
- 能解释位置信号为什么必须在块外注入（注意力对位置置换等变，见问题5）。

## 十一、验证范围与来源许可

课程页抓取成功（2026-11-06）；原课文档的 raw.githubusercontent 与 github.com 页面均返回 502/504 不可达，与此前阶段笔记遇到的情况相同，故以课程页内容为准整理，未参考或虚构页面之外的代码。原课页内嵌代码仅 `encode`/`decode` 两函数，已逐字转录（仅加中文注释，未改逻辑）；其余 Build It 步骤在页面上只有文字描述，本篇自写的补充代码均显式标注“（补充）”“非原课代码”。0.3 节的 LayerNorm/RMSNorm 手算、维度流转表与参数量公式，已于本机 Python 3.12 + numpy 2.5 实际执行复核通过（玩具尺度，不含任何训练）。正文 python 代码块已抽出为临时 .py 文件通过 `ast.parse` 静态语法检查。未执行任何训练、未下载模型。标“原课参考”的数值（SwiGLU 困惑度改进、Llama 3 8B 估算等）均来自课程页原文。

2026-12-27 重写记录：按「原文完整翻译＋公式解读＋相关概念补充，只多不少」规范重写本篇。补齐为逐句翻译的原文内容：篇首一句话导语与元信息（并核对仓库 `code/` 另有 `main.jl`）、一节 The Problem 三段（并注明原文无 Learning Objectives）、二节开头静态架构图（`../assets/full-transformer.svg`）与 2.1 `transformer-block` 插图文字提及、2.1–2.6 全部六个概念小节逐句翻译（含 2017 vs 2026 六项对照表与参数量估算句）、四节 Build It 第 1–4 步原文说明、六节 Use It 全文与三架构选型表、八节 Ship It 产出说明、九节 Exercises 完整题面（经核对原文确已标注 Easy/Medium/Hard）、十节 Key Terms 三列完整中译表（核对共 8 条）、十一节 Further Reading 全部 5 条。图：原文无 mermaid 图，2.2 与 2.3 的两张 ASCII 接线图原样保留既有块零改动，静态 SVG 与 `transformer-block` 插图按规范在对应位置文字提及。公式：将原文核心表达式转写为 LaTeX 并各附一段“公式解读”，共 5 处（2.1 FFN、2.1 残差连接、2.4 pre-norm vs post-norm、2.5 SwiGLU-FFN、2.6 单块参数量）。概念补充：在 0.2 补注原文出现而本课未展开的 MLA、困惑度（ppl）、学习率预热（warmup）。勘误与核对 1 处：2.6 原文 Llama 3 8B 参数量估算的中间步骤存在算术笔误（`32 · (16 + 32) M = ~1.5B per layer × 32 ≈ 7B`），已在译文后以“核对（补充）”指明正确算术（每层约 198M、32 层约 6.34B），同时保留既有正确验算。小节重排：按原文 The Concept 顺序将原 2.2 拆为 2.2（编码器块）与 2.3（解码器块），原 2.3–2.6 顺延为 2.4–2.7，并同步更新正文全部 3 处交叉引用（2.1 末、2.7 首句、七节第 3 条）。全部 8 个代码块零改动；既有全部补充内容（零节、手算算例、对照表、核对段、五节检查、七节十条、八节模板、九节验收、十节速记与完成检查）零删减。本次未运行代码，历史验证记录（2026-11-06）原样保留。

原文 Further Reading 部分的中译：

- [Vaswani et al. (2017). Attention Is All You Need](https://arxiv.org/abs/1706.03762)——原始 Transformer 块规范。
- [Xiong et al. (2020). On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)——为什么在深层网络中 pre-norm 优于 post-norm。
- [Zhang, Sennrich (2019). Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)——RMSNorm 论文。
- [Shazeer (2020). GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)——SwiGLU 论文。
- [HuggingFace `modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)——2026 年标准的仅解码器（decoder-only）块范本。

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
