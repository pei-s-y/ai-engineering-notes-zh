# 10：注意力机制——Bahdanau、Luong与QKV

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。
> 2026-11-06 增补「零、初学者先读」与正文概念补充；当日与原课网页版核对，概念细节与课程页一致。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/05-nlp-foundations-to-advanced/10-attention-mechanism) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/05-nlp-foundations-to-advanced/10-attention-mechanism/docs/en.md)。原题：Attention Mechanism — The Breakthrough。原课原文一句话导语：“解码器不再眯着眼盯一份压缩摘要，而是开始看整个源句。这之后的一切，都是注意力加上工程。”原文元信息：类型 动手构建（Build）；语言 Python；前置 第五阶段第 09 课（序列到序列模型，Sequence-to-Sequence Models）；时长约 45 分钟。

## 零、初学者先读：给解码器一双能随时回看原文的眼睛

> 2026-11-06 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。第09课结尾留下“便签瓶颈”：解码器只能拿到编码器末态。本课的修正只有三步——让解码器每写一个词，都对源句每个位置打一次分、按分数加权取材。这是全阶段通往Transformer的门，值得慢慢读。

### 0.1 先理解这一课在做什么

第09课的译员只带一张便签上场；注意力（attention）给他发回原稿：每写一个目标词之前，先看一遍源句所有位置，问“此刻我最需要哪个词的信息”，按相关程度加权取材。图书馆检索是最好的类比——

- 你提的问题=**查询（query）**；
- 每本书的书脊标签=**键（key）**，用来和问题比对打分；
- 书里的内容=**值（value）**，按分数高低借来混合。

打分用什么？正是[第03课](<03：词向量与从零实现 Word2Vec.md>)2.2用过的**点积**——两个向量点积大=方向合拍=“相关”。分数经softmax（第03课2.3那个softmax）变成一组和为1的权重，再加权平均所有value，得到这一步专属的上下文向量。所以注意力=“打分（点积）→归一（softmax）→加权平均”三步，没有更多魔法。2014年Bahdanau用它救活了长句翻译；后来Transformer把同一套三步用在句内（self-attention）并砍掉RNN——但那是第07阶段的事，本课先把这三步吃透。

### 0.2 本课术语先翻成白话

- 注意力 attention=按相关度对一组向量做加权平均的机制
- 查询 query（Q）=“我现在要找什么”，经典注意力里来自解码器当前状态
- 键 key（K）=“每个位置拿什么来应征”，用来与query打分
- 值 value（V）=“每个位置实际贡献的内容”，被加权平均
- 对齐权重 alignment weights=softmax后的α，这一步看每个源位置的比重，和为1
- 加性注意力 additive attention=Bahdanau式打分：v_aᵀtanh(W_a s + U_a h)
- 乘性注意力 multiplicative attention=Luong式打分：dot（直接点积）或general（中间乘个W）
- 上下文向量 context vector=加权平均的结果，形状与单个编码器状态相同
- cross-attention（交叉注意力）=query来自解码器、K/V来自编码器，两条序列之间
- self-attention（自注意力）=序列自己问自己，Q/K/V是同一序列的不同投影
- 多头注意力 multi-head=同一机制并行跑多组投影，各看各的模式
- mask=softmax前把无效位置（PAD、未来词）设成负无穷，排除出权重
- 对齐矩阵 alignment matrix=(T_dec×T_enc)的权重网格，每行和为1，可画成热图
- 缩放点积 scaled dot-product=Transformer的打分版本：QKᵀ/√d_k

### 0.3 用小数字走一遍

一个查询对两个键。设query=[1,0]，源句两个位置的key₁=[1,0]、key₂=[0,1]，value就用key本身（经典注意力里K=V）：

~~~text
打分（点积）：  q·k₁ = 1×1 + 0×0 = 1
               q·k₂ = 1×0 + 0×1 = 0
softmax：      e¹ = 2.718，e⁰ = 1，总和 = 3.718
               α₁ = 2.718/3.718 ≈ 0.731    α₂ = 1/3.718 ≈ 0.269
加权平均：     c = 0.731×[1,0] + 0.269×[0,1] = [0.731, 0.269]
~~~

三个读数：第一，q与k₁完全同向，分数1比0，但softmax只给0.731——注意力是“软”的混合，不是硬性二选一；第二，c=[0.731, 0.269]是两个value按比例的勾兑，偏向k₁但不等于k₁；第三，打分这一步和第03课2.2的W[c]·W_prime[o]是同一个点积、归一是同一个softmax——注意力把第03课的“给全词表打分再归一”搬过来，只是打分对象从“词表里的词”换成了“源句的位置”（本机Python已复核：softmax(1,0)=(0.731,0.269)；正文4.3三个分数0.94/0.52/0.24→[0.464,0.305,0.231]同样复核无误）。换成加性打分，只是把第一行换成v_aᵀtanh(W_a s + U_a h)，后两步原封不动。

再把query挪一挪，看权重的“注意”跟着走：取q=[0.6, 0.4]（不再完全偏向k₁）：

~~~text
q·k₁ = 0.6，q·k₂ = 0.4
α₁ = e^0.6/(e^0.6+e^0.4) = 1.822/3.314 ≈ 0.550    α₂ ≈ 0.450
c = [0.550, 0.450]
~~~

分数从“1比0”变成“0.6比0.4”，权重只是从“0.731比0.269”温和地挪到“0.550比0.450”——query的每一次移动，权重连续地跟着移动，这正是“对齐”的含义：翻译Je时权重压在Je的位置，写到pas时权重整体挪向pas的位置。正文4.3“移动query后检查分布是否移动”说的就是这件事。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

4.1的additive_attention逐步对应0.3的三步：projected_enc+projected_dec进tanh是打分，softmax(scores)是归一，weights @ encoder_states是加权平均；v_a的作用是把(d_attn,)的中间量压成一个标量分数。4.2的dot_attention是0.3的直接代码化——三行就是打分、归一、平均；general_attention多乘一个W接维度（双向encoder的d_s≠d_h时用它）。4.3的H与s_close_to_cat是三个键的版本，移动query可看权重移动。第六节MultiheadAttention是同一机制的批量多头版：Q(2,5,128)对K/V(2,10,128)，输出(2,5,128)、权重(2,5,10)——相当于5个查询各自对10个键做了一遍0.3，返回的weights是平均到各头的对齐图。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么不直接选分数最高的那个value，而要softmax加权平均？

**参考答案：** argmax不可导、无法训练；softmax把分数变成和为1的权重，梯度能流回打分参数。软混合还允许“主要看这里、余光看那里”，信息不丢。

**问题2：** K和V都是编码器状态时为什么不算同一个东西？“拿什么应征”和“实际给什么”分开有什么好处？

**参考答案：** 经典注意力里数值上恰好相同，但角色不同；Transformer给它们各自的可学习投影，让“用来匹配的特征”和“被取用的内容”学出不同的东西——与第03课W/W_prime拆两张表同一个道理：一个问题拆成两个向量，避免自匹配退化。

**问题3：** Bahdanau用s_(t−1)、Luong用s_t，这个下标差异要紧吗？

**参考答案：** 要紧。前者是“写这个词之前”的解码器状态、后者是“之后”的，混用会产生难以察觉的错误梯度；看论文或抄实现时先核对用的是哪套约定（原课Ship It也专门提醒这一点）。

能解释这个小例后，继续阅读下文“核心概念与推导”。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

第 09 课以一个被测出来的失败收尾。一个在玩具复制任务上训练的 GRU（门控循环单元，Gated Recurrent Unit）编码器-解码器，在长度为 5 时准确率有 89%，到长度 80 时掉到接近随机猜测。原因是结构性的，不是训练 bug：编码器搜集到的每一点信息都必须装进一个固定大小的隐藏状态里，而解码器再也看不到别的东西。

2014 年，Bahdanau、Cho 和 Bengio 发表了一个三行代码就能写完的修正。不再只把编码器的最终状态交给解码器，而是把编码器的每一个状态都保留下来。在每个解码步，计算编码器状态的加权平均，其中的权重说的是“解码器此刻有多需要看编码器位置 `i`？”这个加权平均就是上下文（context），而且它每个解码步都会变化。

这就是全部的想法。Transformer 把它扩展了。自注意力（self-attention）把它应用到单个序列上。多头注意力（multi-head attention）让它并行运行。但 2014 年的版本已经打破了瓶颈；一旦你有了它，转向 Transformer 就是工程问题，而不是概念问题。

（补充，既有概括保留）

基础seq2seq只给decoder一个末态。本课让每个输出步骤以当前查询对全部源状态打分，再做加权汇总。关键不在“看哪里”的比喻，而在分数、归一化轴、维度和mask。

## 二、核心概念与推导

### 2.1 每个解码步的五步：打分、softmax 归一与加权平均

（原文插图：`attention.svg`——Bahdanau 注意力：解码器对所有编码器状态发起查询。）

原文导语：在每个解码步 `t`：

1. 把上一个解码器隐藏状态 `s_{t-1}` 当作**查询（query）**。
2. 拿它与每一个编码器隐藏状态 `h_1, ..., h_T` 打分。每个编码器位置得到一个标量。
3. 对分数做 softmax，得到和为 1 的注意力权重 `α_{t,1}, ..., α_{t,T}`。
4. 上下文向量 `c_t = Σ α_{t,i} * h_i`。即编码器状态的加权平均。
5. 解码器拿 `c_t` 加上上一个输出 token，产出下一个 token。

原文第 3 步的 softmax 写成式子：

$$\alpha_{t,i}=\operatorname{softmax}_i\left(e_{t,i}\right)=\frac{\exp\left(e_{t,i}\right)}{\sum_{j=1}^{T}\exp\left(e_{t,j}\right)},\qquad \sum_{i=1}^{T}\alpha_{t,i}=1$$

公式解读：$e_{t,i}$ 是第 $t$ 个解码步给第 $i$ 个编码器位置打出的标量分数（它的两种算法见 2.2），下标 $t$ 说“哪个解码步”、$i$ 说“哪个源位置”。分子把当前分数取指数；分母对全部 $T$ 个源位置的指数求和。于是每个分数变成正数、再除以总和，所有权重落在 0 到 1 之间且加起来恰好为 1。原课用一句话说明了这一点——“对分数做 softmax，得到和为 1 的注意力权重”——这里只是把这句话写成符号；它与 0.3 节手算的 softmax(1, 0)=(0.731, 0.269) 是同一个运算。

原文第 4 步的上下文向量写成求和式：

$$c_t=\sum_{i=1}^{T}\alpha_{t,i}\,h_i$$

公式解读：$h_i$ 是第 $i$ 个编码器隐藏状态（形状 `(d_h,)`），$\alpha_{t,i}$ 是它在这一步的权重；逐项相乘再相加，就是把所有编码器状态按权重“勾兑”成一个向量 $c_t$。原课写作 `c_t = Σ α_{t,i} * h_i`，并注明它是“编码器状态的加权平均”。因为权重之和为 1，$c_t$ 与单个编码器状态形状相同（`(d_h,)`），落在这些状态的加权组合范围内：权重高的位置贡献大，但没有任何位置被完全丢掉——0.3 节的数值例句已经看过这一点。

原文：加权平均才是重点。当解码器需要把 “Je” 译成 “I” 时，它把覆盖 “Je” 的编码器状态的权重调得很高，其他位置调得很低。当它需要 “not” 时，它把 “pas” 的权重调高。上下文向量每一步都会重新塑形。

（补充，既有内容保留）

（补充 2026-11-06）**“加权平均”才是主干，打分只是配角。** 全部公式的产出只是一个新向量c——它不是任何单一位置，而是所有位置的加权和。类比调色：query说“我要偏暖的灰”，α就是每种颜料的滴数（0.731滴k₁、0.269滴k₂），c是调出来的颜色。由此立刻理解两件事：

- 第09课的瓶颈怎么被拆掉：上下文不再是一张写死的便签，而是每写一个词就重新调一次、永远按需取材；
- mask为什么要放在softmax**之前**：先归一再把PAD清零，权重和就不为1，context的尺度被破坏（第五节的中文说明正是这个意思）；正确做法是把无效位置的分数先设成负无穷，softmax后自然近似0。

### 2.2 张量形状（最容易栽跟头的地方）

原文导语：这里正是每一个注意力实现第一次写都会翻车的地方。请慢慢读。

| 东西 | 形状 | 备注 |
|---|---|---|
| 编码器隐藏状态 `H` | `(T_enc, d_h)` | 如果是 BiLSTM，`d_h = 2 * d_hidden` |
| 解码器隐藏状态 `s_{t-1}` | `(d_s,)` | 一个向量 |
| 注意力分数 `e_{t,i}` | 标量 | 每个编码器位置一个 |
| 注意力权重 `α_{t,i}` | 标量 | 对所有 `i` 做 softmax 之后 |
| 上下文向量 `c_t` | `(d_h,)` | 与一个编码器状态形状相同 |

原文：**Bahdanau（加性）打分。** `e_{t,i} = v_α^T * tanh(W_a * s_{t-1} + U_a * h_i)`。

$$e_{t,i}=v_\alpha^{\top}\tanh\left(W_a\,s_{t-1}+U_a\,h_i\right)$$

公式解读：$s_{t-1}$ 是解码器上一个隐藏状态（形状 `(d_s,)`），$h_i$ 是第 $i$ 个编码器隐藏状态（形状 `(d_h,)`）。$W_a$（形状 `(d_attn, d_s)`）把查询投影到 `d_attn` 维，$U_a$（形状 `(d_attn, d_h)`）把编码器状态投影到同一个 `d_attn` 维，两者在 tanh 内相加；$\tanh$ 把每个分量压进 $(-1, 1)$；最后 $v_\alpha$（形状 `(d_attn,)`）与这个向量做内积，把整条向量压成一个标量分数 $e_{t,i}$。对 $T$ 个编码器位置各算一次，就得到 `(T_enc,)` 个分数。

原文对各个形状的说明：

- `s_{t-1}` 的形状是 `(d_s,)`，`h_i` 的形状是 `(d_h,)`。
- `W_a` 的形状是 `(d_attn, d_s)`。`U_a` 的形状是 `(d_attn, d_h)`。
- 它们在 tanh 里相加之后，形状是 `(d_attn,)`。
- `v_α` 的形状是 `(d_attn,)`。与 `v_α` 做内积就塌缩成一个标量。**这就是 `v_α` 干的事。** 它不是魔法。它就是那个把注意力维度的向量变成标量分数的投影。

原文：**Luong（乘性）打分。** 三种变体：

- `dot`：`e_{t,i} = s_t^T * h_i`。要求 `d_s == d_h`。硬约束。如果你的编码器是双向的，就跳过它。
- `general`：`e_{t,i} = s_t^T * W * h_i`，其中 `W` 形状为 `(d_s, d_h)`。去掉了维度必须相等的约束。
- `concat`：本质上就是 Bahdanau 的形式。由于前两种更便宜，很少使用。

`dot` 写成公式：

$$e_{t,i}=s_t^{\top}h_i$$

公式解读：拿解码器状态 $s_t$ 直接与第 $i$ 个编码器状态 $h_i$ 做点积，一个参数都不多花。但两个向量必须一样长才能点积，这就是原课说的“硬约束 `d_s == d_h`”；双向编码器把 `d_h` 变成 `2 * d_hidden` 之后，这条约束通常不再满足，所以原课的建议是“跳过我”。

`general` 写成公式：

$$e_{t,i}=s_t^{\top}W h_i$$

公式解读：在点积中间插入一个可学习矩阵 $W$（形状 `(d_s, d_h)`）：先把 $h_i$ 映射到 `d_s` 维，再与 $s_t$ 做点积。这样就不再要求 `d_s == d_h`，代价只是多一个 $W$——这就是原课说的“去掉了维度相等的约束”。

原文：**一个值得点名的 Bahdanau / Luong 陷阱。** Bahdanau 用的是 `s_{t-1}`（生成当前词*之前*的解码器状态）。Luong 用的是 `s_t`（生成*之后*的状态）。把两者弄混会产生微妙地错误的梯度，而且极难调试。挑一篇论文，然后坚持它的约定。

（原文插图 `attention-heatmap`：展示注意力权重的对齐热图——行是解码器输出位置、列是编码器位置，格子的深浅表示该解码步分配给该源位置的权重大小，可以直观看出对齐关系。）

（补充，既有内容保留）

令H形状(T_enc,d_h)，query=s形状(d_s)。加性打分：
$$e_i=v_a^\top\tanh(W_as+U_ah_i),\quad \alpha=\operatorname{softmax}(e),\quad c=\sum_i\alpha_i h_i$$
W_a为(d_attn,d_s)，U_a为(d_attn,d_h)，v_a为(d_attn,)。加性内部表示逐位置相加，投影后从d_attn压为一个标量。

（补充，既有内容保留）

（补充 2026-11-06）**这个公式逐块拆开读。** s是“我现在要找什么”，h_i是“源句第i个位置”；但两者维度可能不同、即使相同也不宜直接比，所以各乘一个矩阵（W_a、U_a）都投到d_attn维的“谈判桌”上相加，tanh把数值压进±1防止打分爆炸，最后v_aᵀ把整桌信息压成一个标量——第i个位置的分数。三样东西各司其职：

- W_a／U_a管“各自带什么特征上桌”；
- tanh管稳数值；
- v_a管“桌上信息怎么合成一个分”。

对照0.3：点积打分是q·k一步出分，加性打分是先投影、再相加、再压缩——多花参数换来“维度不匹配也能打分”和一点非线性。softmax那行与第03课2.3的softmax是同一个函数：一列分数→一组和为1的权重，e的指数放大分差（0.94对0.24约四倍的分差，权重是0.464对0.231约两倍）。最后一行c=Σα_i h_i就是0.3的加权平均行。

（补充，既有内容保留）

dot直接H@s，要求d_s=d_h；general用W把维度接起来，W为(d_s,d_h)。双向encoder不意味着一定不能dot：若decoder状态维度匹配或增加投影，同样可用。

（补充，既有内容保留）

（补充 2026-11-06）**三种打分对照表。** 打分函数回答“query和key有多匹配”，三条路线：

| 打分 | 公式 | 参数量 | 适用 |
|---|---|---|---|
| dot | sᵀh | 0 | 要求d_s=d_h，最便宜 |
| general | sᵀWh | d_s×d_h | 维度不匹配时用W接桥 |
| additive | vᵀtanh(Ws+Uh) | 最多 | 非线性、最灵活，也最贵 |

Luong论文的结论（原课参考）：多数任务上乘性与加性精度相当、代码短得多——正文4.2每版只有三行，这就是“Luong的论文一炮而红”的原因。两个延伸：

- 双向encoder把d_h撑成2×d_hidden后dot不再直接可用，要么general接桥、要么把decoder状态投影过去；
- “不能dot”是维度约束，不是能力判决。

（补充，既有内容保留）

（补充 2026-11-06）**Bahdanau与Luong的时间下标。** 打分用的解码器状态一个取“写词前”（s_(t−1)，Bahdanau：先看再看写）、一个取“写词后”（s_t，Luong：先写再回头核对）。两套都能工作，但实现里混用会产生方向微妙错误的梯度、极难调试——原课Ship It把它列为新手第一大坑。读2014～2017年的论文（含很多经典复现）前，先确认它用的是哪套约定。

（补充，既有内容保留）

Q是查询，K用于打分，V用于汇总。cross-attention来自不同序列；self-attention来自同一序列的不同投影。Transformer常用softmax(QKᵀ/√d_k)V，并需位置表示、多头与其他层，不能把二者说成只是换字母。

（补充，既有内容保留）

（补充 2026-11-06）**从经典注意力到Transformer的一步之遥。** 把0.3的机制换一套记号：query排成矩阵Q，key排成K，分数不再逐个算而是QKᵀ一次算完——softmax(QKᵀ)V就是“所有查询同时对所有键做一遍0.3”。真正的概念跳跃只有两个，其余都是工程件：

- /√d_k是数值稳定件：维度大时点积的方差随之变大，softmax会被个别大分数垄断，除以√d_k把方差压回去（经典注意力维度小，常省略）；
- self-attention把Q/K/V换成同一序列的三份不同投影（“自己问自己”，K与V从此分离，呼应第03课两表的角色分工）；
- 多头把d维切成几段并行各做各的，有的头看语法、有的头看主题；
- 再剩下的（位置编码、残差、层归一化）是组装——所以原课说从Bahdanau到scaled dot-product“大部分是记号问题”。

（补充，既有内容保留）

（补充 2026-11-06）**对齐图不是解释。** 权重和为1、能画成热图，“高亮=看这里”的诱惑很大；但Jain & Wallace（2019）指出：某些任务里把注意力权重换成别的分布，预测可以不变。权重是计算的一部分，不是因果证据：

- 报“模型关注了X”需要消融或反事实检验（第七节第1条的出处）；
- 调试形状、看对齐趋势可用它，写结论不能只靠它；
- 这条边界在第13课RAG里会再次出现：引用存在不等于引用支持。

### 2.3 用一个小例子把概念串起来（补充）

点积示例3个score为0.94、0.52、0.24，softmax约为0.464、0.305、0.231，总和1。context不是选第一个向量，而是三个encoder向量按权重加权和。Q/K用于决定看哪里，V提供被聚合内容；真实模型由可学习投影得到它们，不应把Q/K/V想成三个独立文本文件。

## 三、操作前准备

原文 Build It 一节开头没有单独的导语或安装说明，直接进入 Step 1；下面保留旧有的环境准备内容（补充，既有内容保留）。

NumPy用于手写单样本注意力；PyTorch用于多头例子：
~~~bash
python -m pip install numpy torch
~~~
这里的手写函数没有batch维，不能直接把(B,T,H)张量塞进去。先核对单样本，再扩展batch与mask。

先激活你已有的 WSL Python 虚拟环境；下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行，含外部数据、预训练模型或服务调用的片段需先满足本节条件。

## 四、Build It：原课分步代码与中文讲解

### 4.1 第 1 步：加性注意力

原文导语：原文标题为“Step 1: additive (Bahdanau) attention”（第 1 步：加性（Bahdanau）注意力），标题后直接给出代码，没有代码前的说明文字。

（补充，既有内容保留）

projected_dec为(d_attn,)，projected_enc为(T,d_attn)；广播将同一query投影加到所有位置。scores/weights为(T,)，context为(d_h,)。softmax先减最大值提高稳定性，作用轴是全部源位置。合法广播是设计的一部分，不是一律禁用。

~~~python
import numpy as np


# 单样本输入，广播query投影后对源位置softmax。
def additive_attention(decoder_state, encoder_states, W_a, U_a, v_a):
    projected_dec = W_a @ decoder_state
    projected_enc = encoder_states @ U_a.T
    combined = np.tanh(projected_enc + projected_dec)
    scores = combined @ v_a
    weights = softmax(scores)
    context = weights @ encoder_states
    return context, weights


# 向量版本稳定化；未提供mask、空输入和batch处理。
def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()
~~~

原文：对照上面的表格检查你的形状。`encoder_states` 的形状是 `(T_enc, d_h)`。`projected_enc` 的形状是 `(T_enc, d_attn)`。`projected_dec` 的形状是 `(d_attn,)`，而且会广播。`combined` 的形状是 `(T_enc, d_attn)`。`scores` 的形状是 `(T_enc,)`。`weights` 的形状是 `(T_enc,)`。`context` 的形状是 `(d_h,)`。搞定，可以发了。

### 4.2 第 2 步：Luong点积与general

原文导语：原文标题为“Step 2: Luong dot and general”（第 2 步：Luong 的 dot 与 general），标题后直接给出代码，没有代码前的说明文字。

（补充，既有内容保留）

dot需要query与状态末维匹配；general先W.T@s得到(d_h,)。原代码返回(context,weights)，不要把顺序接反。此处没有除√d，保留经典注意力形式，与Transformer缩放版本区分。

~~~python
# query末维必须与encoder_states末维一致。
def dot_attention(decoder_state, encoder_states):
    scores = encoder_states @ decoder_state
    weights = softmax(scores)
    return weights @ encoder_states, weights


# W形状为d_s×d_h，先映射query再与源状态打分。
def general_attention(decoder_state, encoder_states, W):
    projected = W.T @ decoder_state
    scores = encoder_states @ projected
    weights = softmax(scores)
    return weights @ encoder_states, weights
~~~

原文：每个只要三行。这就是 Luong 的论文能落地（landed）的原因。在多数任务上准确率相同，代码却少得多。

### 4.3 第 3 步：数值例子

原文导语：给定三个编码器状态（大致对应“cat”“sat”“mat”）和一个与第一个最对齐的解码器状态，注意力分布会集中在位置 0 上。如果解码器状态移动到与最后一个对齐，注意力就移到位置 2。上下文向量跟着走。

（补充，既有内容保留）

三个源向量和query得到分数[0.94,0.52,0.24]，softmax约[0.464,0.305,0.231]。这是数学可核对的例子，不需要训练。移动query后检查分布是否移动，但不要把权重最高等同于模型真正的因果推理。

~~~python
H = np.array([
    [1.0, 0.0, 0.2],
    [0.5, 0.5, 0.1],
    [0.1, 0.9, 0.3],
])

s_close_to_cat = np.array([0.9, 0.1, 0.2])
ctx, w = dot_attention(s_close_to_cat, H)
print("weights:", w.round(3))
~~~

~~~text
weights: [0.464 0.305 0.231]
~~~

原文：第一行胜出。然后把解码器状态挪到更靠近第三个编码器状态的位置，看权重跟着移动。就是这些。注意力就是显式的对齐。

### 4.4 第 4 步：连接到Transformer

原文导语：把上面的语言翻译成 Q/K/V：

- **查询（Query）** = 解码器状态 `s_{t-1}`
- **键（Key）** = 编码器状态（我们拿它来打分）
- **值（Value）** = 编码器状态（我们给它加权并求和）

原文：在经典注意力里，键和值是同一个东西。自注意力把两者分开：你可以用同一序列自己查询自己，而 K 与 V 使用不同的可学习投影。多头注意力用不同的可学习投影并行地跑这一套。Transformer 把整个阶段堆叠很多次，并丢掉 RNN。

原文：数学是一样的。形状是一样的。从 Bahdanau 注意力到缩放点积注意力（scaled dot-product attention）的教学跳跃，大部分只是记号问题。

（补充，既有内容保留）

原课用decoder为Q、encoder为K/V建立cross-attention直觉，再讨论self与multi-head。Bahdanau前态、Luong后态的时间下标要与具体架构保持一致，不能只改变量名就保证实现正确。

## 五、把代码运行起来：补充入口与检查

NumPy定义完成后做以下补充测试（本次仅做独立标量数学核对，未安装NumPy）：
~~~python
ctx, weights = dot_attention(s_close_to_cat, H)
assert weights.shape == (3,)
assert ctx.shape == (3,)
assert np.allclose(weights.sum(), 1.0)
assert np.allclose(ctx, weights @ H)
W = np.eye(3)
ctx2, weights2 = general_attention(s_close_to_cat, H, W)
assert np.allclose(ctx, ctx2)
~~~
若加入padding mask，应在softmax前把无效位置设为负无穷，并明确“全被屏蔽”的行如何处理，否则可能NaN。只在softmax后把PAD权重清零而不重归一化，会改变context尺度。

## 六、Use It：使用现成工具

原文导语：PyTorch 和 TensorFlow 都直接内置了注意力。

（补充，既有内容保留）

MultiheadAttention例子输入Q为(2,5,128)，K/V为(2,10,128)。默认返回平均各头的weights，形状(2,5,10)，不是(2,8,5,10)；若要逐头权重需另设参数。输出投影回128维，不能只凭它称整个模块就是完整Transformer层。batch_first与mask约定应参照实际库版本。

~~~python
import torch
import torch.nn as nn

mha = nn.MultiheadAttention(embed_dim=128, num_heads=8, batch_first=True)
query = torch.randn(2, 5, 128)
key = torch.randn(2, 10, 128)
value = torch.randn(2, 10, 128)

output, weights = mha(query, key, value)
print(output.shape, weights.shape)
~~~

~~~text
torch.Size([2, 5, 128]) torch.Size([2, 5, 10])
~~~

原文：这就是一个 Transformer 注意力层。查询是一批 5 个位置，键/值是一批 10 个位置，各自 128 维，8 个头。`output` 是新的、被上下文增强过的查询。`weights` 是那张 5×10 的对齐矩阵，你可以把它可视化。

### 6.1 经典注意力仍然重要的场合

原文：经典注意力在以下场合仍然重要：

- 教学。单头、单层、基于 RNN 的版本让每一个概念都看得见。
- 端侧（on-device）的序列任务，Transformer 装不下的地方。
- 2014—2017 年的任何论文。不了解 Bahdanau 的约定，你就会读错它。
- 机器翻译（MT）里的细粒度对齐分析。即使在 Transformer 模型上，原始注意力权重也是可解释性工具，而要读懂它们，就得知道它们到底是什么。

### 6.2 把注意力权重当解释的陷阱

原文：注意力权重看起来很好解释。它们是在各位置上加起来为 1 的权重；你可以把它们画出来；高就意味着“看了这里”。审稿人很喜欢它们。

原文：它们并不像看起来那样可解释。Jain 与 Wallace（2019）指出，在某些任务上，注意力分布可以被置换、可以被替换成任意的其他分布，而模型的预测不变。除非你做了消融或反事实检验，否则永远不要把注意力权重当作推理的证据来报告。

## 七、失败模式、原文边界与工程注意

1. attention权重不自动构成解释，需要消融或反事实检验。
2. 单样本softmax代码未处理空序列、mask或batch。
3. K/V长度需一致，Q长度可以不同；多头embed_dim应能被num_heads整除。
4. 加性/乘性效果和成本受具体配置影响，原文“相同准确率”不是保证。
5. 经典attention缓解压缩瓶颈，不意味着RNN已变成并行Transformer。
6. 原文边界（已译入 6.2）：注意力权重看起来可解释，但 Jain 与 Wallace（2019）表明，在某些任务上注意力分布可被置换或替换成任意其他分布，而模型预测不变；没有消融或反事实检验，不要把它当推理证据。
7. 原文边界（已译入 2.2）：Bahdanau 用 `s_{t-1}`（生成当前词之前的状态），Luong 用 `s_t`（生成之后的状态）；两者混用会产生微妙错误的梯度且极难调试——选一篇论文并坚持它的约定（旧条目 1 与 0.5 节问题 3 已提醒）。
8. 原文边界（已译入 8 节）：原课 Ship It 明确拒绝推荐靠静默广播掩盖形状错误的修复——“靠广播藏起来的 bug 之后会以静默的准确率下降浮出水面，这是最糟糕的一类注意力 bug”；但 4.1 与 2.2 中文说明也指出，合法且有意设计的广播（如 `projected_dec` 加到所有编码器位置）是机制的一部分，两者不矛盾：禁的是掩盖语义不匹配的隐式广播。

## 八、Ship It：本课可复用的中文检查模板

原文导语：保存为 `outputs/prompt-attention-shapes.md`：

原文中译：

- 名称（name）：`attention-shapes`；描述（description）：调试注意力实现里的形状 bug；阶段（phase）：5；课次（lesson）：10。
- 给定一个有问题的注意力实现，你要找出形状不匹配的地方。输出：
  1. 哪个矩阵形状错了。点名那个张量。
  2. 它应该是什么形状，从 `(d_s, d_h, d_attn, T_enc, T_dec, batch_size)` 推导出来。
  3. 一行修复。转置、重塑，或者做投影。
  4. 一个用来防回归的测试。典型写法：断言 `output.shape == (batch, T_dec, d_h)` 且 `weights.shape == (batch, T_dec, T_enc)`，且 `weights.sum(dim=-1)` 接近 1。
- 原文要求：拒绝推荐会静默广播的修复。靠广播藏起来的 bug 之后会以静默的准确率下降浮出水面，这是最糟糕的一类注意力 bug。
- 原文要求：遇到 Bahdanau 的困惑，坚持解码器输入是 `s_{t-1}`（步前状态）。对 Luong，是 `s_t`（步后状态）。对点积，把 query 与 key 之间的维度不匹配标为最常见的首次出错点。

（补充，既有内容保留）

下面是原课 Ship It 的中文学习版，直接保存在本篇，不另外创建输出文件。原文中的固定样本数禁令、性能保证等，只能作为待验证建议，不能当作普遍定律。

~~~markdown
给定实现，列出B、Tq、Tk、dq、dk、dv和各投影矩阵；逐行推导分数、权重和输出；检查mask轴、全mask与padding；给形状和权重和测试。只修真正的维度错误，不用reshape掩盖语义不匹配。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译：

1. （Easy）实现 `softmax` 掩码，让编码器里的填充（padding）token 得到零注意力权重。在一个含变长序列的 batch 上测试。
2. （Medium）给 Luong 的 `general` 形式加上多头注意力。把 `d_h` 拆成 `n_heads` 组，每个头各跑一遍注意力，再拼接起来。验证单头情形与你先前的实现一致。
3. （Hard）用第 09 课的玩具复制任务训练一个带 Bahdanau 注意力的 GRU 编码器-解码器。画出准确率随序列长度变化的曲线。与没有注意力的基线对比。你应该看到差距随长度增长而拉大，这证实注意力抬升了瓶颈。

（补充，既有练习与验收标准保留）

1. Easy：扩展masked softmax，在变长batch检查PAD权重为0、有效行和为1，并测试全PAD约定。
2. Medium：实现general形式的多头，说明拆分/拼接/输出投影，验证单头与基线一致。
3. Hard：给第9课GRU加入Bahdanau注意力，比较复制任务长度曲线。保持参数量、训练预算与数据划分可比较，不预写提升幅度。

## 十、术语与完成标准

原课 Key Terms 表（5 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 注意力（Attention） | “看东西” | 对一个值序列做加权平均，权重由 query-key 相似度算出来。 |
| Query、Key、Value（查询、键、值） | QKV | 三个投影：Q 负责问，K 是拿来匹配的，V 是拿来返回的。 |
| 加性注意力（Additive attention） | Bahdanau | 前馈打分：`v^T tanh(W q + U k)`。 |
| 乘性注意力（Multiplicative attention） | Luong dot / general | 分数是 `q^T k` 或 `q^T W k`。更便宜，多数任务上准确率相同。 |
| 对齐矩阵（Alignment matrix） | “那张漂亮图” | 注意力权重排成的 `(T_dec, T_enc)` 网格。读它可以看出模型关注了什么。 |

（补充，既有术语速览保留）

query/key/value：查询、匹配键、被汇总值；alignment：输出位置到源位置的权重矩阵；additive：非线性投影打分；general：双线性打分；mask：排除无效或未来位置。

完成检查：

- 能逐行推导单样本与batch形状。
- 能手算源例softmax。
- 能区分多头权重平均与逐头权重。
- 能说明注意力图不是自动解释。

## 十一、验证范围与来源许可

原课 Build It 共 4 个分段，相关代码和示例均嵌入本篇；Use It 的代码也保留。正文必要的补充入口会明确标为补充，不冒充原文代码。Python 代码做静态语法检查；含交互提示符、展示输出或占位的片段单独标识，不假装可以直接作为完整脚本运行。具体执行结果以第五节及章节导航的验证记录为准；未执行的训练、下载、外部模型/API 结果不写成实测。

2026-12-26 重写记录：按“原文完整翻译＋补充，只多不少”的规范重写本篇。补译内容：篇首补齐原课一句话导语与元信息（类型 动手构建（Build）、语言 Python、前置 第五阶段第 09 课（序列到序列模型）、时长约 45 分钟）；一节 The Problem 三段逐句全译；二节按原文 The Concept 建 2.1（`attention.svg` 插图提及、每个解码步的五步列表、加权平均段落，并把第 3 步 softmax 与第 4 步上下文向量转写为 LaTeX 公式各配解读）与 2.2（原文 `## Shapes (the thing that bites everyone)` 整节：形状表、Bahdanau 加性打分公式、Luong `dot`/`general` 公式与 `concat` 说明、Bahdanau/Luong 时间下标陷阱、`attention-heatmap` 插图提及）；四节 Build It 四个 Step 的标题与代码前后说明逐句译入（4.1 形状核对段、4.2 “三行代码”段、4.3 数值例子前后说明、4.4 Q/K/V 对照与“数学一样、形状一样”两段）；六节 Use It 导语、代码后 5×10 对齐矩阵说明、6.1“经典注意力仍有用的场合”四条、6.2“注意力权重当解释的陷阱”两段；七节续编 6—8 条原文边界（陷阱、时间下标、广播禁令）；八节 Ship It 产出 `outputs/prompt-attention-shapes.md` 的说明、四项输出与两条拒绝条款译入；九节 3 道练习完整题面（保留 Easy/Medium/Hard 标注）；十节 Key Terms 5 行完整三列表；十一节 Further Reading 4 条中译（原课文档未给中文导语，按原文条目名与破折号说明翻译）。公式解读共 5 处：2.1 softmax 权重、2.1 上下文加权和、2.2 Bahdanau 加性打分、2.2 Luong `dot`、2.2 Luong `general`；全部由原文行内文字/公式转写，未自创数字。旧内容归位：零节（0.1—0.5）整节原样；一节旧概括移至原文三段译文之后并标“（补充，既有概括保留）”；二节旧首段（含 `e_i=v_a^⊤tanh(W_as+U_ah_i)` 紧凑公式）、旧“逐块拆开读”“三种打分对照表”“时间下标”“从经典注意力到Transformer的一步之遥”“对齐图不是解释”等补充与旧“dot直接H@s…”“Q是查询…”两段概括，全部按主题归入 2.2（原课 Shapes 节）并逐段加“（补充，既有内容保留）”；旧“### 2.9 用一个小例子把概念串起来（补充）”重编号为“### 2.3”，文字与内容原样保留；三节旧环境说明原样并补一句“原文无前置说明”；四节旧说明保留在代码前、旧 `~~~python`/`~~~text` 代码块逐字保留，原文代码后解释以“原文：”补在代码之后；五节旧补充入口与断言原样；六节旧 MultiheadAttention 说明保留在代码前、旧代码块与输出块逐字保留；七节旧 1—5 条原样，续编 6—8 条；八节旧中文检查模板原样，前补原文 Ship It 中译；九节旧练习简述与验收标准原样；十节旧术语速览与完成检查原样；十一节旧验证段落与 MIT 许可块逐字保留，中间新增本重写记录与 Further Reading 中译。原 4.1—4.4 编号与旧交叉引用（0.3、0.4 中的“4.1/4.2/4.3”“第五节”“第六节”“第七节第1条”）均保持有效，无需改动。译文中出现的原课数字（89%、长度 5 与 80、128 维、5/10 位置、8 头、5×10、0.85 等）均为原课参考，不是本机实测。本次重写未运行代码、未安装依赖、未下载模型或数据，也未 commit。

原文 Further Reading 部分的中译：

- Bahdanau、Cho、Bengio（2014），《Neural Machine Translation by Jointly Learning to Align and Translate》——那篇论文本身。
- Luong、Pham、Manning（2015），《Effective Approaches to Attention-based Neural Machine Translation》——三种打分变体及其比较。
- Jain 与 Wallace（2019），《Attention is not Explanation》——可解释性方面的告诫。
- 《Dive into Deep Learning（动手学深度学习）》——“Bahdanau Attention”一章：带 PyTorch 的可运行讲解。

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
