# 23：扩散Transformer与整流流

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/23-diffusion-transformers-rectified-flow) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/23-diffusion-transformers-rectified-flow/docs/en.md)。原题：Diffusion Transformers & Rectified Flow。原文一句话导语：“U-Net 不是扩散的秘密。把它换成 transformer，把噪声日程换成一条直线流，你就一下子有了 SD3、FLUX 以及 2026 年的每一个文生图模型。”原文元信息：类型 Learn + Build；语言 Python；前置本阶段[第10课](<10：图像生成——扩散模型.md>)（扩散 DDPM）、本阶段[第14课](<14：视觉Transformer（ViT）.md>)（ViT）、第七阶段第 02 课（自注意力）；时长约 75 分钟。

## 零、初学者先读：把去噪器换成 transformer，把弯路拉直成直线

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要先有[第10课](<10：图像生成——扩散模型.md>)的 DDPM 加噪—去噪流程与噪声预测损失、[第14课](<14：视觉Transformer（ViT）.md>)的图块嵌入＋transformer 块，以及第七阶段第 02 课（自注意力）的缩放点积注意力。

### 0.1 先理解这一课在做什么

扩散模型“从噪声里擦出一张图”的做法在第 10 课学过：DDPM 用 U-Net 预测噪声，采样要跑 1000 个小步。2026 年的文生图模型把两样东西都换掉了：去噪网络不再是卷积 U-Net，而是像 ViT 一样在图块上工作的扩散 Transformer（DiT）；噪声日程不再是弯曲的随机微分方程，而是数据与噪声之间的一条直线，叫整流流（rectified flow）。网络学的东西随之变成“速度”——沿直线从干净数据指向噪声的方向 ε−x₀；采样时从纯噪声出发，用欧拉法沿反方向走 20～30 步就回到数据，蒸馏变体只要 1～4 步。条件注入改用 AdaLN（自适应层归一化），无分类器引导（CFG）照用不误。本课先看清这条技术演进线，再亲手搭一个极小的 DiT 块和一个整流流训练循环——原文说两者都在 100 行以内。

### 0.2 本课术语先翻成白话

- 扩散 Transformer（DiT，Diffusion Transformer）＝取代 U-Net 的扩散去噪器：transformer 直接在图块化的潜变量上工作
- AdaLN（自适应层归一化，adaptive layer norm）＝用条件向量预测 scale（缩放）、shift（平移）、gate（门），在 LayerNorm 之后施加；现代 DiT 的标配条件注入
- AdaLN-Zero＝把条件 MLP 的权重全初始化为 0，块一开始是恒等映射（门为 0），训练再慢慢“打开”，深网络因此更稳
- MMDiT（多模态 DiT）＝SD3 的结构：文本流与图像流各一套权重，只在联合注意力处会合
- 双流／单流（double-stream / single-stream）＝FLUX 的配方：前 N 块文本与图像分开算（双流），后面的块拼成一条序列共享权重（单流），更深也更省
- 整流流（rectified flow）＝在干净数据 x₀ 与纯噪声 ε 之间做直线插值 x_t＝(1−t)x₀＋tε，网络学速度
- 速度目标（velocity target）＝v＝ε−x₀，沿直线路径从数据指向噪声的恒定方向，也就是 dx_t/dt
- 欧拉采样器（Euler sampler）＝最简单的 ODE 积分器：每步 x ← x − dt·v，从 t＝1 的噪声走回 t＝0 的数据
- 无分类器引导（CFG，classifier-free guidance）＝训练时随机丢条件、推理时按引导尺度混合有条件与无条件预测；整流流照用
- 一致性／Turbo／schnell／LCM＝同一件事的四个名字：把多步慢模型蒸馏成 1～4 步快模型
- T5-XXL＝SD3 与 FLUX 共用的大文本编码器，单独就有 4.7B 参数（原课参考）
- 图块化／反图块化（patchify / unpatchify）＝把图像切成图块进 transformer、算完再按空间位置拼回图像

### 0.3 用小数字走一遍

算例 A：一维的直线插值与欧拉反向积分（取 x₀＝2、ε＝−2，则速度目标 v＝ε−x₀＝−2−2＝−4）。

~~~text
算例 A：x_t＝(1−t)·x₀＋t·ε，t 从 0（数据）走到 1（噪声）。
  t＝0.00 →（1−0）×2＋0×(−2)＝2.0        （干净数据）
  t＝0.25 → 0.75×2＋0.25×(−2)＝1.5−0.5＝1.0
  t＝0.50 → 0.50×2＋0.50×(−2)＝1.0−1.0＝0.0
  t＝0.75 → 0.25×2＋0.75×(−2)＝0.5−1.5＝−1.0
  t＝1.00 → 0×2＋1×(−2)＝−2.0             （纯噪声）
  反向采样（4.4 节欧拉法）：steps＝4 → dt＝1/4＝0.25，每步 x ← x − dt·v＝x − 0.25×(−4)＝x＋1：
  −2.0 → −1.0 → 0.0 → 1.0 → 2.0，4 步精确回到 x₀
  steps＝20 → dt＝0.05，每步前进 0.05×4＝0.2，20×0.2＝4.0，同样回到 2.0
  ——路径是直线且速度恒定时，欧拉法没有离散误差；真实模型的速度预测有误差、
    轨迹也不是完美直线，所以才需要 20～30 步的工程折中（2.2 节）
~~~

算例 B：TinyDiT 默认配置（image_size＝16、patch_size＝2、in_channels＝3、dim＝96、depth＝4、heads＝3）的形状链与参数量。

~~~text
算例 B：TinyDiT 的形状链。
  (N, 3, 16, 16) →图块卷积 Conv2d(3→96, 核＝2, 步长＝2)→ (N, 96, 8, 8)
  → flatten(2).transpose(1, 2) → (N, 64, 96)：图块数 (16÷2)²＝64，每块 2×2×3＝12 个数
  → 加位置参数 pos (1, 64, 96)，过 4 个 DiTBlock（形状不变）
  → norm_out → head Linear(96→12) → (N, 64, 12)
  → _unpatchify：view(N, 8, 8, 2, 2, 3) → permute → reshape → (N, 3, 16, 16)
~~~

| 部件 | 计算 | 参数 |
|---|---|---|
| 图块嵌入 patch（Conv2d 3→96，核 2） | 96×3×2×2＋96 | 1,248 |
| 位置参数 pos | 1×64×96 | 6,144 |
| time_mlp 第一层 Linear(96→192) | 96×192＋192 | 18,624 |
| time_mlp 第二层 Linear(192→96) | 192×96＋96 | 18,528 |
| 4 个 DiTBlock | 167,328×4 | 669,312 |
| 输出头 head Linear(96→12) | 96×12＋12 | 1,164 |
| norm_out 与块内 LayerNorm（无仿射参数） | 0 | 0 |
| 合计 | | 715,020 |

每个 DiTBlock 的构成（dim＝96、mlp_ratio＝4）：两个 AdaLNZero 各 27,936（Linear(96→288)＝96×288＋288；其 LayerNorm 不带仿射参数，为 0）；nn.MultiheadAttention(96, 3) 共 37,248＝in_proj 权重 3×96×96＋in_proj 偏置 3×96＋out_proj 权重 96×96＋out_proj 偏置 96；MLP 共 74,208＝Linear(96→384) 的 37,248＋Linear(384→96) 的 36,960。每块合计 27,936×2＋37,248＋74,208＝167,328。总计 715,020≈0.72M——第五节的参数量断言用的就是这个数。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按原课 Build It 的顺序读六段：第 1 步 `AdaLNZero`（从条件向量预测 scale、shift、gate，`chunk(3, dim=-1)` 拆三份）与 `DiTBlock`（两次“AdaLN 门控”的残差：先注意力、后 MLP）→ 第 2 步 `timestep_embedding`（正弦／余弦时间嵌入）与 `TinyDiT`（卷积图块嵌入＋位置参数＋N 个块＋输出头＋`_unpatchify` 拼回图像）→ 第 3 步 `rectified_flow_train_step`（随机 t、插值出 x_t、回归速度 ε−x₀）→ 第 4 步 `rectified_flow_sample`（欧拉反向积分）→ 第 5 步 `synthetic_blobs`（造合成斑块数据）。核心数据结构是张量形状：图像 `(N, 3, 16, 16)`、图块序列 `(N, 64, 96)`、条件向量 `(N, 96)`、模型输出仍是图像 `(N, 3, 16, 16)`。原文缺口：第 2 步没有 import（复用第 1 步的 `torch`／`torch.nn`），第 3 步只导入 `torch.nn.functional as F`，第 5 步导入 `numpy` 但返回值用 `torch.from_numpy`（仍依赖第 1 步），且第 5 步只给了一句文字指令、没给训练循环；Use It 第二块复用第一块的 `pipe` 变量，`prompt` 也未在第二块里定义。第五节把缺的入口和可手算断言补齐。

### 0.5 理解检查（含参考答案）

**问题1：** 整流流的训练目标是什么？它和 DDPM 的噪声预测损失差在哪？

**参考答案：** 目标是速度 ε−x₀——沿直线插值 x_t＝(1−t)x₀＋tε 从干净数据指向噪声的方向，损失仍是 MSE。与第 10 课的噪声预测损失“结构相同、目标不同”：DDPM 预测噪声 ε，整流流预测速度；速度直接就是“下一步往哪走”，所以采样时能沿反方向大步积分。

**问题2：** AdaLNZero 的 MLP 权重全初始化为零，网络还能训练起来吗？

**参考答案：** 能。初始时 scale＝shift＝gate＝0，norm(x)×(1＋0)＋0 就是 norm(x)，残差分支乘 gate＝0 后整块退化为恒等映射 x→x。但反向传播的梯度不为零（残差分支的梯度正比于注意力／MLP 的输出，偏置路径也直接连着损失），训练会把块从恒等映射逐步推开。这种“零初始化＋门控”正是它能显著稳定深层 transformer 扩散模型的原因。

**问题3：** 为什么整流流 20 步采样就够，DDPM 却要 1000 步？CFG 还需要吗？

**参考答案：** 整流流把数据与噪声之间规划成一条直线，ODE 轨迹弯曲小，网络学的是沿直线的恒定速度；欧拉法每步沿速度走 dt，轨迹越直离散误差越小（0.3 算例 A 里速度恒定时 4 步就精确到达）。DDPM 的前向是逐步加噪的 SDE、反向是另一个 SDE，路径弯曲，只能用很多小步。CFG 与采样器无关——整流流改的是采样器，不是条件注入：训练时以 10% 的概率丢文本、推理时混合有条件与无条件预测，整流流照用，典型引导尺度 3.5～5。

能答上这三问，再看下面的图、公式与代码就顺了。

---

## 一、这一课解决什么问题？

第 10 课用 U-Net 去噪器搭了一个 DDPM。那套配方统治了 2020～2023 年：U-Net＋β 日程＋噪声预测损失。它产出了 Stable Diffusion 1.5、2.1 和 DALL-E 2。

2026 年每一个最先进的文生图模型都已经越过了它。Stable Diffusion 3、FLUX、SD4、Z-Image、Qwen-Image、Hunyuan-Image——没有一个用 U-Net。它们用扩散 Transformer（DiT）。SD3 和 FLUX 还把 DDPM 的噪声日程换成了整流流（rectified flow），把从噪声到数据的路径拉直，从而在一致性或蒸馏变体上实现 1～4 步推理。

这次转变之所以重要，是因为它正是基于扩散的图像生成变得可控、提示词准确（SD3／SD4 解决了文字渲染）、并且生产级快速的原因。理解 DiT＋整流流，就是理解 2026 年的生成图像技术栈。

原课学习目标（Learning Objectives）的翻译：

- 追踪从 U-Net DDPM（第 10 课）到扩散 Transformer（DiT）、MMDiT（SD3）、以及单流＋双流 DiT（FLUX）的演进。
- 解释整流流：为什么噪声与数据之间的直线轨迹能让模型用 20 步而不是 1000 步完成采样。
- 实现一个极小的 DiT 块和一个整流流训练循环，两者都在 100 行以内。
- 按架构、参数量与许可证区分模型变体（SD3、FLUX.1-dev、FLUX.1-schnell、Z-Image、Qwen-Image）。

原文 The Problem 的收尾句兼作概念总结：理解 DiT＋整流流，就是理解 2026 年的生成图像技术栈。

## 二、核心概念与推导

### 2.1 从 U-Net 到 transformer

```mermaid
flowchart LR
    subgraph UNET["DDPM U-Net（2020）"]
        U1["卷积编码器"] --> U2["卷积瓶颈"] --> U3["卷积解码器"]
    end
    subgraph DIT["DiT（2023）"]
        D1["图块嵌入"] --> D2["Transformer 块"] --> D3["反图块化"]
    end
    subgraph MMDIT["MMDiT（SD3，2024）"]
        M1["文本流"] --> M3["联合注意力<br/>（每种模态各自一套权重）"]
        M2["图像流"] --> M3
    end
    subgraph FLUX["FLUX（2024）"]
        F1["双流块<br/>（文本＋图像分开）"] --> F2["单流块<br/>（拼接＋共享权重）"]
    end
    classDef backbone fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef joint fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef hybrid fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class U1,U2,U3,D1,D2,D3 backbone
    class M1,M2,M3 joint
    class F1,F2 hybrid
```

（对应原文 mermaid 图翻译重画：蓝色＝U-Net 与 DiT 两代“单主干”去噪器，黄色＝MMDiT 的双流＋联合注意力，绿色＝FLUX 的先双流后单流；原文用 style 给四个子图分别上灰／蓝／黄／绿底色，本笔记按节点归组改为三色 classDef，无跨子图虚线。）读图说明：四条链从左到右排开——2020 年 U-Net 的卷积“编码器→瓶颈→解码器”，2023 年 DiT 的“图块嵌入→transformer 块→反图块化”，2024 年 SD3 的 MMDiT（文本流与图像流各自带权重、汇入同一次联合注意力），2024 年 FLUX 的“双流块→单流块”。看点是“分与合”的演化：U-Net 与 DiT 是单主干，MMDiT 全程双流，FLUX 则先分后合。

- **DiT**（Peebles & Xie，2023）——把 U-Net 换成一个在潜空间图块上工作的类 ViT transformer。条件经自适应层归一化（AdaLN）注入。
- **MMDiT**（SD3，Esser 等，2024）——两条流：文本与图像 token 各自一套权重，共享一次联合注意力。
- **FLUX**（Black Forest Labs，2024）——前 N 个块像 SD3 一样是双流，后面的块把序列拼接起来共享权重（单流），以便在更深的网络上保持效率。
- **Z-Image**（2025）——一个 6B 参数的高效单流 DiT，挑战“不惜一切代价堆规模”。

### 2.2 用一段话讲清整流流

DDPM 把前向过程定义为一个带噪的 SDE（随机微分方程），`x_t` 被逐步加噪、越弄越坏。学到的反向过程是第二个 SDE，要靠 1000 个小步求解。

整流流（rectified flow）则在干净数据与纯噪声之间定义一条**直线**插值：

$$x_t = (1 - t) \, x_0 + t \, \epsilon, \qquad t \in [0, 1]$$

公式解读：$x_0$ 是干净数据（图像），$\epsilon$ 是纯噪声，$t\in[0,1]$ 是时间变量——$t=0$ 时整式只剩 $x_0$（纯数据），$t=1$ 时只剩 $\epsilon$（纯噪声）；中间每个 $x_t$ 都是两端的加权平均，所以轨迹是一条笔直的线段。把 $x_t$ 对 $t$ 求导，方向恰好就是原文的速度目标 `epsilon - x_0`——训练与采样都围绕它展开。

训练一个网络去预测速度 `v_theta(x_t, t) = epsilon - x_0`——即沿着从干净数据到噪声的直线路径的前进方向（`dx_t/dt`）。采样时，你把这个速度反向积分，一步步从噪声走向数据。这样得到的 ODE（常微分方程）离直线近得多，所以采样所需的积分步数少得多。

SD3 把这一目标称为**整流流匹配（Rectified Flow Matching）**。FLUX、Z-Image 以及 2026 年的大多数模型都用同一个目标。典型推理是 20～30 步欧拉法（确定性），对比旧 DDPM 体系里的 50＋ 步 DDIM。蒸馏／turbo／schnell／LCM 变体把它进一步降到 1～4 步。

补充：为什么“直”就能省步数——欧拉法每步沿当前速度走一小段直线，轨迹弯曲越厉害、每一步切线近似就越差；整流流把整条轨迹近似拉直，同样的步长下误差小得多（0.3 算例 A 是它的极限情形：速度恒定时任意步数都精确）。

### 2.3 AdaLN 条件注入

DiT 通过**自适应层归一化（adaptive layer norm）** 对时间步与类别／文本做条件注入：从条件向量预测 `scale` 和 `shift`，并在 LayerNorm 之后施加。这比 U-Net 里的 FiLM 式调制干净得多，也是每个现代 DiT 的默认做法。

原文此处配有一个无语言标注的围栏示意图，翻译如下：

~~~text
条件（cond） → MLP →（scale 缩放、shift 平移、gate 门）
norm(x) × (1 + scale) + shift，然后残差相加时 × gate
~~~

补充核对：正文只提到预测 scale 与 shift，而上面的示意图与第 1 步的 `AdaLNZero` 代码还多预测一个 gate（门），用它乘在残差分支上——第 1 步把三个量一次预测出来。FiLM（逐特征线性调制）同样做逐通道的缩放＋平移；这里说“更干净”，指 AdaLN 去掉了 LayerNorm 自带的仿射参数，把条件注入（scale／shift）与残差门控（gate）统一成条件 MLP 的一次输出。

### 2.4 SD3 与 FLUX 的文本编码器

- **SD3** 用三个文本编码器：两个 CLIP 模型＋T5-XXL。三者的嵌入拼接后，作为文本条件送进图像流。
- **FLUX** 用一个 CLIP-L＋T5-XXL。
- **Qwen-Image／Z-Image** 的变体用自家与基础大模型对齐的文本编码器。

文本编码器是 SD3／FLUX 比 SD1.5 更会“理解”提示词的一大原因。光 T5-XXL 就有 4.7B 参数。

### 2.5 无分类器引导仍然成立

整流流改的是采样器，不是条件注入。无分类器引导（训练时以 10% 的概率丢弃文本，推理时把有条件预测与无条件预测混合）在整流流上以完全相同的方式工作。2026 年多数模型用 3.5～5 的引导尺度——比 SD1.5 的 7.5 低，因为整流流模型默认就更紧地遵循提示词。

### 2.6 一致性、Turbo、Schnell、LCM

四个名字，同一个想法：把多步的慢模型蒸馏成少步的快模型。

- **LCM（Latent Consistency Model，潜一致性模型）**——训练一个学生，从任意中间 `x_t` 一步直接预测最终的 `x_0`。
- **SDXL Turbo／FLUX schnell**——用对抗扩散蒸馏训练的 1～4 步模型。
- **SD Turbo**——把 OpenAI 风格的一致性模型（Consistency Models）适配到潜扩散。

任何新模型的生产服务都会同时发布一个“全质量”检查点和一个“turbo／schnell”变体。Schnell（德语“快”，Black Forest Labs 的命名惯例）1～4 步出图，能塞进实时流水线。

### 2.7 2026 年的模型版图

| 模型 | 规模 | 架构 | 许可证 |
|-------|------|--------------|---------|
| Stable Diffusion 3 Medium | 2B | MMDiT | SAI Community |
| Stable Diffusion 3.5 Large | 8B | MMDiT | SAI Community |
| FLUX.1-dev | 12B | 双流＋单流 DiT | 非商业 |
| FLUX.1-schnell | 12B | 同上，蒸馏版 | Apache 2.0 |
| FLUX.2 | — | 迭代版 FLUX.1 | 混合 |
| Z-Image | 6B | S3-DiT（可扩展单流） | 宽松 |
| Qwen-Image | 约 20B | DiT＋Qwen 文本塔 | Apache 2.0 |
| Hunyuan-Image-3.0 | 约 80B | DiT | 研究用途 |
| SD4 Turbo | 3B | DiT＋蒸馏 | SAI Commercial |

FLUX.1-schnell 是 2026 年开源默认之选。Z-Image 是效率领先者。FLUX.2 与 SD4 是当前的质量排头兵。（表中规模与许可证为原课参考，本篇未逐一核对各模型发布页。）

### 2.8 这次范式转变为什么重要

DDPM＋U-Net 曾经能用。DiT＋整流流**更好、更快、扩展得更干净**。这次转变与 NLP 里从 RNN 到 transformer 的转变如出一辙：两种架构解决的是同一个问题，但 transformer 能扩展，如今占主导。2026 年每一篇关于图像、视频或 3D 生成的论文都用 DiT 形状的去噪器，并且通常用整流流目标。U-Net DDPM 现在主要是教学价值（第 10 课）。

原文此处配有名为 cv3-rectified-flow 的插图（本笔记未收录原图）。

## 三、操作前准备

前置知识：本阶段[第10课](<10：图像生成——扩散模型.md>)的 DDPM 前向加噪、噪声预测损失与迭代采样；本阶段[第14课](<14：视觉Transformer（ViT）.md>)的图块嵌入、位置嵌入与 transformer 块；第七阶段第 02 课（自注意力）的缩放点积注意力与多头机制——本课 `DiTBlock` 里的 `nn.MultiheadAttention` 就是它。

运行环境：Windows 或 WSL 均可；Python 3.10 及以上（PyTorch 2.x 的支持范围；本机静态检查用 3.12）。Build It 需要 `torch`（含 `torch.nn`、`torch.nn.functional`）与 `numpy`；Use It 需要 `diffusers`，且原课代码写死 `.to("cuda")` 与 `torch.bfloat16`——需要 NVIDIA GPU、较大显存，并联网从 Hugging Face 下载模型权重（模型规模见 2.7 节，均为原课参考）。本篇不安装、不下载、不联网。依赖安装（按原文 import 列，按需自行执行）：

~~~bash
python -m pip install torch numpy diffusers
~~~

原文缺的导入声明（供第五节呼应）：第 1 步自带 `import torch` 与 `import torch.nn as nn`；第 2 步没有 import（复用第 1 步）；第 3 步只写 `import torch.nn.functional as F`；第 4 步用 `@torch.no_grad()`，复用第 1 步的 torch 并依赖外部传入的 `model`；第 5 步 `import numpy as np` 但返回 `torch.from_numpy(out)`（复用第 1 步的 torch），且原文只给一句文字指令“用它训练一个 TinyDiT”，没有训练循环脚本。Use It 第一块导入 `FluxPipeline`、`StableDiffusion3Pipeline` 与 `torch`；第二块复用第一块的 `pipe` 变量，`prompt` 需自行赋值。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 5 步（原文学习目标称 DiT 块与整流流训练循环都在 100 行以内），以下代码逐字转录（仅在各块首行加中文说明，不改逻辑）；五步按顺序放进同一个文件即可运行，缺的导入与入口见第五节。

### 4.1 第 1 步：带 AdaLN 的 DiT 块

原文块后说明：“`AdaLNZero` 一开始是恒等映射，因为它的 MLP 权重被初始化为零。训练会把块从恒等映射慢慢推开；这能显著稳定深层 transformer 扩散模型。”

讲解：`forward` 里 `self.mlp(cond)` 输出 `dim * 3` 维向量，`chunk(3, dim=-1)` 把它等分成 scale、shift、gate 各 `dim` 维；`unsqueeze(1)` 在 token 维补一维，广播到 `(N, L, dim)` 的序列上。`h = self.norm(x) * (1 + scale) + shift` 就是 2.3 节示意图那一行；`DiTBlock` 里两次残差分别乘 `gate1 * a` 与 `gate2 * self.mlp(h)`，把条件门控放在残差分支上。`nn.MultiheadAttention(dim, heads, batch_first=True)` 用 `h, h, h` 做自注意力（Q＝K＝V），`need_weights=False` 表示不返回注意力权重；条件张量 `cond` 形状为 `(N, cond_dim)`，在 `TinyDiT` 里是维度与 `dim` 相同的时间嵌入。`nn.init.zeros_` 把条件 MLP 的权重与偏置全置零，于是初始 scale＝shift＝gate＝0，整块退化为恒等映射。

~~~python
# 本块中文说明：带 AdaLN-Zero 条件注入的 DiT 块（自适应层归一化＋门控残差＋多头注意力＋MLP）。
import torch
import torch.nn as nn


class AdaLNZero(nn.Module):
    """
    Adaptive LayerNorm with a gate. Predicts (scale, shift, gate) from the conditioning.
    Init such that the whole block starts as identity ("zero init").
    """

    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Linear(cond_dim, dim * 3)
        nn.init.zeros_(self.mlp.weight)
        nn.init.zeros_(self.mlp.bias)

    def forward(self, x, cond):
        scale, shift, gate = self.mlp(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return h, gate.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, dim=192, heads=3, mlp_ratio=4, cond_dim=192):
        super().__init__()
        self.adaln1 = AdaLNZero(dim, cond_dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.adaln2 = AdaLNZero(dim, cond_dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x, cond):
        h, gate1 = self.adaln1(x, cond)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate1 * a
        h, gate2 = self.adaln2(x, cond)
        x = x + gate2 * self.mlp(h)
        return x
~~~

### 4.2 第 2 步：一个极小的 DiT

原文此步无说明文字，直接给代码。讲解：`timestep_embedding(t, dim)` 是正弦／余弦式嵌入——`half = dim // 2`，`freqs` 是几何级数 `exp(-log(10000) * k / half)`（k＝0…half−1），把 `t` 乘以每个频率得 `args`，再把 `sin` 与 `cos` 各 `half` 维拼成 `dim` 维（dim 为奇数时会少一维；默认 96 为偶数）。`TinyDiT` 默认 `image_size=16`、`patch_size=2`：图块数 `(16 // 2) ** 2 = 64`；`patch` 是“核大小＝步长＝2”的卷积，把 `(N, 3, 16, 16)` 变成 `(N, 96, 8, 8)`；`flatten(2).transpose(1, 2)` 变成 `(N, 64, 96)` 后加可学习位置参数 `pos`。`time_mlp` 把 96 维时间嵌入仍然映成 96 维条件向量；`for blk in self.blocks` 把 `x` 与 `t_emb` 依次送进 4 个 `DiTBlock`（注意这里 `DiTBlock(dim, heads, cond_dim=dim)` 用的是 dim＝96，不是类默认的 192）；末层 `norm_out` 与 `head` 把每个图块映回 `patch_size * patch_size * in_channels = 12` 个数，`_unpatchify` 按空间位置拼回 `(N, 3, 16, 16)`。形状链与参数量见 0.3 算例 B。

~~~python
# 本块中文说明：正弦时间嵌入与极小的 DiT 主体（图块卷积＋位置参数＋N 个 DiTBlock＋反图块化）。
def timestep_embedding(t, dim):
    import math
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class TinyDiT(nn.Module):
    def __init__(self, image_size=16, patch_size=2, in_channels=3, dim=96, depth=4, heads=3):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.pos = nn.Parameter(torch.zeros(1, self.num_patches, dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, cond_dim=dim) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.head = nn.Linear(dim, patch_size * patch_size * in_channels)

    def forward(self, x, t):
        n = x.size(0)
        x = self.patch(x)
        x = x.flatten(2).transpose(1, 2) + self.pos
        t_emb = self.time_mlp(timestep_embedding(t, self.pos.size(-1)))
        for blk in self.blocks:
            x = blk(x, t_emb)
        x = self.norm_out(x)
        x = self.head(x)
        return self._unpatchify(x, n)

    def _unpatchify(self, x, n):
        p = self.patch_size
        h = w = int(self.num_patches ** 0.5)
        x = x.view(n, h, w, p, p, -1).permute(0, 5, 1, 3, 2, 4).reshape(n, -1, h * p, w * p)
        return x
~~~

### 4.3 第 3 步：整流流训练

原文块后说明：“与 DDPM 的噪声预测损失（第 10 课）对比：结构相同，目标不同。我们不再预测噪声 `epsilon`，而是预测**速度** `epsilon - x_0`，它沿着直线插值从数据指向噪声。”

讲解：每一步对一批 `x0` 采样 `t ~ U(0, 1)`（形状 `(N,)`）与 `epsilon ~ N(0, I)`；`t[:, None, None, None]` 广播成 `(N, 1, 1, 1)`，与四维图像张量做插值 `x_t = (1 - t) x0 + t epsilon`——正是 2.2 节公式的代码版（也限定了 x0 必须是 `(N, C, H, W)` 四维）。`target_velocity = epsilon - x0` 是回归目标，`F.mse_loss` 对比网络预测与它，随后是常规的 `zero_grad`／`backward`／`step`；返回 `loss.item()`，调用方拿到的是 Python 标量。

~~~python
# 本块中文说明：整流流的一步训练——随机 t、直线插值、回归速度 epsilon − x0。
import torch.nn.functional as F

def rectified_flow_train_step(model, x0, optimizer, device):
    model.train()
    x0 = x0.to(device)
    n = x0.size(0)
    t = torch.rand(n, device=device)
    epsilon = torch.randn_like(x0)
    x_t = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * epsilon

    target_velocity = epsilon - x0
    pred_velocity = model(x_t, t)

    loss = F.mse_loss(pred_velocity, target_velocity)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
~~~

### 4.4 第 4 步：欧拉采样器

原文导语：“整流流是一个 ODE。欧拉法是最简单的解法，而且对一个训练好的整流流模型来说，20＋ 步时它几乎与高阶求解器一样准。”

讲解：`@torch.no_grad()` 关闭梯度，`model.eval()` 切推理模式；`x = torch.randn(shape)` 从标准正态噪声出发（即 t＝1 的纯噪声）；`dt = 1.0 / steps`（steps＝20 时 dt＝0.05、steps＝4 时 dt＝0.25，见 0.3 算例 A），`t = torch.ones(shape[0])` 从 t＝1 出发；循环里 `v = model(x, t)` 预测速度，`x = x - dt * v` 沿速度反方向走一步（朝 t 减小、即从噪声指向数据的方向），`t = t - dt` 同步减时间；走完 steps 次后 t 回到 0，返回 x。

~~~python
# 本块中文说明：整流流的欧拉采样器——从纯噪声出发反向积分速度场。
@torch.no_grad()
def rectified_flow_sample(model, shape, steps=20, device="cpu"):
    model.eval()
    x = torch.randn(shape, device=device)
    dt = 1.0 / steps
    t = torch.ones(shape[0], device=device)
    for _ in range(steps):
        v = model(x, t)
        x = x - dt * v
        t = t - dt
    return x
~~~

原文块后一句：“20 步。在训练好的模型上，它产生的样本可与 1000 步的 DDPM 相当。”（此句是原文对训练好的模型的说法，属原课参考，本篇未训练验证。）

### 4.5 第 5 步：端到端冒烟测试

原文块后说明：“用整流流在这个数据上训练一个 `TinyDiT`。500 步之后，采样的输出应当看起来像淡淡的彩色斑块。”

讲解：`synthetic_blobs` 默认生成 200 张 16×16 的 RGB 图——每张随机取圆心 `(cx, cy)`（两个坐标在 [4, size−4)＝[4, 12) 内均匀分布）与半径 `r ∈ [2, 4)`，用圆内掩码 `(xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2` 画一个圆盘，三个通道各赋一个 [−1, 1) 内的随机颜色，背景保持 0；`np.random.default_rng(seed)` 固定种子可复现；返回 `torch.from_numpy(out)`，即 float32 的 `(num, 3, 16, 16)`。注意：数据值域在 [−1, 1] 而初始噪声是标准正态，两者量纲并不相同——这是原课的玩具设定（见第七节第 8 条）。原文只给数据函数与文字指令，没有训练循环脚本；第五节按第 3 步的 `rectified_flow_train_step` 与第 4 步的 `rectified_flow_sample` 拼了最小入口，“500 步后像淡淡彩色斑块”为原课参考，需实际运行核对。

~~~python
# 本块中文说明：合成斑块数据集——随机圆盘、随机颜色，用于端到端冒烟测试。
import numpy as np

def synthetic_blobs(num=200, size=16, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((num, 3, size, size), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    for i in range(num):
        cx, cy = rng.uniform(4, size - 4, size=2)
        r = rng.uniform(2, 4)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        colour = rng.uniform(-1, 1, size=3)
        for c in range(3):
            out[i, c][mask] = colour[c]
    return torch.from_numpy(out)
~~~

## 五、把代码运行起来：补充入口与检查

原文 5 步代码是分开的片段：第 2 步缺 import（复用第 1 步），第 3～5 步彼此复用导入与类，第 5 步只有文字指令、没有训练循环。下面的补充入口（补充，非原课代码）把第 1～5 步按顺序放进同一个文件后，接上 `main()` 与可手算断言。**本篇不运行任何代码；标注“可手算预期”的断言由手算得出（对照 0.3 节），未执行，数值以实际运行为准。**

~~~python
# 本块中文说明：补充 main 式入口——形状、插值与参数量的可手算断言＋短训采样检查（需放在第 1～5 步代码之后；未执行）。
def main():
    # 原文分散在各块的导入（torch／torch.nn／F／numpy）此时已在文件顶部生效。

    data = synthetic_blobs(num=8, size=16, seed=0)
    # 可手算预期：8 张 16×16 RGB 图；背景为 0，色块取值在 [−1, 1]。
    assert tuple(data.shape) == (8, 3, 16, 16)
    assert float(data.min()) >= -1.0 and float(data.max()) <= 1.0

    model = TinyDiT()
    # 可手算预期（对照 0.3 算例 B）：默认配置参数量 715,020；
    # 若所用 PyTorch 版本改变 nn.MultiheadAttention 的参数布局，此断言需实际运行核对。
    assert sum(p.numel() for p in model.parameters()) == 715_020

    # 可手算预期（0.3 算例 A 的批量版）：t＝0 时 x_t＝x0，t＝1 时 x_t＝ε。
    eps = torch.randn_like(data)
    t0 = torch.zeros(8)
    t1 = torch.ones(8)
    assert torch.allclose((1 - t0[:, None, None, None]) * data + t0[:, None, None, None] * eps, data)
    assert torch.allclose((1 - t1[:, None, None, None]) * data + t1[:, None, None, None] * eps, eps)

    # 可手算预期：插值与模型输出都不改变形状，(8, 3, 16, 16) 进、(8, 3, 16, 16) 出。
    t = torch.rand(8)
    x_t = (1 - t[:, None, None, None]) * data + t[:, None, None, None] * eps
    assert tuple(model(x_t, t).shape) == (8, 3, 16, 16)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # 可手算预期：训练一步返回一个 float 标量；损失是否下降、500 步后采样
    # 是否像“淡淡的彩色斑块”，需实际运行核对（本篇未运行，不写实测数值）。
    losses = [rectified_flow_train_step(model, data, optimizer, "cpu") for _ in range(3)]
    assert all(isinstance(v, float) for v in losses)

    # 可手算预期：采样输出与输入同形；4 步欧拉不改变形状。
    samples = rectified_flow_sample(model, (8, 3, 16, 16), steps=4, device="cpu")
    assert tuple(samples.shape) == (8, 3, 16, 16)


if __name__ == "__main__":
    main()
~~~

补充检查方法：把第 1～5 步的代码块与本入口按顺序放进同一个 `.py` 文件，在装好 `torch` 与 `numpy` 的环境里运行；先核对 `synthetic_blobs` 的形状与值域、`TinyDiT` 参数量 715,020（依赖所用 PyTorch 对 `nn.MultiheadAttention` 的参数布局，需实际运行核对），再跑 3 步训练看返回值是 `float`。训练是否收敛（损失下降）、500 步后样本是否像“淡淡的彩色斑块”、20 步采样是否与 1000 步 DDPM 相当、10／20／50 步采样的差异——原文均未展示输出，需实际运行核对，本篇不写实测数值。

## 六、Use It：使用现成工具

原文正文：“要用 FLUX／SD3／Z-Image 做真实图像生成，`diffusers` 为每一个模型都提供统一的 API：”

~~~python
# 本块中文说明：用 diffusers 的 FluxPipeline 以 FLUX.1-schnell 四步生成一张图。
from diffusers import FluxPipeline, StableDiffusion3Pipeline
import torch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.bfloat16,
).to("cuda")

out = pipe(
    prompt="a golden retriever surfing a tsunami, hyperrealistic, studio lighting",
    guidance_scale=0.0,           # schnell was trained without CFG
    num_inference_steps=4,
    max_sequence_length=256,
).images[0]
out.save("surf.png")
~~~

原文正文：“三行代码。`FLUX.1-schnell` 四步出图。把模型 id 换成 `black-forest-labs/FLUX.1-dev`，即可用 CFG 在 20～30 步得到更高质量。”

原文正文：“SD3 则是：”

~~~python
# 本块中文说明：用 diffusers 的 StableDiffusion3Pipeline 生成 SD3.5 Large 图（复用上块的 pipe 变量）。
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.bfloat16,
).to("cuda")
out = pipe(prompt, guidance_scale=3.5, num_inference_steps=28).images[0]
~~~

核对声明（补充）：第一块中 `guidance_scale=0.0` 的原课注释写明 schnell 训练时没用 CFG（与 2.6 节的蒸馏路线一致）；`max_sequence_length=256` 是 T5 文本侧的长度参数（原文未解释，属 diffusers API 参数）。第二块把 `pipe` 重新赋值为 SD3.5 Large 管道，其中 `prompt` 是未定义的示例变量（第一块的提示词是内联字符串），运行前需自行赋一个字符串。两块都以 `torch.bfloat16` 加载并 `.to("cuda")`，需联网从 Hugging Face 下载权重；本篇未运行、未下载、未展示任何生成图。

## 七、失败模式、原文边界与工程注意

1. （原文）别再把 U-Net DDPM 当默认：2026 年的 SOTA 文生图模型没有一个用 U-Net，U-Net DDPM 现在主要是教学价值（第 10 课）；新项目应从 DiT＋整流流起步。
2. （原文＋补充）蒸馏变体的引导设置与全质量模型不同：FLUX.1-dev 用 CFG 在 20～30 步出高质量图，而 schnell 训练时没用 CFG，示例里 `guidance_scale=0.0`；多数 2026 模型的引导尺度是 3.5～5（低于 SD1.5 的 7.5）。给 schnell 套大引导尺度是无意义的组合。
3. （原文）许可证是硬约束：2.7 节表里 FLUX.1-dev 非商业、FLUX.1-schnell Apache 2.0、SD3 系列 SAI Community、SD4 Turbo SAI Commercial、Hunyuan-Image-3.0 研究用途；选型先过许可证（原课 Ship It 的 picker 正是为这个）。
4. （原文，原课参考）本课转述的数值——T5-XXL 4.7B、引导尺度 3.5～5 对 7.5、20～30 欧拉步对 50＋ DDIM 步、蒸馏 1～4 步、各模型参数量——都是原课说法，不是本机实测；“20 步与 1000 步 DDPM 相当”是对训练好的模型而言，需实际运行核对。
5. （补充）教学实现离 SD3／FLUX 很远：`TinyDiT` 没有文本条件（条件只有时间嵌入）、没有 VAE 潜空间编解码、没有 CFG、没有双流／单流结构，只是“图块 transformer＋速度回归”的骨架；不能拿它的收敛行为或样本质量对标生产模型。
6. （补充）原文代码缺口要拼装：第 2 步无 import、第 3～5 步复用前面的导入与类、第 5 步没有训练循环（只有文字指令）、Use It 第二块的 `prompt` 未定义；第五节的入口把前四类缺口补齐。
7. （补充）形状与设备细节：`rectified_flow_train_step` 的 `t[:, None, None, None]` 广播假定 x0 是四维 `(N, C, H, W)`；`TinyDiT` 默认 `image_size=16`，输入边长必须是 16（且 `image_size % patch_size == 0`）；训练函数只把 `x0` 搬到 `device`，模型与优化器要自己 `.to(device)`，否则跨设备报错。
8. （补充）第 5 步合成数据值域在 [−1, 1]（背景为 0），而采样起点是标准正态噪声，两者量纲不同；这是原课玩具设定，训练后样本可能出现整体偏色或亮度偏移，需实际运行核对。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单：

- `outputs/prompt-dit-model-picker.md`——在给定质量、延迟与许可证约束下，在 SD3、FLUX.1-dev、FLUX.1-schnell、Z-Image、SD4 Turbo 之间做选型。
- `outputs/skill-rectified-flow-trainer.md`——为采用 AdaLN DiT 与欧拉采样的整流流写出完整训练循环。

以上两个文件是原课列出的产出物，本笔记未生成或收录其内容；下面给出可直接复用的中文检查模板（补充）：

~~~markdown
DiT＋整流流检查模板（补充，不是原课产出原文）：

- 约束先行：质量目标、延迟预算（步数×单步耗时）、显存、许可证（SAI Community／
  非商业／Apache 2.0／研究用途）各写一行，再谈模型。
- 候选模型：SD3 Medium 2B／SD3.5 Large 8B／FLUX.1-dev 12B／FLUX.1-schnell 12B／
  FLUX.2／Z-Image 6B／Qwen-Image 约 20B／Hunyuan-Image-3.0 约 80B／SD4 Turbo 3B（原课参考）。
- 采样器与步数：整流流＋欧拉 20～30 步（确定性）；蒸馏变体 1～4 步；
  写清 guidance_scale 以及模型是否用 CFG 训练（schnell 示例为 0.0）。
- 条件注入：时间步／文本是否经 AdaLN（scale、shift、gate）；AdaLNZero 是否零初始化；
  双流／单流的块数配置写清楚。
- 整流流训练核对：回归目标是速度 ε−x0 而非噪声；t～U(0, 1)；插值 x_t＝(1−t)x0＋tε；
  MSE 损失；欧拉采样从 t＝1 积分到 t＝0。
- 形状核对：图块数＝(image_size÷patch_size)²；TinyDiT 默认 16 图、patch 2 → 64 块、
  每块 12 个数；采样输出与输入同形。
- 权重与合规：Hugging Face 模型卡的许可与使用条款；离线环境先缓存权重。
- 数值标注：未实际运行的数字一律标“原课参考”或“需实际运行核对”。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 在上面的合成斑块数据集上把 TinyDiT 训练 500 步。比较分别用 10、20、50 步欧拉采样得到的样本。验收标准：训练与采样脚本固定随机种子、可复现；三组样本使用同一份初始噪声以便逐对比较；如实记录 10／20／50 步下样本的变化方向（趋势不明显也照实写）；不虚构任何图像质量或数值结论（补充）。
2. **（Medium）** 增加文本条件：把一个可学习的类别嵌入拼接到时间嵌入上（按颜色划分 10 个斑块“类别”）。分别用类别 0、5、9 采样并核对颜色是否匹配。验收标准：拼接后条件向量的维度与 `cond_dim` 一致；类别 id 能从前向接口传入；类别 0、5、9 的采样主色与训练数据中对应颜色簇一致并有人工肉眼核对记录；固定种子可复现（补充）。
3. **（Hard）** 计算在同一数据上、以相同步数训练的同规模网络的整流流版本与 DDPM 版本所生成样本之间的 Fréchet 距离（FID 代理）。报告哪个收敛更快。验收标准：两版本参数量、数据、训练步数、随机种子完全一致；用同一特征提取器计算特征并报告距离随训练步数的曲线，写明这是 FID 代理而非标准 FID；“谁收敛更快”的结论附曲线或表格支撑（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|------|----------------|----------------------|
| DiT | “扩散 transformer” | 取代 U-Net 成为扩散去噪器的 transformer；在图块化的潜变量上工作 |
| AdaLN | “自适应层归一化” | 通过 LayerNorm 之后施加的可学习 scale、shift、gate 做时间步／文本条件注入；每个现代 DiT 的标配 |
| MMDiT | “多模态 DiT（SD3）” | 文本与图像 token 各用一套权重流，共享一次联合自注意力 |
| 单流／双流（Single-stream / double-stream） | “FLUX 的技巧” | 前 $N$ 个块双流（每种模态独立权重），后面的块单流（拼接＋共享权重），为了效率 |
| 整流流（Rectified flow） | “直线噪声到数据” | 数据与噪声之间的线性插值；网络预测速度；推理所需的 ODE 步数更少 |
| 速度目标（Velocity target） | “epsilon − x_0” | 整流流里的回归目标；从干净数据指向噪声 |
| CFG 引导（CFG guidance） | “无分类器引导” | 混合有条件与无条件预测；整流流模型仍在使用 |
| Schnell／turbo／LCM | “1～4 步蒸馏” | 从全质量模型蒸馏出的少步数变体；生产级实时 |

完成检查：

- 能按顺序讲出 U-Net → DiT → MMDiT → FLUX 的演进，并说出每一代各改了什么。
- 能手算直线插值 x_t 在若干 t 处的值与速度 ε−x₀，并解释“直线路径＋恒定速度”为什么让欧拉法少量步数就够（0.3 算例 A）。
- 能写出整流流一步训练在做什么（随机 t、插值、目标 ε−x₀、MSE），并与第 10 课的噪声预测损失对照。
- 能解释 AdaLN／AdaLNZero 的三个输出（scale、shift、gate）以及零初始化为何能稳定深层训练。
- 能手写欧拉采样的更新式 x ← x − dt·v，并说明方向为什么是从 t＝1 走向 t＝0。
- 能手算 TinyDiT 默认配置的图块数 64 与参数量 715,020（0.3 算例 B）。
- 能按架构、参数量、许可证为给定约束选模型，并说出 CFG 在整流流里为何照用、典型引导尺度是多少。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为新笔记，按新标准从头撰写，只读取原文与规则，未改动仓库其他文件。原文内容全译情况：Learning Objectives 4 条；The Problem 3 段；The Concept 8 个小节（2.1 从 U-Net 到 transformer、2.2 用一段话讲清整流流、2.3 AdaLN 条件注入、2.4 SD3 与 FLUX 的文本编码器、2.5 无分类器引导仍然成立、2.6 一致性、Turbo、Schnell、LCM、2.7 2026 年的模型版图、2.8 这次范式转变为什么重要）；Build It 5 步（5 个 python 块）；Use It 1 句导语＋FLUX 代码块＋2 句正文＋1 句导语＋SD3 代码块；Ship It 2 个产出；Exercises 3 题（Easy／Medium／Hard 标签按原文直译保留）；Key Terms 8 个术语；Further Reading 6 条。译入并重画 mermaid 图 1 张（2.1；原文用 style 给 4 个子图分别上灰／蓝／黄／绿底色，本笔记按“单主干／双流／混合”归组改为三色 classDef 节点上色，无跨子图虚线）。原文 math 公式块 1 个（2.2 的直线插值），转为显示公式并逐字粘贴 LaTeX、配 1 段公式解读；行内公式 1 处（Key Terms 表中的 $N$）按规则原样保留。原文无语言围栏块 1 个（2.3 的 AdaLN 示意）转为 ~~~text 并翻译英文标注。原文 1 处 figure 引用（2.8 的 cv3-rectified-flow）按规则保留提及、未收录原图。原文缺依赖：Build It 第 2 步无 import、第 3～5 步复用第 1 步与彼此的导入、第 5 步无训练循环入口、Use It 第二块的 prompt 与 pipe 复用第一块，已在第三节说明并在第五节补 main 式入口与可手算断言。与原文对不上的勘误：无；补充核对 2 处——2.3 的正文只说预测 scale 与 shift，而原文示意图与第 1 步代码还预测 gate；2.2 的小节标题叫“一段话”，实际原文该小节共 3 段文字加 1 个公式，本笔记照实全译。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

静态检查结果（2026-12-29，临时脚本 `p4check_23_check.py` 存于 `C:\Users\FTS5S40\AppData\Local\Temp\opencode`）：

- 原文计数对照：Learning Objectives 4／4，The Problem 3 段／3，概念小节 8／8，Build It 步数 5／5，mermaid 图 1／1，figure 1／1（cv3-rectified-flow，仅保留提及），math 块 1／1（转为显示公式＋公式解读；行内 $ 1 处保留），原文 python 块 7／7，无语言围栏块 1／1（转为 ~~~text），练习题 3／3，Key Terms 8 行／8，Further Reading 6／6。
- 围栏代码块：原文 7 个 python 块在笔记中逐字存在（去掉首行中文说明后比对通过）；笔记 python 块共 8 个（原文逐字转录 7 个＋第五节补充入口 1 个）；`~~~text` 块共 4 个（原文 1 个＋0.3 节算例 2 个＋MIT 许可 1 个）；`~~~bash` 块 1 个；`~~~markdown` 模板 1 个；mermaid 围栏 1 个。
- ast.parse：正文 8 个 python 块全部通过静态语法检查。
- 引号检查：围栏外、行内代码外无半角直引号与直角引号。
- 标题结构：零～十一全部在位；0.1–0.5、2.1–2.8、4.1–4.5 编号连续。
- 未运行任何代码；手算断言与“需实际运行核对”的标注见第五节。

原文 Further Reading 部分的中译：

- [Scalable Diffusion Models with Transformers (Peebles & Xie, 2023)](https://arxiv.org/abs/2212.09748)——DiT 论文。
- [Scaling Rectified Flow Transformers (Esser et al., SD3 论文)](https://arxiv.org/abs/2403.03206)——MMDiT 与规模化整流流。
- [FLUX.1 model card and technical report (Black Forest Labs)](https://huggingface.co/black-forest-labs/FLUX.1-dev)——双流＋单流的细节。
- [Z-Image: Efficient Image Generation Foundation Model (2025)](https://arxiv.org/html/2511.22699v1)——6B 的单流 DiT。
- [Elucidating the Design Space of Diffusion (Karras et al., 2022)](https://arxiv.org/abs/2206.00364)——每一个扩散设计取舍的参考。
- [Latent Consistency Models (Luo et al., 2023)](https://arxiv.org/abs/2310.04378)——LCM-LoRA 如何给你 4 步推理。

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
