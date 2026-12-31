# 09：图像生成——GAN

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/09-image-generation-gans) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/09-image-generation-gans/docs/en.md)。原题：Image Generation — GANs。原文一句话导语：“GAN 是两个神经网络在一个固定的博弈中。一个负责画，一个负责评。它们一起进步，直到画出来的东西骗过评论者。”原文元信息：类型 Build；语言 Python；前置 本阶段第 03 课（CNN）、第三阶段第 06 课（优化器）、第三阶段第 07 课（正则化）；时长约 75 分钟。

## 零、初学者先读：一个画、一个挑刺，两个网络互相逼着进步

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。可先回看[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)的卷积与转置卷积形状直觉；本课 Build It 只依赖 PyTorch 与 NumPy。

### 0.1 先理解这一课在做什么

这一课让两个网络互相较劲：生成器 G 把一串随机噪声变成图像，判别器 D 看图后给出“这张图有多像真的”的分数。G 的目标是骗过 D，D 的目标是拆穿 G；用 D 的判断当损失去训练 G，就等于让网络自己学出一个“像不像真的”的标准，而不是拿逐像素误差去比较。理论上这个博弈的终点是生成分布与真实分布重合，D 对真假都只能给出 0.5。难点全在训练：G 的原始损失早期梯度会消失，两个网络还会陷入模式崩塌、判别器碾压或来回振荡，所以本课要学三个稳定技巧——非饱和损失、谱归一化、TTUR。最后亲手写一个 DCGAN，在合成的圆形图像上从零走一遍。

### 0.2 本课术语先翻成白话

- 生成器（generator，G）＝把一串随机噪声变成一张图像的神经网络，本课用转置卷积逐层放大
- 判别器（discriminator，D）＝看一张图、输出“它有多像真实图像”的神经网络，本质是二分类器
- 噪声向量（noise vector，z）＝从标准正态分布采样的 64 维随机数，是生成的起点
- 极小极大博弈（minimax game）＝G 想把 D 的准确率拉低、D 想把它拉高的对抗训练框架
- 均衡（equilibrium）＝$p_G = p_{\text{data}}$、D 对真假都只能输出 0.5、生成分布与真实分布重合的理想终点
- 非饱和损失（non-saturating loss）＝把 G 的损失从 $\log(1-D(G(z)))$ 改成 $-\log D(G(z))$，D 把假图判得很低时仍有大梯度
- 梯度消失（vanishing gradients）＝梯度小到几乎为零，参数几乎不更新；本课主要指训练早期 G 学不动
- 模式崩塌（mode collapse）＝G 只会生成少数几种能骗过 D 的样本，覆盖不了整个数据分布
- 振荡（oscillation）＝G 和 D 来回互赢，损失剧烈摆动却始终不收敛
- 转置卷积（transposed convolution）＝`ConvTranspose2d`，把特征图的边长放大，本课用它从 1×1 生成 32×32
- 批归一化（batch normalization，BN）＝按批统计量标准化中间激活；采样时必须切到 eval 模式改用运行统计量
- 谱归一化（spectral normalization，SN）＝对卷积权重做归一化，把每层 Lipschitz 常数约束在 1 以内，防止 D 过陡
- TTUR（two-timescale update rule，双时间尺度更新规则）＝让 D 的学习率比 G 高 2～4 倍，稳定对抗训练
- FID（Fréchet Inception Distance，弗雷歇 Inception 距离）＝真实图与生成图的 Inception-v3 特征分布之间的距离，越低越好

### 0.3 用小数字走一遍

~~~text
例 1：逐层空间尺寸（对照 4.1／4.2 节，feat=32 时通道数写在括号里）

生成器 G（输入 z：64×1×1；ConvTranspose2d 用 (H−1)×s − 2p ＋ k）：
  第 1 层 k=4, s=1, p=0：(1−1)×1 − 0 ＋ 4 ＝ 4
      → 4×4（feat×4 ＝ 32×4 ＝ 128 通道）
  第 2 层 k=4, s=2, p=1：(4−1)×2 − 2 ＋ 4 ＝ 8
      → 8×8（feat×2 ＝ 64 通道）
  第 3 层 同参数：(8−1)×2 − 2 ＋ 4 ＝ 16 → 16×16（feat ＝ 32 通道）
  第 4 层 同参数：(16−1)×2 − 2 ＋ 4 ＝ 32 → 32×32（3 通道，经 tanh）
  形状汇总：64×1×1 → 128×4×4 → 64×8×8 → 32×16×16 → 3×32×32

判别器 D（输入 3×32×32；Conv2d 用 ⌊(H＋2p−k)/s⌋＋1）：
  前 3 层 k=4, s=2, p=1：H_out ＝ ⌊(H＋2−4)/2⌋＋1 ＝ H/2
      32 → 16 → 8 → 4；通道 3 → 32 → 64 → 128
  最后 1 层 k=4, s=1, p=0：⌊(4−4)/1⌋＋1 ＝ 1 → 1×1（1 通道）
  输出经 view(-1) 成为每图 1 个 logit。

例 2：损失数值（对照 2.3 节与 4.3 节，BCE-with-logits）
  sigmoid(0) ＝ 0.5；logit＝0 时，目标为 1 或目标为 0 的
  BCE-with-logits 都等于 log 2 ≈ 0.6931。
  D 步：d_real 与 d_fake 的 logit 都为 0 → L_D ＝ 0.6931＋0.6931 ＝ 1.3863
  G 步：目标 1、logit 为 0 → L_G ＝ 0.6931

  logit ＝ −2（D 很确定是假）：σ(−2) ＝ 1/(1＋e²) ≈ 0.1192
  G 非饱和损失 −log σ(−2) ＝ log(1＋e²) ≈ 2.1269（大，梯度有信息量）
  原式饱和项 log(1 − σ(−2)) ＝ −log(1＋e^(−2)) ≈ −0.1269（贴近 0）

例 3：批次数（对照 4.4 节）
  2000 张图、batch_size=64 → 2000 ＝ 64×31＋16
  每 epoch 有 31 个 64 张的批次＋1 个 16 张的尾批 ＝ 32 步；
  10 个 epoch 共 32×10 ＝ 320 步。
~~~

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按原课顺序读六块代码：第 1 步 `Generator`（4 个 `ConvTranspose2d` 把 64×1×1 噪声放大到 3×32×32）→ 第 2 步 `Discriminator`（4 个 `Conv2d` 把 3×32×32 压成每图 1 个 logit）→ 第 3 步 `train_step`（先更新 D 一次、再更新 G 一次）→ 第 4 步 `synthetic_images` 与训练循环（合成圆形数据、Adam、10 个 epoch）→ 第 5 步 `sample`（切 eval、把 [-1, 1] 映到 [0, 1]）→ 第 6 步 `build_sn_discriminator`（谱归一化判别器）。核心数据结构是张量：`z` 形状 (B, 64)；`real` 与 `G(z)` 形状 (B, 3, 32, 32)、取值在 [−1, 1]；`D(...)` 输出形状 (B,) 的 logit（`build_sn_discriminator` 则输出 (B, 1, 1, 1)）；`loss_d.item()`、`loss_g.item()` 是 Python float。原文缺的导入与衔接：只有第 1 步导入了 `torch` 与 `torch.nn as nn`、第 3 步导入了 `torch.nn.functional as F`、第 4 步导入了 `DataLoader`／`TensorDataset`／`numpy`、第 6 步导入了 `spectral_norm`；第 2、5、6 步单独粘贴会缺 `nn` 或 `torch`，第 3 步用到 `torch.ones_like` 也依赖第 1 步的 `torch`。此外第 4 步直接依赖第 1～3 步定义的类与函数，并在模块顶层直接训练；第五节会补一个单文件入口把这些导入与执行顺序说明白。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么不能用逐像素 MSE 当作图像生成的损失？

**参考答案：** MSE 需要一个“正确”的目标像素去比较；而生成没有唯一的正确答案，只有一个想模仿的分布。最小化逐像素误差会把许多可能的输出平均掉，得到模糊的平均图像，而不是逼真的样本。GAN 的突破就是学一个损失：用判别器区分真假，再用它的判断推动生成器。

**问题2：** D 步里为什么必须写 `G(z).detach()`？

**参考答案：** 更新 D 时，D 只应该学“怎么分辨真假”，不该把梯度传回 G。`detach()` 让 `G(z)` 脱离计算图，`loss_d.backward()` 就不会更新 G 的参数；忘了它意味着你在用 D 的损失顺便训练 G，是原文点名的经典初学者 bug。到了 G 步，再重新前向计算 `D(G(z))`，让梯度经过 D 流回 G。

**问题3：** 生成器的损失为什么从 `log(1 - D(G(z)))` 改成 `−log D(G(z))`？

**参考答案：** 训练早期 D 很容易看出假图，`D(G(z))` 接近 0，原式 `log(1 - D(G(z)))` 贴近 0、对 G 的梯度很小，G 学不动。翻转成 `−log D(G(z))` 后，`D(G(z))` 越小损失越大、梯度越有信息量。0.3 节例 2 的数字：logit＝−2 时原式饱和项约 −0.1269，非饱和损失约 2.1269。

能答上这三问，再看下面的公式与代码就顺了。

---

## 一、这一课解决什么问题？

分类教网络把图像映射到标签。生成把问题反过来：采样出看起来像来自同一分布的新图像。没有可以拿来做差分的“正确”输出；只有一个你想模仿的分布。

标准损失函数（MSE、交叉熵）无法衡量“这个样本是否来自真实分布”。最小化逐像素误差产生的是模糊的平均值，而不是逼真的样本。突破在于把损失也学出来：训练第二个网络，它的工作是分辨真假，再用它的判断去推动生成器。

GAN（Goodfellow 等人，2014）定义了这个框架。到 2018 年，StyleGAN 已经能生成与照片难以区分的 1024×1024 人脸。扩散模型此后在质量和可控性上坐上了头把交椅，但所有让扩散模型实用的技巧——归一化选择、潜在空间、特征损失——最初都是在 GAN 上被理解的。

原课学习目标（Learning Objectives）的翻译：

- 解释生成器与判别器之间的极小极大博弈，以及为什么均衡对应 $p_{\text{model}} = p_{\text{data}}$。
- 用 PyTorch 实现一个 DCGAN，并在 60 行以内让它生成连贯的 32×32 合成图像。
- 用三个标准技巧稳定 GAN 训练：非饱和损失、谱归一化、TTUR（two-timescale update rule，双时间尺度更新规则）。
- 读懂训练曲线，区分健康收敛与模式崩塌、振荡、判别器完全获胜。

原文卷首的概念总结句：“GAN 是两个神经网络在一个固定的博弈中。一个负责画，一个负责评。它们一起进步，直到画出来的东西骗过评论者。”

## 二、核心概念与推导

### 2.1 两个网络

原文用一张流程图给出两个网络的数据流：

```mermaid
flowchart LR
    Z["z ~ N(0, I)<br/>噪声"] --> G["生成器 G<br/>转置卷积"]
    G --> FAKE["假图像"]
    REAL["真图像"] --> D["判别器 D<br/>卷积分类器"]
    FAKE --> D
    D --> OUT["P(真实)"]
    classDef noiseFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef critFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class Z,G noiseFill
    class REAL,FAKE,D critFill
    class OUT outFill
```

（对应原文 mermaid 图翻译重画：原文用 `style` 指令给 G、D、OUT 上色，本笔记统一为三色 `classDef`；蓝色＝噪声与生成器 G，黄色＝真实／假图像与判别器 D，绿色＝输出的“为真概率” P(真实)。）读图说明：噪声向量 z 经生成器 G 变成假图像；判别器 D 同时接收真实图像与假图像，为每张图输出一个“是真实图像”的概率。G 想把这个概率推高（骗过 D），D 想把它判对（真图高、假图低），2.2 节的博弈就是围绕这个输出展开的。

**生成器** G 接收一个噪声向量 `z`，输出一张图像。**判别器** D 接收一张图像，输出一个标量：这张图像为真的概率。

### 2.2 博弈

G 想让 D 判断错。D 想判断对。形式化地：

$$\min_G \max_D \; \mathbb{E}_x[\log D(x)] + \mathbb{E}_z[\log(1 - D(G(z)))]$$

公式解读：外层是 $\min_G$ 与 $\max_D$ 的对抗——G 选参数去最小化、D 选参数去最大化同一个目标。第一项 $\mathbb{E}_x[\log D(x)]$ 是 D 给真实图像打的概率的对数均值，D 想让它高（接近 0）；第二项 $\mathbb{E}_z[\log(1 - D(G(z)))]$ 是 D 判生成图像为假的概率的对数均值，D 想让它高（即把 $D(G(z))$ 压低到 0 附近），而 G 想让它低（即把 $D(G(z))$ 推高到 1，让 $1 - D(G(z)) \to 0$、对数为负得很大）。一减一拉，G 与 D 就绑在同一个目标上。

从右往左读：D 在最大化对真实图像（`log D(real)`）和假图像（`log (1 - D(fake))`）的判断准确度。G 在最小化 D 对假图像的准确度——它想让 `D(G(z))` 很高。

Goodfellow 证明了：这个极小极大博弈存在一个全局均衡，满足 `p_G = p_data`，D 在所有地方都输出 0.5，生成分布与真实分布之间的 Jensen-Shannon 散度为零。难就难在怎么走到那里。

（补充核对：学习目标写的是 $p_{\text{model}} = p_{\text{data}}$，这里与术语表写的是 $p_G = p_{\text{data}}$，两者指同一个生成分布，原文两处记号不同，本篇照录。）

### 2.3 非饱和损失

上面的形式数值上不稳定。训练早期，每个假样本的 `D(G(z))` 都接近 0，所以 `log(1 - D(G(z)))` 对 G 的梯度会消失。修复办法：翻转 G 的损失。

$$\begin{aligned}
L_D &= -\mathbb{E}_x[\log D(x)] - \mathbb{E}_z[\log(1 - D(G(z)))] \\
L_G &= -\mathbb{E}_z[\log D(G(z))] \qquad \text{（非饱和）}
\end{aligned}$$

公式解读：$L_D$ 是判别器的损失，把 2.2 节目标里 D 要最大化的两项取负号变成要最小化的损失——“真图判 1、假图判 0”的二元交叉熵，代码里用 `binary_cross_entropy_with_logits` 实现。$L_G$ 是生成器的非饱和损失：不再最小化 $\log(1 - D(G(z)))$，而是最小化 $-\log D(G(z))$，也就是最大化 D 把假图判为真的概率。当 `D(G(z))` 接近 0 时，$-\log D(G(z))$ 会变得很大、梯度有信息量；而原来的 $\log(1 - D(G(z)))$ 贴近 0、几乎不给 G 推动力。两者的博弈均衡相同，但后者的数值行为好得多。

现在，当 `D(G(z))` 接近 0 时，G 的损失很大、梯度有信息量。每个现代 GAN 都用这个变体训练。

### 2.4 DCGAN 架构规则

Radford、Metz、Chintala（2015）把多年失败实验提炼成五条让 GAN 训练稳定的规则：

1. 在两个网络里都用步长卷积（strided convs）替换池化。
2. 生成器和判别器都使用批归一化，但 G 的输出和 D 的输入除外。
3. 更深的架构中去掉全连接层。
4. G 除输出层外所有层用 ReLU；输出层用 tanh，把输出落在 [-1, 1]。
5. D 的所有层都用 LeakyReLU（`negative_slope=0.2`）。

每个现代基于卷积的 GAN（StyleGAN、BigGAN、GigaGAN）仍然从这些规则出发，再一块一块地替换部件。

### 2.5 失败模式及其特征

原文用一张流程图把三种失败模式与它们在训练曲线上的签名对应起来：

```mermaid
flowchart LR
    M1["模式崩塌<br/>G 只产出一组<br/>很窄的输出"] --> S1["D 损失低，<br/>G 损失振荡，<br/>样本多样性下降"]
    M2["梯度消失<br/>D 完全获胜"] --> S2["D 准确率约 100%，<br/>G 损失巨大且几乎不动"]
    M3["振荡<br/>G 与 D 不停<br/>互相交换胜利"] --> S3["两个损失剧烈摆动，<br/>没有下降趋势"]
    classDef collapseFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef vanishFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef oscFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class M1,S1 collapseFill
    class M2,S2 vanishFill
    class M3,S3 oscFill
```

（对应原文 mermaid 图翻译重画：原文用 `style` 指令给三个失败模式节点上红色，本笔记统一为三色 `classDef`，并把三种失败模式按行区分颜色；蓝色＝模式崩塌这一行，黄色＝梯度消失／判别器完全获胜这一行，绿色＝振荡这一行。颜色只用来区分三种失败模式，不代表健康程度。）读图说明：每一行左边是训练中出了什么问题，右边是你在训练曲线上会看到的签名；下面三条要点给出各自的修复方向。

- **模式崩塌（mode collapse）**：G 找到一个能骗过 D 的图像，然后只产生这一张。修复：加入小批量判别（minibatch discrimination）、谱归一化，或标签条件化（label-conditioning）。
- **判别器获胜（discriminator wins）**：D 变得太强太快，G 的梯度消失。修复：缩小 D、降低 D 的学习率，或对真实标签做标签平滑（label smoothing）。
- **振荡（oscillation）**：两个网络互相赢来赢去，却始终无法接近均衡。修复：TTUR（D 学得比 G 快 2～4 倍），或改用 Wasserstein 损失。

### 2.6 评估

GAN 没有标准答案，那你怎么知道它们在正常工作？

- **样本检查（Sample inspection）**——每个 epoch 结束时直接看 64 个样本。没有商量余地。
- **FID（Fréchet Inception Distance，弗雷歇 Inception 距离）**——真实集合与生成集合的 Inception-v3 特征分布之间的距离。越低越好。社区标准。
- **Inception Score（IS，Inception 分数）**——更老、更脆弱；优先用 FID。
- **生成模型的精确率／召回率（Precision/Recall for generative models）**——分别衡量质量（精确率）和覆盖度（召回率）。比单看 FID 信息量更大。

对于小规模的合成数据训练，样本检查就足够了。

（补充：FID 比较的是两组图像在 Inception-v3 特征空间里的分布，而不是逐像素比较；它的计算细节本课不展开，原文也没有给代码，Use It 提到的 `torch_fidelity` 可以代算。）

原文此处配有名为 cv-gan-image 的插图（本笔记未收录原图）。

## 三、操作前准备

前置知识：本阶段第 03 课（CNN）的卷积与转置卷积形状直觉；第三阶段第 06 课（优化器）的 Adam 与 `betas`（一阶／二阶动量）；第三阶段第 07 课（正则化）中关于稳定训练的基本概念。图像通道与值域可回看[第01课](<01：图像基础——像素、通道与颜色空间.md>)，批归一化与卷积层细节回看[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)。

运行环境：Windows 与 WSL 均可；Python 版本随所安装的 PyTorch 发行版而定，建议 Python 3.9 以上（补充）。依赖按原文 import 汇总：`torch`、`torch.nn`、`torch.nn.functional`、`torch.utils.data` 的 `DataLoader` 与 `TensorDataset`、`torch.nn.utils` 的 `spectral_norm`、`numpy`。第 4 步在 CUDA 可用时用 GPU，否则用 CPU；CPU 也能跑这个 32×32 的小玩具。原文没有给安装命令，下面按需补充：

~~~bash
# 本块中文说明：补充安装本课依赖（原文未给安装命令，未执行）。
python -m pip install torch numpy
~~~

先激活你已有的 WSL Python 虚拟环境；上文安装命令只供你按需执行，本次没有替你安装或运行任何代码。Use It 提到的 `torch_fidelity` 需另行安装（可选，原文未给命令），本课 Build It 不需要下载预训练模型。

原文缺的导入声明（供第五节呼应）：第 1 步块导入了 `torch` 与 `torch.nn as nn`；第 2 步块使用 `nn.Module`／`nn.Sequential`，单独粘贴缺 `import torch.nn as nn`；第 3 步块只导入 `torch.nn.functional as F`，却调用 `torch.ones_like`／`torch.zeros_like`，单独粘贴缺 `import torch`；第 4 步块自带 `DataLoader`／`TensorDataset`／`numpy` 导入，但依赖第 1～3 步的 `torch`、`Generator`、`Discriminator`、`train_step`，并在模块顶层直接开始训练；第 5 步块用 `@torch.no_grad()`，单独粘贴缺 `import torch`；第 6 步块只导入 `spectral_norm`，用 `nn.Sequential` 等，单独粘贴缺 `import torch.nn as nn`。按顺序放在同一文件里即可互相衔接，第五节给出单文件入口与导入补齐。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 6 个步骤、6 个 python 代码块；Use It 没有代码块，所以原文 python 块共 6 个。以下代码逐字转录（原文块之间的导入与顺序依赖见第三节，补齐方式见第五节）。

### 4.1 第 1 步：生成器

原文导语：“一个小型 DCGAN 生成器：接收 64 维噪声，产出 32×32 图像。”

~~~python
# 本块中文说明：定义把 64 维噪声放大成 32×32 图像的 DCGAN 生成器。
import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim=64, img_channels=3, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, feat * 4, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(feat * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat * 4, feat * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat * 2, feat, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat, img_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))
~~~

原文说明：“四层转置卷积，每层都是 `kernel_size=4, stride=2, padding=1`，因此能把空间尺寸干净地翻倍。输出经 tanh 落在 [-1, 1]。”核对（补充，勘误）：第一层实际写的是 `stride=1, padding=0`（把 1×1 变成 4×4），后三层才是 `stride=2, padding=1`（每层边长翻倍：4→8→16→32）；若四层都按 `stride=2, padding=1` 算，1×1 会依次走到 2×2、4×4、8×8、16×16，得不到 32×32。逐层尺寸见 0.3 节例 1。

### 4.2 第 2 步：判别器

原文导语：“生成器的镜像。LeakyReLU、步长卷积，最后以一个标量 logit 结束。”

~~~python
# 本块中文说明：定义把 32×32 图像压成每图一个 logit 的 DCGAN 判别器。
class Discriminator(nn.Module):
    def __init__(self, img_channels=3, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, feat, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat, feat * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat * 2, feat * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat * 4, 1, kernel_size=4, stride=1, padding=0),
        )

    def forward(self, x):
        return self.net(x).view(-1)
~~~

原文说明：“最后一个卷积把 4×4 的特征图压成 1×1。每张图像输出一个标量；只在计算损失时才套 sigmoid。”补充：`forward` 里的 `.view(-1)` 把 (B, 1, 1, 1) 摊平成 (B,)，所以 `D(real)` 是一维的 logit 张量；损失函数用 `binary_cross_entropy_with_logits`（0.3 节例 2 的数值就是按它算的）。形状核对见 0.3 节例 1：32→16→8→4→1。

### 4.3 第 3 步：训练步

原文导语：“交替进行：每个批次先更新 D 一次，再更新 G 一次。”

~~~python
# 本块中文说明：单个批次的 GAN 训练步，先更新 D 再更新 G。
import torch.nn.functional as F

def train_step(G, D, real, z, opt_g, opt_d, device):
    real = real.to(device)
    bs = real.size(0)

    # D step
    opt_d.zero_grad()
    d_real = D(real)
    d_fake = D(G(z).detach())
    loss_d = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
              + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
    loss_d.backward()
    opt_d.step()

    # G step
    opt_g.zero_grad()
    d_fake = D(G(z))
    loss_g = F.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
    loss_g.backward()
    opt_g.step()

    return loss_d.item(), loss_g.item()
~~~

原文说明：“D 步里的 `G(z).detach()` 至关重要：我们不希望在更新 D 时有梯度流入 G。忘了这一点是最经典的初学者 bug。”补充核对：① `bs = real.size(0)` 赋值后没有用到；② D 步的 `d_fake` 先 detach 再送入 D，G 步重新前向计算了一次 `D(G(z))`，所以 G 的梯度只来自 G 步；③ `z` 没有在函数内 `.to(device)`，由调用方在第 4 步创建时放到 `device`；④ D 步的两项对应 2.3 节的 $L_D$（真图目标 1、假图目标 0），G 步对应 $L_G$（假图目标 1，非饱和）。`torch.ones_like` 依赖第 1 步的 `import torch`。

### 4.4 第 4 步：在合成图形上跑完整训练循环

原文只给代码、没有导语：

~~~python
# 本块中文说明：生成合成圆形数据并用 DataLoader 训练 DCGAN 10 个 epoch。
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

def synthetic_images(num=2000, size=32, seed=0):
    rng = np.random.default_rng(seed)
    imgs = np.zeros((num, 3, size, size), dtype=np.float32) - 1.0
    for i in range(num):
        r = rng.uniform(6, 12)
        cx, cy = rng.uniform(r, size - r, size=2)
        yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        color = rng.uniform(-0.5, 1.0, size=3)
        for c in range(3):
            imgs[i, c][mask] = color[c]
    return torch.from_numpy(imgs)

device = "cuda" if torch.cuda.is_available() else "cpu"
data = synthetic_images()
loader = DataLoader(TensorDataset(data), batch_size=64, shuffle=True)

G = Generator(z_dim=64, img_channels=3, feat=32).to(device)
D = Discriminator(img_channels=3, feat=32).to(device)
opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

for epoch in range(10):
    for (batch,) in loader:
        z = torch.randn(batch.size(0), 64, device=device)
        ld, lg = train_step(G, D, batch, z, opt_g, opt_d, device)
    print(f"epoch {epoch}  D {ld:.3f}  G {lg:.3f}")
~~~

原文说明：“`Adam(lr=2e-4, betas=(0.5, 0.999))` 是 DCGAN 的默认设置——较低的 beta1 避免动量项把对抗博弈稳定得过头。”补充核对：`synthetic_images()` 默认生成 2000 张 32×32 的 RGB 圆片图，背景为 −1，半径在 [6, 12] 均匀采样，圆心在 [r, 32−r] 内均匀采样（保证圆不越界），三通道颜色各自在 [−0.5, 1.0] 均匀采样。`TensorDataset(data)` 的每个样本是一个张量，所以循环写成 `for (batch,) in loader:`；2000＝64×31＋16，每个 epoch 有 32 个批次（最后一个批次 16 张），10 个 epoch 共 320 次 `train_step`（见 0.3 节例 3）。生成器与判别器都用 `feat=32`，比类的默认 64 小；空间尺寸与 feat 无关。`torch.from_numpy` 依赖第 1 步的 `import torch`。训练损失的具体数值取决于随机初始化与批次顺序，需实际运行核对；原文没有给出运行输出。

### 4.5 第 5 步：采样

原文只给代码、没有导语：

~~~python
# 本块中文说明：切到 eval 模式、用噪音采 16 张图并把取值范围映到 [0, 1]。
@torch.no_grad()
def sample(G, n=16, z_dim=64, device="cpu"):
    G.eval()
    z = torch.randn(n, z_dim, device=device)
    imgs = G(z)
    imgs = (imgs + 1) / 2
    return imgs.clamp(0, 1)
~~~

原文说明：“采样前一定要切到 eval 模式。对 DCGAN 来说这很重要，因为此时用的是批归一化的运行统计量（running stats），而不是当前批次的统计量。”补充：`(imgs + 1) / 2` 把 tanh 的 [−1, 1] 线性映射到 [0, 1]，`clamp(0, 1)` 兜底；`@torch.no_grad()` 让采样不建计算图；`sample` 只把 G 切到 eval，不会自动切回 train，继续训练前要手动 `G.train()`；`sample` 的默认 `device="cpu"`，若模型在 GPU 上，必须传入相同的 `device`，函数不会替你搬模型。

### 4.6 第 6 步：谱归一化

原文导语：“判别器里 BN 的即插即用替代品，保证网络是 1-Lipschitz。修复大多数‘D 赢得太狠’的失败。”

~~~python
# 本块中文说明：用谱归一化卷积构建判别器，去掉批归一化。
from torch.nn.utils import spectral_norm

def build_sn_discriminator(img_channels=3, feat=64):
    return nn.Sequential(
        spectral_norm(nn.Conv2d(img_channels, feat, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat, feat * 2, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat * 2, feat * 4, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat * 4, 1, 4, 1, 0)),
    )
~~~

原文说明：“把 `Discriminator` 换成 `build_sn_discriminator()`，往往就不需要 TTUR 技巧了。谱归一化是你能施加的最简单的单点稳健性升级。”补充核对：这个判别器去掉了批归一化，对每个卷积层的权重做谱归一化；块内没有 `forward`，返回的是 `nn.Sequential`，最后一个卷积输出形状为 (B, 1, 1, 1)，而第 2 步的 `Discriminator` 用 `.view(-1)` 输出 (B,)。`train_step` 里的 `torch.ones_like(d_real)`／`torch.zeros_like(d_fake)` 会自动匹配这个形状，BCE 对 B 个元素取平均，所以可以直接替换；若要把 logit 拿出来做别的事，记得先 `.view(-1)`。该块依赖第 1 步导入的 `nn`。

## 五、把代码运行起来：补充入口与检查

原文六块代码按顺序放在同一文件即可衔接，但块与块之间的导入依赖需要补明白（见 0.4 与第三节）。下面有两个补充块：第一个给出单文件 `main()` 入口与可手算断言；第二个给出最小训练步与采样的冒烟入口，涉及随机初始化的损失数值标为“需实际运行核对”。**本篇不运行任何代码，以下数值以实际运行为准。**

~~~python
# 本块中文说明：补充导入、单文件 main 入口与可手算断言（未执行）。
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# 同一文件中先按顺序粘贴第 1～6 步的代码（Generator、Discriminator、train_step、
# synthetic_images、sample、build_sn_discriminator）；本块只补导入与核对入口。

def main():
    # 可手算预期（对照 0.3 节例 1）：z 形状 (2, 64) → 生成器输出 (2, 3, 32, 32)。
    G = Generator(z_dim=64, img_channels=3, feat=32)
    z = torch.randn(2, 64)
    fake = G(z)
    assert tuple(fake.shape) == (2, 3, 32, 32)

    # 可手算预期：tanh 输出落在 [-1, 1]。
    assert float(fake.min()) >= -1.0 and float(fake.max()) <= 1.0

    # 可手算预期（对照 0.3 节例 1）：feat=32 时判别器每图输出 1 个 logit，形状 (2,)。
    D = Discriminator(img_channels=3, feat=32)
    assert tuple(D(fake).shape) == (2,)

    # 可手算预期：synthetic_images(num=4) 返回 (4, 3, 32, 32) 的 float32 张量；
    # 圆心至少在距边界 r 处、半径 r ≤ 12，像素 (0, 0) 到圆心的距离² ≥ 2r² > r²，必在圆外，故为背景 −1。
    data4 = synthetic_images(num=4)
    assert tuple(data4.shape) == (4, 3, 32, 32)
    assert data4.dtype == torch.float32
    assert float(data4[0, 0, 0, 0]) == -1.0

    # 可手算预期（对照 0.3 节例 3）：2000 张图、批大小 64，2000＝64×31＋16，共 32 个批次。
    loader = DataLoader(TensorDataset(synthetic_images()), batch_size=64, shuffle=True)
    assert len(loader) == 32

    # 可手算预期（对照 0.3 节例 2）：logit 全为 0 时 sigmoid 为 0.5，
    # BCE-with-logits 在目标 1 或目标 0 下都等于 ln 2 ≈ 0.6931。
    zero_logits = torch.zeros(4)
    bce_one = F.binary_cross_entropy_with_logits(zero_logits, torch.ones(4))
    bce_zero = F.binary_cross_entropy_with_logits(zero_logits, torch.zeros(4))
    assert abs(float(bce_one) - math.log(2)) < 1e-6
    assert abs(float(bce_zero) - math.log(2)) < 1e-6
    # 可手算预期：D 在 d_real、d_fake 的 logit 全为 0 时损失 = ln 2 ＋ ln 2 = 2 ln 2 ≈ 1.3863；
    # G 在目标 1、logit 为 0 时损失 = ln 2 ≈ 0.6931。
    assert abs((float(bce_one) + float(bce_zero)) - 2 * math.log(2)) < 1e-6

    # 可手算预期：logit = −2 时 σ(−2) = 1/(1＋e²) ≈ 0.1192，
    # 非饱和 G 损失 −log σ(−2) = log(1＋e²) ≈ 2.1269。
    neg2 = torch.full((1,), -2.0)
    g_loss = F.binary_cross_entropy_with_logits(neg2, torch.ones(1))
    assert abs(float(g_loss) - math.log(1 + math.exp(2))) < 1e-5
    # 对照：原式饱和项 log(1 − σ(−2)) = −log(1＋e^(−2)) ≈ −0.1269，贴近 0。
    sat = math.log(1 - float(torch.sigmoid(neg2)))
    assert abs(sat + math.log(1 + math.exp(-2))) < 1e-5

if __name__ == "__main__":
    main()
~~~

~~~python
# 本块中文说明：补充最小训练步与采样的冒烟入口（未执行，损失数值需实际运行核对）。
def train_smoke():
    torch.manual_seed(0)
    device = "cpu"
    G = Generator(z_dim=64, img_channels=3, feat=32).to(device)
    D = Discriminator(img_channels=3, feat=32).to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    real = synthetic_images(num=8)
    z = torch.randn(8, 64, device=device)
    ld, lg = train_step(G, D, real, z, opt_g, opt_d, device)
    # 需实际运行核对：两个返回值应为 Python float；具体数值取决于随机初始化，不能手算。
    assert isinstance(ld, float) and isinstance(lg, float)
    # 可手算预期：采样 16 张，输出形状 (16, 3, 32, 32)，经映射与 clamp 后取值在 [0, 1]。
    imgs = sample(G, n=16, z_dim=64)
    assert tuple(imgs.shape) == (16, 3, 32, 32)
    assert float(imgs.min()) >= 0.0 and float(imgs.max()) <= 1.0
    # 可手算预期（对照 4.6 节）：SN 判别器末端也是 1×1，输出形状 (8, 1, 1, 1)，
    # 与 Discriminator 的 (8,) 不同；train_step 靠 ones_like/zeros_like 匹配形状。
    sn_d = build_sn_discriminator(img_channels=3, feat=32)
    assert tuple(sn_d(real).shape) == (8, 1, 1, 1)
    print(f"D loss {ld:.4f}  G loss {lg:.4f}")

if __name__ == "__main__":
    train_smoke()
~~~

补充检查方法：先跑第一块的 `main()`，确认 0.3 节的形状算例、批次数与 ln 2 损失数值都对得上；再跑第二块的 `train_smoke()`，观察打印出的 `ld`／`lg` 是否为非负数（具体值需实际运行核对），并确认谱归一化判别器的 4 维输出形状。完整训练需要实际运行 10 个 epoch（320 步），每轮保存 16 张样本观察圆的形状；到第几个 epoch 能辨认出圆，需实际运行核对，本篇没有运行、也未给出任何训练结果。

## 六、Use It：使用现成工具

对于认真的生成任务，使用预训练权重，或者改用扩散模型。两个标准库：

- `torch_fidelity` 可以在你的生成器上计算 FID／IS，而不用自己写评估代码。
- `pytorch-gan-zoo`（已停止维护）和 `StudioGAN` 提供了经过测试的 DCGAN、WGAN-GP、SN-GAN、StyleGAN 和 BigGAN 实现。

到了 2026 年，GAN 仍然是以下任务的最佳选择：实时图像生成（延迟 <10 ms）、风格迁移、需要精确控制的图像到图像翻译（Pix2Pix、CycleGAN）。扩散模型在照片级真实感和文本条件控制上胜出。

核对声明（补充）：原文 Use It 只有文字与工具清单，没有代码块，因此没有需要转录的示例代码，也没有未定义的示例变量；`torch_fidelity`、`pytorch-gan-zoo`、`StudioGAN` 都需要另行安装（原文未给安装命令，本篇未安装、未运行）。延迟 <10 ms、2018 年 StyleGAN 的 1024×1024 人脸等均为原课参考／经验说法，不是本机实测。

## 七、失败模式、原文边界与工程注意

1. 模式崩塌（原文）：G 找到一个能骗过 D 的图像就只产出这一张；术语表补充说 G 只覆盖数据分布的一小部分。识别特征见 2.5 节：D 损失低、G 损失振荡、样本多样性下降。修复：小批量判别、谱归一化、标签条件化；也可以按术语表用更大批次（补充）。
2. 判别器获胜导致梯度消失（原文）：D 太强太快，G 的梯度消失；曲线签名是 D 准确率约 100%、G 损失巨大且几乎不动。修复：缩小 D、降低 D 学习率、对真实标签做标签平滑；谱归一化是即插即用的单点升级（4.6 节给了代码，但原文 Build It 没有把标签平滑或 TTUR 写进训练循环，属于文字建议）。
3. 振荡（原文）：两个网络不停交换胜利、始终不接近均衡；两条损失剧烈摆动且没有下降趋势。修复：TTUR（D 学得比 G 快 2～4 倍）或 Wasserstein 损失；原文训练循环里 G 与 D 学习率同为 2e-4，并未启用 TTUR。
4. 忘记 `G(z).detach()`（原文点名为经典初学者 bug）：D 步的梯度会流入 G，G 被 D 的损失带着更新；到 G 步还需要重新前向计算 `D(G(z))`，不能复用 D 步那个已 detach 的张量（补充）。
5. 采样前不切 eval、采完不切回 train（原文＋补充）：DCGAN 用了批归一化，eval 模式才会用运行统计量而不是当前批次的统计量；`sample` 里有 `G.eval()`，但不会自动 `G.train()`，采样后继续训练前必须手动切回，否则 BN 统计量不再更新。`@torch.no_grad()` 负责省掉采样时的计算图。
6. 不要把 sigmoid 提前套在 D 输出上（原文＋补充）：D 输出原始 logit，原文说“只在计算损失时套 sigmoid”，而 4.3 节代码用的是 `binary_cross_entropy_with_logits`，它内部已经包含 sigmoid 与 BCE；若先自己 `torch.sigmoid` 再喂进去，会变成双重 sigmoid、梯度更易饱和，损失数值也会算错（可对照 0.3 节例 2 的 logit 数值）。
7. 评估与数值边界（原文＋补充）：GAN 没有 ground truth，小规模合成数据每个 epoch 看 64 个样本就够；FID、Inception Score、精确率／召回率各有侧重，Inception Score 更老更脆，优先 FID。原文的 StyleGAN 1024×1024、延迟 <10 ms、FID 标准等都是原课参考或经验说法，本篇未复现，正式报告要注明来源与运行条件。
8. 原文代码的边界与一处勘误（补充）：① 4.1 节块后说明称四层转置卷积都是 `stride=2, padding=1`，代码第一层实际是 `stride=1, padding=0`（见 4.1 节核对）；② 第 4 步训练循环写在模块顶层，导入或粘贴执行就会立刻训练；③ `train_step` 里的 `bs = real.size(0)` 赋值后未使用；④ `build_sn_discriminator()` 返回 `nn.Sequential`，输出为 (B, 1, 1, 1)，与 `Discriminator` 的 (B,) 不同，`train_step` 因用 `ones_like`／`zeros_like` 而兼容，外部使用需自行 `.view(-1)`；⑤ `sample` 默认 `device="cpu"`，GPU 模型需显式传同一设备。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单（两个文件）：

- `outputs/prompt-gan-training-triage.md`——一个提示词：读入一段训练曲线描述，判断失败模式（模式崩塌、D 获胜、振荡），并给出唯一一条推荐修复。
- `outputs/skill-dcgan-scaffold.md`——一个技能：根据 `z_dim`、目标 `image_size` 和 `num_channels` 写出一个 DCGAN 脚手架，包含训练循环与样本保存器。

本课可复用的中文检查模板（按本课要点整理，补充）：

~~~markdown
检查 GAN 训练方案：
1. 数据与表示：图像值域是否归一到 [-1, 1]（与生成器末端 tanh 对应）；记录数据形状 (N, C, H, W)、合成数据规模与随机种子。
2. 结构：生成器用转置卷积放大、BN＋ReLU（末端 tanh）；判别器用步长卷积缩小、LeakyReLU(0.2)，BN 不放在 D 的输入和 G 的输出；D 输出原始 logit，不提前套 sigmoid；逐层核对空间尺寸（1→4→8→16→32 与 32→16→8→4→1）。
3. 损失：D 损失 = BCE-with-logits(真图→1)＋BCE-with-logits(假图→0)；G 损失用非饱和形式 BCE-with-logits(D(G(z))→1)；D 步的 G(z).detach() 不可漏；每步 zero_grad、backward、step 的顺序正确。
4. 稳定性：记录 G／D 学习率与 betas（DCGAN 默认 lr=2e-4、betas=(0.5, 0.999)）；优先尝试谱归一化判别器；必要时启用 TTUR（D 比 G 快 2～4 倍）、标签平滑或 Wasserstein 损失。
5. 监控：每个 epoch 保存并查看 64 个样本；同时记录 D 损失、G 损失、D 准确率与样本多样性；按 2.5 节对照表判断模式崩塌、D 获胜或振荡。
6. 采样：采样前 G.eval() 与 torch.no_grad()，把输出从 [-1, 1] 映到 [0, 1] 并 clamp；采样后若要继续训练记得 G.train()；模型与噪声放在同一设备。
7. 评估与声明：小规模合成数据以样本检查为主；正式评估用 FID（如 torch_fidelity），记录库版本、样本数与参考集；原课参考数值与实际运行数值分开标注，未运行的不写成实测。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 在上面的合成圆数据集上训练 DCGAN，并在每个 epoch 结束时保存一组 16 个样本的网格。到第几个 epoch，生成的圆已经明显是圆的？验收标准：给出训练配置（轮数、batch 大小、学习率、随机种子、设备）与每轮 16 图网格的保存路径；写明判定“明显是圆的”的标准（例如目测轮廓是否闭合、有无明显形变）；具体 epoch 号需实际训练核对，本篇未运行无法给出（补充）。
2. **（Medium）** 把判别器的批归一化换成谱归一化。并排训练两个版本。哪一个收敛得更快？哪一个在三个随机种子之间的方差更低？验收标准：同一数据、同一组三个随机种子、相同超参数下对比；记录两版本每个 epoch 的 D／G 损失与 16 图样本；用可量化指标回答收敛速度（例如达到某损失阈值所需 epoch）与跨种子方差（例如固定 epoch 的 FID 或样本多样性统计），所有数值需实际运行核对（补充）。
3. **（Hard）** 实现条件 DCGAN：把类别标签喂给 G 和 D（在 G 里把 one-hot 拼到噪声上，在 D 里拼一个类别嵌入通道）。在第七课（语义分割——U-Net）的合成“圆 vs 方”数据集上训练，并通过用指定标签采样来证明类别条件化有效。验收标准：写出 G／D 输入拼接的具体维度改动与训练数据（圆、方两类标签）的来源；按指定标签分组展示样本（例如标签 0 采样出圆、标签 1 采样出方）；分类条件是否生效需实际运行核对，并说明 D 中类别嵌入是以什么形式（空间通道或其他）拼入的（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 生成器（Generator，G） | “画东西的网络” | 把噪声映射成图像；被训练来骗过判别器 |
| 判别器（Discriminator，D） | “评论者” | 二分类器；被训练来区分真实图像与生成图像 |
| 极小极大（Minimax） | “博弈” | 对 G 取最小、对 D 取最大的对抗损失；均衡为 $p_G = p_{\text{data}}$ |
| 非饱和损失（Non-saturating loss） | “数值上理智的版本” | G 的损失是 $-\log(D(G(z)))$ 而不是 $\log(1 - D(G(z)))$，以避免训练早期梯度消失 |
| 模式崩塌（Mode collapse） | “生成器只做一个东西” | G 只产出数据分布的一小部分；用谱归一化、小批量判别或更大批次修复 |
| TTUR（双时间尺度更新规则） | “两个学习率” | D 学得比 G 快，通常是 2～4 倍；稳定训练 |
| 谱归一化（Spectral norm） | “1-Lipschitz 层” | 一种权重归一化，约束每层的 Lipschitz 常数；阻止 D 变得任意陡峭 |
| FID（弗雷歇 Inception 距离） | “Fréchet Inception Distance” | 真实集合与生成集合的 Inception-v3 特征分布之间的距离；标准评估指标 |

完成检查：

- 能写出极小极大目标与非饱和损失，并解释翻转 G 的损失为何能缓解训练早期的梯度消失（可用 0.3 节 logit＝−2 的数字对照）。
- 能手算生成器与判别器逐层空间尺寸（1→4→8→16→32 与 32→16→8→4→1）以及 2000 张、batch 64 对应的 32 个批次。
- 能说出 DCGAN 五条架构规则，并指出本课代码中 G 末端 tanh、D 用 LeakyReLU(0.2)、D 输出原始 logit。
- 能画出或复述 2.1 的两个网络数据流，并解释 `G(z).detach()` 与采样前 `G.eval()` 的原因。
- 能根据 D 损失、G 损失与样本多样性区分模式崩塌、判别器获胜与振荡，并各说出一个修复方法。
- 能说明 FID、Inception Score 与精确率／召回率各自衡量什么，以及为什么小规模合成训练用样本检查就够。
- 能说出谱归一化与 TTUR 各自解决什么问题，并指出本课训练循环默认并未启用 TTUR。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为新笔记，按新标准从头撰写，只读取原文、规则与黄金参照，未改动仓库其他文件。原文内容全译情况：Learning Objectives 4 条；The Problem 3 段；The Concept 6 个小节（2.1 两个网络、2.2 博弈、2.3 非饱和损失、2.4 DCGAN 架构规则、2.5 失败模式及其特征、2.6 评估）；Build It 6 步（6 个 python 块）；Use It 整节（原文没有代码块）；Ship It 2 个产出；Exercises 3 题（Easy／Medium／Hard）；Key Terms 8 行；Further Reading 4 条。译入并重画 mermaid 图 2 张（2.1 两个网络、2.5 失败模式与签名；原文用 `style` 上色，本笔记统一为三色 `classDef`，均无跨子图虚线）；原文 2 个 `math` 块（博弈目标、非饱和损失）转为 `$$` 并各配“公式解读”1 段；原文行内公式 4 处（学习目标 1 处、Key Terms 3 处）原样保留，未提升为显示公式；原文 1 处 figure 引用（cv-gan-image）按原位置保留提及、未收录原图；原文没有无语言标注的 ASCII 示意围栏。原文 6 个 python 块逐字转录（仅加首行中文说明），跨块依赖第 1 步的 `torch`／`nn` 导入与第 4 步的顶层训练循环，已在第三、四节说明，第五节补充 2 个 python 块（单文件 `main()` 入口与最小训练冒烟入口）。勘误 1 处：4.1 节块后说明称“四层转置卷积每层都是 `kernel_size=4, stride=2, padding=1`”，但代码第一层实际为 `stride=1, padding=0`（1×1→4×4），后三层才是 `stride=2, padding=1`（每边翻倍到 32×32）；已在 4.1 节、第七节第 8 条与本记录标注，代码未改。补充核对：学习目标写 $p_{\text{model}} = p_{\text{data}}$、后文写 $p_G = p_{\text{data}}$，指同一生成分布，原文两处记号不同，照录并注明。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

静态检查结果（2026-12-29，临时脚本 p4check_09.py 与 p4check_09_math.py 存于 `C:\Users\FTS5S40\AppData\Local\Temp\opencode`）：

- 正文 python 代码块共 8 个（原文逐字转录 6 个＋第五节补充 2 个），全部通过 `ast.parse` 静态语法检查（8/8）。
- 原文 6 个 python 块与笔记中对应的 6 个块去掉首行中文说明后逐字一致（原块行数依次为 22、17、23、30、7、12，脚本逐块比对 6/6 匹配）。
- 围栏外未发现半角直引号与直角引号。
- 标题结构：零～十一全部在位；0.1–0.5、2.1–2.6、4.1–4.6 编号连续；mermaid 图 2 张均含三色 classDef、无虚线边；$$ 公式 2 处均配公式解读。
- 原文对照计数：Learning Objectives 4 条、The Problem 3 段、概念小节 6 个、Build It 6 步、mermaid 图 2 张、figure 1 处、`math` 块 2 个、原文 python 块 6 个、练习 3 题、Key Terms 8 行、Further Reading 4 条；笔记正文对应为：LO 4 条、Problem 3 段、概念小节 2.1–2.6 共 6 个、4.1–4.6 共 6 步、mermaid 2 张、figure 提及 1 处、显示公式 2 处、笔记 python 块 8 个（原文 6 个＋第五节补充 2 个）、练习 3 题、Key Terms 8 行、Further Reading 4 条。
- 0.3 节与第五节的手算数字另用算术脚本（p4check_09_math.py）复核一致：生成器逐层 1→4→8→16→32、判别器 32→16→8→4→1；若四层转置卷积都取 `stride=2, padding=1`，1×1 只会走到 16×16（印证 4.1 节勘误）；ln 2 ≈ 0.6931、2 ln 2 ≈ 1.3863、σ(−2) ≈ 0.1192、log(1＋e²) ≈ 2.1269、log(1−σ(−2)) ≈ −0.1269；2000 张、批 64 共 32 个批次、10 epoch 共 320 步。本次未运行任何原文或补充 Python 代码，未下载模型。

原文 Further Reading 部分的中译：

- [Generative Adversarial Networks (Goodfellow et al., 2014)](https://arxiv.org/abs/1406.2661)——开创这一切的论文。
- [DCGAN (Radford, Metz, Chintala, 2015)](https://arxiv.org/abs/1511.06434)——让 GAN 变得可训练的架构规则。
- [Spectral Normalization for GANs (Miyato et al., 2018)](https://arxiv.org/abs/1802.05957)——最有用的单项稳定化技巧。
- [StyleGAN3 (Karras et al., 2021)](https://arxiv.org/abs/2106.12423)——当时的 SOTA GAN；读起来像过去十年所有技巧的精选集。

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
