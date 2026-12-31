# 07：语义分割——U-Net 的编码器、解码器与跳跃连接

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/07-semantic-segmentation-unet) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/07-semantic-segmentation-unet/docs/en.md)。原题：Semantic Segmentation — U-Net。原文一句话导语：“分割就是在每个像素上做分类。U-Net 把负责下采样的编码器与负责上采样的解码器配成一对，再用跳跃连接把它们接起来，才让这件事真正可行。”原文元信息：类型 Build；语言 Python；前置 本阶段第 03 课（卷积神经网络）、本阶段第 04 课（图像分类）；时长约 75 分钟。

## 零、初学者先读：给每个像素都分一个类

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要先有[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)的卷积、池化与下采样直觉，以及[第04课](<04：图像分类.md>)的交叉熵、softmax 与类别不平衡视角。

### 0.1 先理解这一课在做什么

语义分割（semantic segmentation）要把图像里每个像素都分到一个类别：输入一张 H × W 的图，输出一张同样大小的类别图。普通卷积网络一路下采样，分辨率越压越小，类别判对了，边界却糊了；U-Net 的办法是把网络折成 U 形——编码器一路下采样拿全局上下文，解码器一路用上采样把分辨率还原，再用跳跃连接（skip connection）把编码器同分辨率的高分辨率特征直接拼给解码器。输出层是 1×1 卷积，给每个像素 C 个类别的分数（logits）。训练时用像素级交叉熵，类别极不平衡时加 Dice 损失；评估时不能只看像素准确率，要看逐类 IoU、mIoU 与 Dice。本课在 PyTorch 里从零搭一个小 U-Net，并在彩色背景的圆形／方形合成数据上端到端训练。

### 0.2 本课术语先翻成白话

- 语义分割（semantic segmentation）＝给每个像素分一个类别；同一类的两个实例（两辆车）并成一块
- 实例分割（instance segmentation）＝给每个像素标“属于哪个具体物体”，只分前景（车、人），不分天空、道路这类背景
- 全景分割（panoptic segmentation）＝语义＋实例：每个像素都有类别，每个“东西”实例还有唯一编号
- 编码器（encoder）＝一路用池化把空间分辨率减半、通道翻倍的收缩路径，负责“看懂这是哪种场景”
- 解码器（decoder）＝一路把分辨率加倍、通道减半的扩张路径，负责“把类别放回每个像素”
- 瓶颈层（bottleneck）＝U 形最底端、分辨率最低（本课默认是 H/16 × W/16）、通道最多（1024）的那一层
- 跳跃连接（skip connection）＝把编码器同一分辨率的特征图沿通道拼到解码器上，补回下采样时丢掉的细节
- 转置卷积（transposed convolution）＝可学习的上采样卷积，也叫“反卷积”；步长与核大小不整除时容易出棋盘格伪影
- 双线性上采样（bilinear upsample）＝按周围像素做平滑插值把图放大，再接一个 3×3 卷积；参数更少、伪影更少
- 像素级交叉熵（pixel-wise cross-entropy）＝对每个位置的 C 类 logits 与类别 ID 算交叉熵，再对所有位置取平均
- Dice 损失（Dice loss）＝1 − Dice；Dice＝2 × 重叠 ÷（预测总量＋真实总量），直接优化掩码重叠，对类别不平衡不敏感
- 组合损失（combined loss）＝交叉熵＋λ × Dice（λ ≈ 1）：前期靠交叉熵稳住梯度，后期靠 Dice 对准形状
- IoU／mIoU（intersection over union）＝交集 ÷ 并集；逐类算 IoU 再平均就是 mIoU
- 边界 F1（boundary F1）＝只在边界像素上算的 F1，衡量预测边界与真实边界贴得多近

### 0.3 用小数字走一遍

先看分辨率怎么被“折”下去再“放”回来。以第 3 步的演示 `base=32`、输入 1 × 3 × 256 × 256 为例：

~~~text
分辨率（输入 1 × 3 × 256 × 256，base=32）：
  编码器 32 × 256 × 256 → 64 × 128 × 128 → 128 × 64 × 64
         → 256 × 32 × 32 → 512 × 16 × 16（四次下采样，H、W 各除以 2）
  解码器 512 × 16 × 16 → … → 32 × 256 × 256（四次上采样回到原尺寸）
  1 × 1 卷积：32 → num_classes=2，输出 1 × 2 × 256 × 256

像素级交叉熵（一个像素，2 类，logits = (2, 0)，目标是第 0 类）：
  softmax = (e²/(e²+1), 1/(e²+1)) ≈ (7.389/8.389, 1/8.389) ≈ (0.8808, 0.1192)
  CE = −ln(0.8808) ≈ 0.127

4 × 4 两分类掩码：真实前景 4 格，预测前景 4 格，交集 2 格
  前景 IoU = 2 / (4 + 4 − 2) = 2/6 ≈ 0.333
  前景 Dice = 2 × 2 / (4 + 4) = 0.5，只看前景的 Dice loss = 0.5
  验算：Dice = 2 × IoU / (1 + IoU) = 2 × (1/3) / (4/3) = 0.5
  按第 4 步代码对两类取宏平均：背景交集 10 格，背景 Dice = 2 × 10 / (12 + 12) ≈ 0.833
        宏平均 Dice ≈ (0.5 + 0.833) / 2 ≈ 0.667，dice_loss ≈ 0.333
~~~

再补一个第 04 课就见过的直觉：若 100 个像素里 99 个是背景、1 个是肿瘤，模型全猜背景，像素准确率 = 99/100 = 99%，但肿瘤类的交集为 0，Dice = 0、Dice loss = 1——准确率很好看，模型却完全没用。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按原课顺序读七块代码：`DoubleConv`（第 1 步，最基础的“卷积＋BN＋ReLU”×2）→ `Down`／`Up`（第 2 步，池化下采样与双线性上采样＋拼接）→ `UNet`（第 3 步，把 1 个 inc、4 个 Down、4 个 Up 和 1×1 输出头接起来）→ `dice_loss`／`combined_loss`（第 4 步）→ `iou_per_class`（第 5 步）→ `synthetic_segmentation`／`SegDataset`（第 6 步，造数据）→ `train_one_epoch`（第 7 步，训练循环）。核心数据结构：`images` 是 (N, 64, 64, 3) 的 float32 NumPy 数组，`masks` 是 (N, 64, 64) 的 int64 数组，取值 0／1／2；`SegDataset.__getitem__` 返回 (3, 64, 64) 的 float32 图像与 (64, 64) 的 long 掩码；喂给模型的一批 `x` 是 (B, 3, H, W)，`targets` 是 (B, H, W)，模型输出 `logits` 是 (B, C, H, W)。原文缺的部件：`torch` 的导入只在第 1 步出现，`numpy` 与 `Dataset`／`DataLoader` 只在第 6 步出现；原课没有创建优化器、`DataLoader` 实例和 `device`，也没有调用 `train_one_epoch` 的入口；第 3 步末尾三行演示代码是顶层语句。第五节会补一个 main 式入口，把这些缺口说明白。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么普通 CNN 一路下采样到很小的特征图后，做不好像素级分割？

**参考答案：** 标准 CNN 为了获得全局上下文而压缩空间，边界与高频细节在编码器里被丢掉；解码器在输出像素级预测时只见过小特征图，无法准确恢复边缘位置。U-Net 的跳跃连接把编码器沿途算好的高分辨率特征直接交给解码器，同时保住上下文与细节。

**问题2：** 一张图 99% 是背景、1% 是肿瘤。模型把每个像素都预测成背景，像素准确率是多少？肿瘤类的 Dice 和 Dice loss 呢？

**参考答案：** 像素准确率 = 99/100 = 99%；肿瘤类没有任何像素被预测为正，交集为 0，Dice = 0，Dice loss = 1。所以类别极不平衡时像素准确率会骗人，要看逐类 IoU／Dice 并使用组合损失。

**问题3：** 第 2 步的 `Up` 为什么用双线性上采样而不用转置卷积？什么时候会考虑转置卷积？

**参考答案：** 双线性上采样＋3×3 卷积更平滑、参数更少、棋盘格伪影更少，是现在的默认，第一次搭 U-Net 更稳；转置卷积是可学习的上采样、历史 U-Net 的默认，步长与核大小不能整除时容易出现棋盘格伪影，想对比或复现旧结构时再用（练习 2 就是做这个替换）。

能答上这三问，再看下面的结构图与代码就顺了。

---

## 一、这一课解决什么问题？

分类每张图输出一个标签。检测每张图输出少量边界框。分割则每个像素输出一个标签。对于 H × W 的输入，输出是形状为 H × W（语义）或 H × W × N_instances（实例）的张量。这是每张图几百万个预测，而不是一个。

分割的这种结构，正是它几乎支撑所有稠密预测（dense prediction）视觉产品的原因：医学影像（肿瘤掩码）、自动驾驶（道路、车道线、障碍物）、卫星（建筑轮廓、作物边界）、文档解析（版面区域）、机器人（可抓取区域）。这些任务没有一个能靠给物体套个框解决；它们需要精确的轮廓。

架构上的难题表述起来简单，解决起来不简单：你需要网络同时看到图像的全局上下文（这是哪种场景）和局部像素细节（具体哪个像素是道路、哪个是人行道）。标准 CNN 为了获得上下文而压缩空间，结果把细节丢掉了。U-Net 就是同时拿到两者的设计。

原课学习目标（Learning Objectives）的翻译：

- 区分语义分割、实例分割与全景分割，并为给定问题选对任务。
- 在 PyTorch 中从零搭建 U-Net：编码器块、一个瓶颈层、带转置卷积的解码器，以及跳跃连接。
- 实现像素级交叉熵、Dice 损失，以及目前医学与工业分割默认使用的组合损失。
- 读懂逐类 IoU 与 Dice 指标，诊断一个差分数是来自小目标召回、边界精度，还是类别不平衡。

核对（补充）：学习目标第 2 条原文写“带转置卷积的解码器”，但第 2 步的 `Up` 块实际用的是双线性上采样＋双卷积；转置卷积版本是练习 2 的替换任务。见 2.3 节、4.2 节与第七节第 6 条。

## 二、核心概念与推导

### 2.1 语义分割、实例分割与全景分割

原文用一张图对比三种分割任务：

```mermaid
flowchart LR
    IN["输入图像"] --> SEM["语义分割<br/>（像素 → 类别）"]
    IN --> INS["实例分割<br/>（像素 → 实例 id，<br/>仅前景类）"]
    IN --> PAN["全景分割<br/>（每个像素 → 类别 ＋ id）"]
    classDef inFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef insFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef panFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class IN,SEM inFill
    class INS insFill
    class PAN panFill
```

（对应原文 mermaid 图翻译重画：原文用 `style` 指令分别给三个结果节点上色，本笔记统一为三色 `classDef`，输入节点归入蓝色。蓝色＝输入图像与语义分割，黄色＝实例分割，绿色＝全景分割。）读图说明：同一张输入图像分出三条任务路线；语义分割只回答“这个像素属于哪一类”，实例分割只在“东西（thing）”类里区分具体实例，全景分割则把每个像素的类别与每个实例的编号合在一起。

- **语义** 说“这个像素是道路，那个像素是车”。两辆挨在一起的车会并成同一块。
- **实例** 说“这个像素是 3 号车，那个像素是 5 号车”。它忽略背景类的“东西”（“stuff”指天空、道路、草地这类没有实例区分的区域）。
- **全景** 把两者统一：每个像素都得到一个类别标签，每个实例再得到唯一 id，背景类和前景类都要分割。

本课讲语义分割。下一课（Mask R-CNN）讲实例分割。

### 2.2 U-Net 的形状

原文用一张结构图给出 U-Net 的编码器—瓶颈层—解码器布局：

```mermaid
flowchart LR
    subgraph ENC["编码器（收缩路径）"]
        E1["64 通道<br/>H × W"] --> E2["128 通道<br/>H/2 × W/2"]
        E2 --> E3["256 通道<br/>H/4 × W/4"]
        E3 --> E4["512 通道<br/>H/8 × W/8"]
    end
    subgraph BOT["瓶颈层"]
        B1["1024 通道<br/>H/16 × W/16"]
    end
    subgraph DEC["解码器（扩张路径）"]
        D4["512 通道<br/>H/8 × W/8"] --> D3["256 通道<br/>H/4 × W/4"]
        D3 --> D2["128 通道<br/>H/2 × W/2"]
        D2 --> D1["64 通道<br/>H × W"]
    end
    E4 --> B1
    B1 --> D4
    E1 -->|"跳跃连接"| D1
    E2 -->|"跳跃连接"| D2
    E3 -->|"跳跃连接"| D3
    E4 -->|"跳跃连接"| D4
    D1 --> OUT["1×1 卷积<br/>类别数"]
    classDef encFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef botFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef decFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class E1,E2,E3,E4 encFill
    class B1 botFill
    class D4,D3,D2,D1,OUT decFill
```

（对应原文 mermaid 图翻译重画：原文用 `style` 指令给三个子图上色，并把跳跃连接画成标有 skip 的虚线；本笔记统一为三色 `classDef`，跨子图的虚线边改为带“跳跃连接”标签的实线箭头。蓝色＝编码器四级特征，黄色＝瓶颈层，绿色＝解码器四级特征与 1×1 输出头。）读图说明：编码器从左到右四次把空间分辨率减半、通道翻倍，瓶颈层把空间压到 H/16 × W/16、通道加到 1024；解码器反向四次把分辨率加倍、通道减半，每一条跳跃连接把编码器同分辨率的特征直接送到解码器，最后 1×1 卷积在每个像素上输出类别分数。

编码器把空间分辨率减半四次，通道数翻倍。解码器反过来：把空间分辨率加倍四次，通道数减半。跳跃连接在每一个分辨率上把编码器特征与解码器特征拼接（concatenate）起来。最后的 1×1 卷积在全分辨率上完成 `64 -> num_classes` 的映射。

为什么跳跃连接是必要的：解码器在尝试输出像素级预测时，只见过很小的特征图。没有跳跃连接，它无法准确定位边缘，因为这些信息已经在编码器里被压缩掉了。跳跃连接把编码器在下行途中算好的高分辨率特征图递给它。

（补充核对：图中的 64→1024 对应默认 `base=64`；第 3 步演示用 `base=32`，各通道数减半，瓶颈层是 512 通道。）

### 2.3 转置卷积与双线性上采样

解码器必须扩大空间尺寸。有两种选择：

- **转置卷积**（`nn.ConvTranspose2d`）——可学习的上采样。历史上 U-Net 的默认选择。如果步长与核大小不能整除，可能产生棋盘格伪影（checkerboard artifacts）。
- **双线性上采样＋3×3 卷积**——先做平滑上采样，再接一个卷积。伪影更少、参数更少，现在是现代默认做法。

两种在真实项目里都能见到。第一次做 U-Net，双线性更安全。

### 2.4 像素网格上的交叉熵

对于有 $C$ 个类别的语义分割，模型输出是 `(N, C, H, W)`。目标是 `(N, H, W)`，里面是整数类别 ID。交叉熵与分类情形完全相同，只是应用在每一个空间位置上：

$$\text{Loss} = \mathop{\mathrm{mean}}\limits_{(n, h, w)} \left[ -\log\left( \mathop{\mathrm{softmax}}(\text{logits}[n, :, h, w])[\text{target}[n, h, w]] \right) \right]$$

公式解读：外层 `mean` 的下标是 $(n, h, w)$——对批内每张图、每个空间位置都算一遍再取平均。`logits[n, :, h, w]` 取某个位置上全部 C 个类别的原始分数，先过 softmax 变成概率分布，再用中括号取出真实类别 `target[n, h, w]` 对应的那个概率，取负对数。它与第 04 课的图像分类交叉熵是同一个式子，只是把“每张图平均一次”改成“每个像素平均一次”。

PyTorch 的 `F.cross_entropy` 原生支持这种形状，不需要 reshape。

### 2.5 Dice 损失，以及为什么需要它

交叉熵对每个像素一视同仁。当某一类占满画面时，这就错了（医学影像：99% 背景、1% 肿瘤）。网络可以把所有像素都预测成背景，拿到 99% 的准确率，却仍然毫无用处。

Dice 损失通过直接优化预测掩码与真实掩码之间的重叠来解决这个问题：

$$\begin{aligned}
\mathop{\mathrm{Dice}}(p, y) &= \frac{2 \sum (p \cdot y)}{\sum p + \sum y + \epsilon} \\
\text{Dice}_{\text{loss}} &= 1 - \text{Dice}
\end{aligned}$$

公式解读：分子 $2\sum(p\cdot y)$ 是预测概率图与真实二值掩码逐像素相乘之和的两倍，完全重合时等于 $2\times$ 前景总量；分母 $\sum p + \sum y + \epsilon$ 是预测总量加真实总量，再加一个防止除以零的小常数 $\epsilon$。两者相除得到 Dice 系数，完美重合为 1、完全不重合为 0；第二行用 1 减去它，把“越大越好”的重叠变成“越小越好”的损失，只在重合完美时为 0。因为它是比值，前景再小也不改变“重合比例”的尺度——这就是它不受类别不平衡影响的原因。（补充核对：原文公式只把 $\epsilon$ 写在分母，第 4 步代码在分子与分母都加了 `eps`，见 4.4 节。）

其中 `p` 是某一类的 sigmoid／softmax 概率图，`y` 是二值真实掩码。只有当重叠完美时损失才为零。因为它是基于比值的，类别不平衡就无关紧要了。

实践中使用**组合损失**：

$$L = L_{\text{cross\_entropy}} + \lambda \cdot L_{\text{dice}} \qquad (\lambda \approx 1)$$

公式解读：组合损失就是像素级交叉熵加上 $\lambda$ 倍 Dice 损失；$\lambda$ 是两项的相对权重，原文取约 1，即两项大致同等重要。交叉熵逐像素计算、梯度稳定，负责训练早期；Dice 看整体重叠与掩码形状，负责训练后期把形状对准。

交叉熵在训练早期给出稳定的梯度；Dice 把训练后期集中在真正把掩码形状对上。这个组合是医学影像分割的默认选择，在任何类别不平衡的数据集上都很难被打败。

### 2.6 评估指标

- **像素准确率（pixel accuracy）**——预测正确的像素百分比。算起来很便宜。在类别不平衡的数据上会失效，原因与分类里的准确率相同。
- **逐类 IoU（IoU per class）**——对每个类别的掩码计算交并比；跨类别取平均就是 mIoU。
- **Dice（像素上的 F1）**——与 IoU 类似；$\text{Dice} = 2 \cdot \text{IoU} / (1 + \text{IoU})$。医学影像更偏爱 Dice，自动驾驶社区更偏爱 IoU；两者单调相关。
- **边界 F1（Boundary F1）**——衡量预测边界与真实边界有多接近，即使很小的偏移也会被惩罚。对半导体检测这类高精度任务很重要。

要报告逐类 IoU，而不只是 mIoU。当九个类都在 85% 而有一个类只有 15% 时，平均 IoU 会把这个类藏起来。

（补充：由 $\text{Dice} = 2 \cdot \text{IoU} / (1 + \text{IoU})$ 可见两者单调对应，IoU 为 1 时 Dice 为 1；0.3 节算过 IoU = 1/3 对应 Dice = 0.5。）

### 2.7 输入分辨率的权衡

U-Net 的编码器把分辨率减半四次，所以只有当输入能被 16 整除时，跳跃连接才能精确对齐。其他尺寸需要填充，或者依赖上采样块里的尺寸调整（第 2 步）。医学图像常常是 512×512 或 1024×1024。自动驾驶裁剪图是 2048×1024。U-Net 的显存开销随 `H * W * C_max` 增长，而在 1024×1024、瓶颈层 1024 通道时，单是前向传播就要用掉数 GB 显存。

两种标准绕过方法：

1. 切块（tile）——用相互重叠的 256×256 小块处理，再拼起来。
2. 把瓶颈层换成空洞卷积（dilated convolution），让空间分辨率保持得更高，同时扩大感受野（DeepLab 家族）。

对于第一个模型，256×256 输入、64 通道基的 U-Net 在 8 GB 显存上就能舒服地训练。

（原课参考数值，本笔记未复现。）

原文此处配有名为 segmentation-flood 的插图（本笔记未收录原图）。

## 三、操作前准备

前置知识：本阶段第 03 课（[卷积神经网络——从LeNet到ResNet](<03：卷积神经网络——从LeNet到ResNet.md>)）的卷积、池化、下采样与 CNN 结构；本阶段第 04 课（[图像分类](<04：图像分类.md>)）的 logits、softmax、交叉熵以及类别不平衡与混淆矩阵视角。另外需要知道 PyTorch 的 `nn.Module`、`nn.Sequential`、`torch.cat`，以及 (N, C, H, W) 张量形状记号。

运行环境：Windows 与 WSL 均可；Python 3（原课未写明版本）；PyTorch（原文用到 `@torch.no_grad()`、`Tensor.nan_to_num`、`F.interpolate`、`F.one_hot` 等接口，需较新的 1.x／2.x 版本）。依赖按原文 import 列出：Build It 需要 `torch`（含 `torch.nn`、`torch.nn.functional`、`torch.utils.data.Dataset` 与 `DataLoader`）和 `numpy`；Use It 需要 `segmentation_models_pytorch`（原文简称 smp，其 `Unet` 按 `encoder_name="resnet34"` 调用 torchvision／timm 的骨干，并会用 `encoder_weights="imagenet"` 加载预训练权重，运行时需联网或预先缓存）。原课没有给优化器，第五节的补充入口用 `torch.optim.Adam`。

安装命令（补充，只供按需执行）：

~~~bash
python -m pip install torch numpy segmentation_models_pytorch
~~~

以上命令本次没有替你执行，也没有安装或下载任何东西；`encoder_weights="imagenet"` 首次运行时会联网下载权重。

原文缺的导入与部件（供第五节呼应）：

- 第 1 步给出 `import torch`、`import torch.nn as nn`、`import torch.nn.functional as F`；第 2～5 步与第 7 步都依赖这三行，但它们只在第 1 步出现一次，单文件拼装时必须放在最前面。
- 第 6 步给出 `import numpy as np` 与 `from torch.utils.data import Dataset, DataLoader`；该块用到的 `torch` 依赖第 1 步的导入。
- 原文没有创建优化器、`DataLoader` 实例和 `device`，也没有调用 `train_one_epoch` 的训练入口；第 7 步只是训练函数本身。
- 第 3 步末尾的 `net = UNet(...)`、`x = torch.randn(...)` 与两个 `print` 是顶层演示语句，照抄会在导入时就跑一遍前向；第五节入口把它挪进 `if __name__ == "__main__":`。
- 第 3 步的 `UNet` 用到第 1、2 步的 `DoubleConv`、`Down`、`Up`，必须按顺序放进同一文件。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 7 步，按“积木 → 整体 → 损失 → 指标 → 数据 → 训练”的顺序给出一个 U-Net 迷你实现；但原课没有给优化器与串起来的入口（见第三节与第五节）。以下代码逐字转录，仅添加首行中文说明。

### 4.1 第 1 步：编码器块

原文导语：“两个带批归一化和 ReLU 的 3×3 卷积。第一个卷积改变通道数；第二个保持通道数。”

（补充：这个块既用于编码器也用于解码器，所以叫 `DoubleConv`。）

~~~python
# 本块中文说明：定义最基础的“卷积＋批归一化＋ReLU”双卷积块。
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)
~~~

这个块会在全课反复复用。`bias=False` 是因为批归一化的 β 参数已经承担了偏置的作用。

### 4.2 第 2 步：下采样块与上采样块

原文没有导语，直接给出 `Down` 与 `Up` 两个块（补充解读：`Down` ＝ 2×2 最大池化 ＋ `DoubleConv`；`Up` ＝ 双线性上采样 ＋ 空间尺寸对齐 ＋ 沿通道拼接 ＋ `DoubleConv`）。

~~~python
# 本块中文说明：定义下采样块 Down 与带跳跃连接拼接的上采样块 Up。
class Down(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_c, out_c),
        )

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_c, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)
~~~

只比较空间尺寸的形状检查（`shape[-2:]`）能处理维度不能被 16 整除的输入；安全的 `F.interpolate` 在拼接前把张量对齐。比较完整形状的话，通道数不同也会触发插值，而通道数不匹配本该是明显的报错，而不是悄悄插值。

（补充：拼接顺序是 `[skip, x]`，所以 `Up` 的输入通道数等于“跳跃连接通道数＋上采样特征通道数”；这就是第 3 步 `u1 = Up(base * 16 + base * 8, base * 8)` 里两个加数的来历。）

### 4.3 第 3 步：U-Net 本体

原文没有导语，直接给出 `UNet` 类和一段演示。

~~~python
# 本块中文说明：定义完整的 U-Net 模型，并用 base=32 演示输出形状与参数量。
class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, base=64):
        super().__init__()
        self.inc = DoubleConv(in_channels, base)
        self.d1 = Down(base, base * 2)
        self.d2 = Down(base * 2, base * 4)
        self.d3 = Down(base * 4, base * 8)
        self.d4 = Down(base * 8, base * 16)
        self.u1 = Up(base * 16 + base * 8, base * 8)
        self.u2 = Up(base * 8 + base * 4, base * 4)
        self.u3 = Up(base * 4 + base * 2, base * 2)
        self.u4 = Up(base * 2 + base, base)
        self.outc = nn.Conv2d(base, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(x1)
        x3 = self.d2(x2)
        x4 = self.d3(x3)
        x5 = self.d4(x4)
        x = self.u1(x5, x4)
        x = self.u2(x, x3)
        x = self.u3(x, x2)
        x = self.u4(x, x1)
        return self.outc(x)

net = UNet(in_channels=3, num_classes=2, base=32)
x = torch.randn(1, 3, 256, 256)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
~~~

输出形状是 `(1, 2, 256, 256)`——与输入相同的空间尺寸，`num_classes` 个通道。`base=32` 时大约 7.7M 参数。（原课参考，本笔记未复算。）

（补充：`x1` 到 `x5` 依次是 `inc` 与四个 `Down` 的输出；解码器每次把上一层输出与同分辨率编码器特征一起送进 `Up`，直到 `u4` 拼回 `x1` 的 256×256 分辨率，再由 1×1 卷积逐像素映射到 `num_classes`。）

### 4.4 第 4 步：损失

原文没有导语，直接给出 Dice 损失与组合损失。

~~~python
# 本块中文说明：实现按类宏平均的 Dice 损失与“交叉熵＋Dice”组合损失。
def dice_loss(logits, targets, num_classes, eps=1e-6):
    probs = F.softmax(logits, dim=1)
    targets_one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = (probs * targets_one_hot).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets_one_hot.sum(dim=dims)
    dice = (2 * intersection + eps) / (denom + eps)
    return 1 - dice.mean()


def combined_loss(logits, targets, num_classes, lam=1.0):
    ce = F.cross_entropy(logits, targets)
    dc = dice_loss(logits, targets, num_classes)
    return ce + lam * dc, {"ce": ce.item(), "dice": dc.item()}
~~~

Dice 按类别计算再取平均（宏 Dice，macro Dice）。`eps` 防止某一类在这一批里缺席时除以零。

（补充核对：`dice.mean()` 对全部 `num_classes` 个类别取平均，二分类时包含了背景类；若只想优化前景，需要在调用前把背景类剔除或改用二分类公式。另外公式 2.5 节只把 ε 写在分母，代码在分子也加了 `eps`，属于常见的平滑写法，数值略有不同。`targets` 需为 long 类型、形状 (N, H, W)，与 `logits` 的 (N, C, H, W) 对应。）

### 4.5 第 5 步：IoU 指标

原文没有导语，直接给出逐类 IoU 函数。

~~~python
# 本块中文说明：按类别计算 IoU，并返回长度为 num_classes 的向量。
@torch.no_grad()
def iou_per_class(logits, targets, num_classes):
    preds = logits.argmax(dim=1)
    ious = torch.zeros(num_classes)
    for c in range(num_classes):
        pred_c = (preds == c)
        true_c = (targets == c)
        inter = (pred_c & true_c).sum().float()
        union = (pred_c | true_c).sum().float()
        ious[c] = (inter / union) if union > 0 else torch.tensor(float("nan"))
    return ious
~~~

返回长度为 C 的向量。`nan` 标记这一批里缺席的类别——计算 mIoU 时不要对它们取平均。

（补充：`logits.argmax(dim=1)` 在类别维上取最大分数的类别 ID；逐类用布尔掩码求交集与并集，并集为 0 说明预测与真实里都没有这个类，此时记为 `nan`。`@torch.no_grad()` 让指标计算不建计算图。）

### 4.6 第 6 步：用于端到端验证的合成数据集

在彩色背景上生成形状，让网络必须学习形状，而不是像素颜色。

~~~python
# 本块中文说明：生成随机彩色背景上的圆形／方形合成分割数据，并封装为 Dataset。
import numpy as np
from torch.utils.data import Dataset, DataLoader

def synthetic_segmentation(num_samples=200, size=64, seed=0):
    rng = np.random.default_rng(seed)
    images = np.zeros((num_samples, size, size, 3), dtype=np.float32)
    masks = np.zeros((num_samples, size, size), dtype=np.int64)
    for i in range(num_samples):
        bg = rng.uniform(0, 1, (3,))
        images[i] = bg
        masks[i] = 0
        num_shapes = rng.integers(1, 4)
        for _ in range(num_shapes):
            cls = int(rng.integers(1, 3))
            color = rng.uniform(0, 1, (3,))
            cx, cy = rng.integers(10, size - 10, size=2)
            r = int(rng.integers(4, 12))
            yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
            if cls == 1:
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
            else:
                mask = (np.abs(xx - cx) < r) & (np.abs(yy - cy) < r)
            images[i][mask] = color
            masks[i][mask] = cls
        images[i] += rng.normal(0, 0.02, images[i].shape)
        images[i] = np.clip(images[i], 0, 1)
    return images, masks


class SegDataset(Dataset):
    def __init__(self, images, masks):
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = torch.from_numpy(self.images[i]).permute(2, 0, 1).float()
        mask = torch.from_numpy(self.masks[i]).long()
        return img, mask
~~~

三个类别：背景（0）、圆形（1）、方形（2）。网络必须学会区分形状。

（补充：每张图随机放 1～3 个形状，随机位置、半径 4～11，再加标准差 0.02 的高斯噪声并截断到 `[0, 1]`；掩码存的是类别 ID 而不是 one-hot，第 4 步再按需转成 one-hot。）

### 4.7 第 7 步：训练循环

原文没有导语，直接给出一个 epoch 的训练函数。

~~~python
# 本块中文说明：实现一个 epoch 的训练循环，同时累计平均损失与逐类 IoU。
def train_one_epoch(model, loader, optimizer, device, num_classes):
    model.train()
    loss_sum, total = 0.0, 0
    iou_sum = torch.zeros(num_classes)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss, _ = combined_loss(logits, y, num_classes)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        iou_sum += iou_per_class(logits, y, num_classes).nan_to_num(0)
    return loss_sum / total, iou_sum / len(loader)
~~~

在合成数据集上跑 10～30 个 epoch，观察形状类的 mIoU 爬过 0.9（原课参考，本笔记未运行）。注意 `nan_to_num(0)` 把一批里缺席的类别当作 0；要得到准确的逐类 IoU，应该按类别是否出现做掩码，并在评估时跨批次用 `torch.nanmean`，而不是像这里在训练循环里直接平均。

（补充：`loss_sum` 按批大小 `x.size(0)` 加权、最后除以总样本数，是全数据集平均损失；`iou_sum` 则是把每个 batch 的逐类 IoU 直接相加再除以批数，各批等权，且缺席类被记 0，所以只适合当训练进度参考。）

## 五、把代码运行起来：补充入口与检查

原文 7 步代码是分开的片段：第 1 步导入 `torch`／`nn`／`F`，第 6 步导入 `numpy` 与 `Dataset`／`DataLoader`，但原课没有创建优化器、`DataLoader` 实例和 `device`，也没有调用 `train_one_epoch` 的入口；第 3 步末尾的演示语句还是顶层代码。下面的补充入口（补充，非原课代码）把第 1～7 步按顺序放进同一个文件 `unet_lesson.py` 后，接上 `main()` 与可手算断言，再做一段最小训练冒烟。**本篇不运行任何代码，标注“可手算预期”的断言由手算得出，训练输出数值以实际运行为准。**

~~~python
# 本块中文说明：补充 main 式入口——按顺序调用第 1～7 步，做可手算断言与最小训练冒烟（需放在第 1～7 步代码之后；未执行）。
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader


def main():
    # 可手算预期：输入 256×256 经四次下采样到 16×16，再解码回 256×256；两分类输出 (1, 2, 256, 256)。
    net = UNet(in_channels=3, num_classes=2, base=32)
    assert net(torch.zeros(1, 3, 256, 256)).shape == (1, 2, 256, 256)

    # 可手算预期（对照 0.3 节）：4×4 两分类，真实前景 4 格、预测前景 4 格、交集 2 格。
    # 前景 Dice = 4/8 = 0.5，背景交集 10 格、背景 Dice = 20/24 ≈ 0.833，
    # 宏平均 Dice ≈ 0.667，dice_loss ≈ 0.333。
    targets = torch.zeros(1, 4, 4, dtype=torch.long)
    targets[0, 0:2, 0:2] = 1          # 真实前景：左上 2×2
    preds = torch.zeros(4, 4, dtype=torch.long)
    preds[0, 0:2] = 1                 # 预测前景：第 0 行前 2 格
    preds[2, 2:4] = 1                 # 再加第 2 行后 2 格，共 4 格，与真实交集 2 格
    logits4 = F.one_hot(preds, 2).permute(2, 0, 1).unsqueeze(0).float() * 40.0
    dc = dice_loss(logits4, targets, num_classes=2)
    assert abs(dc.item() - 1 / 3) < 1e-4

    # 可手算预期：只有 2 个像素分错，每个交叉熵 ≈ 40，平均到 16 个像素得 CE ≈ 80/16 = 5.0；
    # 组合损失 = CE + 1.0 × Dice ≈ 5.0 + 0.333 = 5.333。
    total, parts = combined_loss(logits4, targets, num_classes=2, lam=1.0)
    assert abs(parts["ce"] - 5.0) < 1e-4
    assert abs(total.item() - (5.0 + 1 / 3)) < 1e-4

    # 可手算预期：前景 IoU = 2/6 = 1/3；背景 IoU = 10/14 = 5/7。
    ious = iou_per_class(logits4, targets, num_classes=2)
    assert torch.allclose(ious, torch.tensor([5 / 7, 1 / 3]), atol=1e-5)

    # 可手算预期：整批全为背景时，类 0 的 IoU = 16/16 = 1；缺席的类 1 记为 nan。
    bg_targets = torch.zeros(1, 4, 4, dtype=torch.long)
    bg_preds = torch.zeros(4, 4, dtype=torch.long)
    bg_logits = F.one_hot(bg_preds, 2).permute(2, 0, 1).unsqueeze(0).float() * 40.0
    bg_ious = iou_per_class(bg_logits, bg_targets, num_classes=2)
    assert abs(bg_ious[0].item() - 1.0) < 1e-6 and torch.isnan(bg_ious[1])

    # 可手算预期：2 张 64×64×3 的 float32 图像、2 张 64×64 的 int64 掩码，掩码取值在 0～2；
    # SegDataset 返回 CHW 的 float32 图像与 64×64 的 long 掩码。
    images, masks = synthetic_segmentation(num_samples=2, size=64, seed=0)
    assert images.shape == (2, 64, 64, 3) and images.dtype == np.float32
    assert masks.shape == (2, 64, 64) and masks.dtype == np.int64
    assert 0 <= int(masks.min()) and int(masks.max()) <= 2
    img0, mask0 = SegDataset(images, masks)[0]
    assert img0.shape == (3, 64, 64) and img0.dtype == torch.float32
    assert mask0.shape == (64, 64) and mask0.dtype == torch.int64

    # 最小训练冒烟（未执行，数值以实际运行为准）：8 张合成图、批大小 4、2 个 epoch、base=16。
    loader = DataLoader(SegDataset(images, masks), batch_size=4, shuffle=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(in_channels=3, num_classes=3, base=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(2):
        tr_loss, tr_iou = train_one_epoch(model, loader, optimizer, device, 3)
        print(f"epoch {epoch}  loss {tr_loss:.4f}  mean_iou {tr_iou.mean().item():.4f}")


if __name__ == "__main__":
    main()
~~~

补充检查方法：训练后用 `iou_per_class` 看逐类 IoU 是否随 epoch 上升（训练日志里缺席类被 `nan_to_num(0)` 记成 0，会拉低均值）；用 `combined_loss` 返回的字典分别跟踪 `ce` 与 `dice` 两项；用 `dice_loss` 的断言确认宏平均包含背景类（前景 Dice 0.5 与背景 Dice 0.833 平均后是 0.667）。真实训练时的损失与 mIoU 数值需实际运行核对，不能从本笔记推算；`mIoU` 超过 0.9 只是原课给出的参考现象。

## 六、Use It：使用现成工具

生产环境里，`segmentation_models_pytorch`（简称 smp）把每一种标准分割架构都包好了，可以搭配任何 torchvision 或 timm 骨干网络。三行就够：

~~~python
# 本块中文说明：用 segmentation_models_pytorch 三行构建带 ImageNet 预训练编码器的 U-Net。
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=3,
)
~~~

核对声明（补充）：原课这句“三行”是口语说法，实际是这个 `import` 加一次 `smp.Unet(...)` 调用；本块没有未定义的数据变量，但 `smp` 不在 Build It 的依赖里，需要按第三节安装。`encoder_weights="imagenet"` 首次运行会联网下载 resnet34 骨干权重，离线环境要么预先准备缓存，要么改为 `encoder_weights=None`；`classes=3` 与 `in_channels=3` 要跟数据一致（第 6 步合成数据正好是 3 类、3 通道）。smp 的 `Unet` 是独立实现，结构与参数不同于本课 30 行的 `UNet`，输出形状仍是 (N, classes, H, W)。

真实工作中还值得知道的：

- **DeepLabV3+** 用空洞卷积替代基于最大池化的下采样，让瓶颈层保持更高的分辨率；在卫星与驾驶数据上边界更快。
- **SegFormer** 把卷积编码器换成层级式 Transformer；目前是许多基准上的 SOTA。
- **Mask2Former**／**OneFormer** 把语义分割、实例分割与全景分割统一到单一架构里。

这三者在 `smp` 或 `transformers` 里都是可直接替换的模型，沿用同一个数据加载器即可。

## 七、失败模式、原文边界与工程注意

1. （原文）只看像素准确率会被类别不平衡骗过：99% 背景、1% 肿瘤时，全猜背景就有 99% 准确率。原文的解法是 Dice 损失与组合损失，以及逐类 IoU／Dice；并且要报告逐类 IoU，而不只是 mIoU——九个类 85%、一个类 15% 时，平均值会把差的那个类藏起来。
2. （原文）输入分辨率：编码器减半四次，只有输入能被 16 整除时跳跃连接才精确对齐，否则要填充或靠 `Up` 块里的 `F.interpolate` 调整；高分辨率代价随 `H * W * C_max` 增长，原文给出的参考是 1024×1024、瓶颈层 1024 通道时单是前向就要数 GB 显存，256×256 配 64 通道基的 U-Net 在 8 GB 显存上可舒服训练。
3. （原文）上采样方式：转置卷积是可学习的上采样、历史 U-Net 默认，但步长与核不能整除时可能出现棋盘格伪影；双线性上采样＋3×3 卷积伪影更少、参数更少，是现代默认，第一次做 U-Net 更安全。
4. （原文＋补充）`iou_per_class` 对一批里缺席的类返回 `nan`，原文明确说算 mIoU 时不要平均它们；但第 7 步训练循环用 `.nan_to_num(0)` 把缺席类当成 0 再平均，会拉低均值并让各批等权。原文自己也提示：要准确逐类 IoU，应在评估时按“该类是否出现”做掩码并用 `torch.nanmean` 跨批汇总。
5. （补充核对）`dice_loss` 先对每个类算 Dice 再对全部 `num_classes` 类取平均，二分类时背景也算一份（0.3 节例子里前景 0.5、背景 0.833，宏平均 0.667）。另外原文公式只把 ε 写在分母，第 4 步代码在分子分母都加了 `eps`；两者都是防除零的平滑写法，公式与代码照录未改。
6. （原文内部不一致，补充核对）学习目标第 2 条写解码器带转置卷积，但第 2 步 `Up` 块用的是 `nn.Upsample(..., mode="bilinear")` ＋ `DoubleConv`；转置卷积版本是练习 2 要求替换的对照。读代码时以第 2 步为准。
7. （补充）原课只给了部件：没有优化器、`DataLoader`、`device` 和训练入口，第 3 步末尾的 `net = UNet(...)`／`print` 还是顶层语句；原课的参考数值（`base=32` 约 7.7M 参数、10～30 个 epoch 后形状类 mIoU 过 0.9、前述显存数字）本笔记均未复现，只能当原课参考。
8. （补充）Use It 的 `smp.Unet` 是第三方实现并默认加载 ImageNet 预训练权重，首次运行会联网下载；它与本课教学版 `UNet` 的参数量、结构细节都不同，做练习 3 的“差距不超过 2 个 IoU 点”对照时不能把两者当成同一模型。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单（两个文件）：

- `outputs/prompt-segmentation-task-picker.md`——一个提示词：在语义、实例、全景分割之间做选择，并为给定任务给出架构名。
- `outputs/skill-segmentation-mask-inspector.md`——一个技能：报告类别分布、预测掩码统计，以及被低估或边界模糊的类别。

本课可复用的中文检查模板（按本课要点整理，补充）：

~~~markdown
检查语义分割项目：
1. 任务：确认需要语义、实例还是全景分割；同类实例是否必须分开，是否需要区分“thing”与“stuff”。
2. 数据：输入尺寸能否被 16 整除；类别 ID 是否从 0 连续编号、dtype 为 long；逐类像素占比是否记录。
3. 模型：编码器下采样四次与解码器上采样四次是否对称；跳跃连接是否只比较空间尺寸 shape[-2:] 并拼接同分辨率特征；上采样用双线性还是转置卷积，是否检查棋盘格伪影。
4. 损失：类别不平衡时是否用交叉熵＋Dice 组合损失、λ 是否记录；dice_loss 是否按全部类别宏平均（注意含背景）；logits 是否未经 softmax 直接送入 F.cross_entropy。
5. 指标：报告逐类 IoU 与 mIoU；缺席类用 nan 标记并用 torch.nanmean 汇总；用 Dice = 2·IoU/(1+IoU) 互验；精度敏感任务加边界 F1。
6. 训练：epoch 数、优化器、学习率是否记录；训练日志里的 nan_to_num(0) 只作进度参考，不作为逐类 IoU 结论。
7. 资源：按 H × W × C_max 估算显存；大图用切块拼接，或把瓶颈层换成空洞卷积（DeepLab 家族）。
8. 声明：区分原课参考、可手算预期与实际运行结果；未运行的数值不写成结论。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 为二分类分割任务（前景 vs 背景）实现 `bce_dice_loss`。在合成二分类数据集上验证：当前景只占像素的 5% 时，组合损失比单独用 BCE 收敛得更快。
验收标准：给出 `bce_dice_loss` 的实现，并在前景占 5% 的合成二分类数据上，用相同数据划分、随机种子、模型、优化器与 epoch 数分别训练“仅 BCE”与“BCE＋Dice”两组，画出逐 epoch 损失曲线，能看出组合损失下降更快（收敛更快需实际运行核对，本笔记未运行）；BCE 部分用 `F.binary_cross_entropy_with_logits`（或等价写法），Dice 部分只针对前景计算后再与 BCE 相加，并写明两项的权重（补充）。
2. **（Medium）** 把 `nn.Upsample + conv` 的上采样块替换成 `nn.ConvTranspose2d` 上采样块。在合成数据集上分别训练两者并比较 mIoU。观察转置卷积版本在哪些地方出现棋盘格伪影。
验收标准：给出两种 `Up` 块的代码与同一数据、同一随机种子下的 mIoU 对比表；保存转置卷积版本的预测掩码或放大可视化，指出棋盘格伪影出现的位置。注意伪影是否出现取决于步长、核大小与训练设置（原文指出步长与核大小不能整除时容易出现），具体 mIoU 差距与伪影位置需实际运行核对（补充）。
3. **（Hard）** 取一个真实分割数据集（Oxford-IIIT Pets、Cityscapes mini split 或某个医学子集），训练本课的 U-Net，使其与 `smp.Unet` 参考模型的差距在 2 个 IoU 点以内。报告逐类 IoU，并找出哪些类别从“损失里加入 Dice”中受益最大。
验收标准：写明数据集、划分与图像尺寸预处理；先跑 `smp.Unet` 参考再跑本课 `UNet`，两者 mIoU 差距不超过 2 个 IoU 点（需实际运行核对，本笔记未运行）；给出完整逐类 IoU 表，以及加 Dice 前后各类 IoU 的差值与受益最大的类别（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 语义分割（Semantic segmentation） | “给每个像素打标签” | 把每个像素分到 C 个类别之一；同一类的多个实例合并成一块 |
| 实例分割（Instance segmentation） | “给每个目标打标签” | 区分同一类的不同实例；只处理前景 |
| 全景分割（Panoptic segmentation） | “语义＋实例” | 每个像素都有类别；每个 thing 实例还得到唯一 id |
| 跳跃连接（Skip connection） | “U-Net 的桥” | 把编码器特征拼进同分辨率的解码器特征；保留高频细节 |
| 转置卷积（Transposed conv） | “反卷积” | 可学习的上采样；可能产生棋盘格伪影 |
| Dice 损失（Dice loss） | “重叠损失” | 1 − 2\|A ∩ B\| / (\|A\| + \|B\|)；直接优化掩码重叠，对类别不平衡鲁棒 |
| mIoU | “平均交并比” | 各类 IoU 的平均值；分割领域社区标准指标 |
| 边界 F1（Boundary F1） | “边界准确率” | 只在边界像素上计算的 F1 分数；对精度敏感的任务很重要 |

完成检查：

- 能说清语义、实例、全景三种分割的区别，并各举一个适用任务。
- 能手算 0.3 节的像素级交叉熵、Dice／IoU 换算与四次下采样后的分辨率。
- 能画出 U-Net 的编码器—瓶颈层—解码器结构，并解释跳跃连接为什么必要。
- 能说出转置卷积与双线性上采样各自的优缺点，以及为什么第 2 步代码选双线性。
- 能解释 Dice 损失为何对类别不平衡鲁棒，以及组合损失里两项各负责什么。
- 能从混淆计数手算逐类 IoU、mIoU 与 Dice，并说明为什么不能只报 mIoU。
- 能说出输入尺寸被 16 整除的原因，以及高分辨率训练的两种标准绕过方法。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为 Phase04 第 07 课的新笔记，按新标准从头撰写。原文内容全译情况：Learning Objectives 4 条、The Problem 3 段、The Concept 7 个小节（语义／实例／全景的区分、U-Net 的形状、转置卷积与双线性上采样、像素网格上的交叉熵、Dice 损失与为什么需要它、评估指标、输入分辨率的权衡，含 1 处名为 segmentation-flood 的插图提及）、Build It 7 步、Use It 1 段＋1 个代码块＋3 条架构要点、Ship It 2 个产出、Exercises 3 题、Key Terms 8 个术语、Further Reading 4 条，全部逐句译入。原文 2 张 mermaid 图（三种分割任务、U-Net 结构）均翻译重画并配读图说明：原文用 `style` 指令上色，本笔记统一改为三色 `classDef`；U-Net 图里从编码器跨到解码器的 `skip` 虚线边改为带“跳跃连接”标签的实线箭头。原文 3 个 `math` 公式块（像素级交叉熵、Dice 与 Dice 损失、组合损失）全部转为 `$$` 并各配公式解读；原文行内公式（$C$ 类、Dice 与 IoU 的关系）原样保留，未做提升。原文没有无语言标注的 ASCII 示意围栏。原文代码块跨步骤依赖第 1 步的 `import torch`／`torch.nn`／`torch.nn.functional` 与第 6 步的 `numpy`／`Dataset`／`DataLoader`，且没有给出优化器、`DataLoader` 实例与训练入口，已在第三、五节标注为原文缺口，第五节补齐最小 main 式入口、可手算断言与训练冒烟片段（均为补充，未执行）。原文未展示运行输出；原课参考数值（`base=32` 约 7.7M 参数、10～30 个 epoch 后形状类 mIoU 超过 0.9、1024×1024 前向需 GB 级显存、256×256＋64 通道基在 8 GB 显存上可训练）均按原课参考保留，本笔记未复现。与原文核对后的差异 2 处：学习目标第 2 条写“带转置卷积的解码器”，但第 2 步代码实际用双线性上采样＋双卷积（转置卷积是练习 2 的替换任务），已在第一节、2.3 节与第七节标注；Dice 公式只把 ε 写在分母，而第 4 步代码在分子分母都加了 `eps`，已在 2.5 节与 4.4 节标注，公式与代码均照录未改。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

静态检查结果（2026-12-29，临时脚本 p4check_07_*.py 存于 `C:\Users\FTS5S40\AppData\Local\Temp\opencode`）：

- 原文对照计数：Learning Objectives 4 条、The Problem 3 段、概念小节 7 个、Build It 7 步、mermaid 图 2 张、figure 1 处、`math` 块 3 个、原文 python 块 8 个（Build It 7 个＋Use It 1 个）、练习 3 题、Key Terms 8 行、Further Reading 4 条；笔记正文对应为：LO 4 条、Problem 3 段、概念小节 2.1–2.7 共 7 个、4.1–4.7 共 7 步、mermaid 2 张（均为三色 classDef 规范重画）、figure 提及 1 处、显示公式 3 处（各配公式解读）、笔记 python 块 9 个（原文 8 个＋第五节补充入口 1 个）、`~~~text` 块 2 个（0.3 节算例 1 个＋第十一节 MIT 许可 1 个）、练习 3 题、Key Terms 8 行、Further Reading 4 条。
- 代码块比对：原文 8 个 python 块去掉首行中文说明后，均在笔记中逐字存在（Build It 7 个对应 4.1–4.7，Use It 1 个对应第六节）。
- 引号检查：围栏块与行内代码之外未出现英文直引号或直角引号。
- ast.parse：9 个 python 块全部通过静态语法检查（只解析，不执行）。
- 标题结构：零～十一全部在位，编号连续；小节编号 0.1–0.5、2.1–2.7、4.1–4.7 连续。

原文 Further Reading 部分的中译：

- [U-Net：用于生物医学图像分割的卷积网络（Ronneberger 等，2015）](https://arxiv.org/abs/1505.04597)——原始论文；人人都要抄的那张结构图在第 2 页。
- [全卷积网络（Long 等，2015）](https://arxiv.org/abs/1411.4038)——第一篇把分割做成端到端卷积问题的论文。
- [segmentation_models_pytorch](https://github.com/qubvel/segmentation_models.pytorch)——生产级分割的参考库；包含每一种标准架构与每一种标准损失。
- [iafoss：带 TTA 的 Unet34 提交（Kaggle notebook）](https://www.kaggle.com/code/iafoss/unet34-submission-tta-0-699-new-public-lb)——真实分割竞赛里对 U-Net 做测试时增强的案例。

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
