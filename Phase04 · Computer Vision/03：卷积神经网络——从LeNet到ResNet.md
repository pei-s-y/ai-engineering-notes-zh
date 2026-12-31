# 03：卷积神经网络——从LeNet到ResNet

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/03-cnns-lenet-to-resnet) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/03-cnns-lenet-to-resnet/docs/en.md)。原题：CNNs — LeNet to ResNet。原文一句话导语：“过去三十年里每一个重要的 CNN，都是同一套卷积—非线性—下采样配方，再加一个新点子。按顺序学这些点子。”原文元信息：类型 Learn + Build；语言 Python；前置 第三阶段第 11 课（PyTorch）、第四阶段第 01 课（图像基础）、第四阶段第 02 课（从零实现卷积）；时长约 75 分钟。

## 零、初学者先读：四代卷积网络，每代只加一个新想法

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要先有第四阶段第 02 课（从零实现卷积）里卷积核、步幅、填充、池化的概念，以及第三阶段第 11 课（PyTorch）里 `nn.Module` 和 `forward` 的写法。

### 0.1 先理解这一课在做什么

图像分类网络三十年基本都在重复同一套配方：卷积提特征、非线性（ReLU 或 tanh）增加表达能力、池化或步幅把特征图缩小，最后接一个小分类头。真正让准确率跳级的，是每代只加一个新想法：LeNet 定下模板，AlexNet 用 ReLU 和 dropout 把网络做深，VGG 证明只堆 3×3 卷积也能很强，Inception 把多种卷积核并行拼起来，ResNet 用一条“跳过连接”让上百层网络终于能训练。这一课把这条线按顺序走一遍，并用 PyTorch 从零实现 LeNet-5、一个 VGG 风格块和一个 ResNet 基本块，每个都在 40 行以内。学完的检验标准很具体：看到一个现代主干（如 ResNet-18、ResNet-50），不看源码也能预测它的输出形状、感受野和参数量。

### 0.2 本课术语先翻成白话

- 卷积神经网络（CNN）＝用卷积核在图像上滑动提特征、再接分类头的网络
- 主干（backbone）＝把输入图像变成特征图的那一串卷积块，后面接任务头
- 残差连接（residual connection）＝把这一块的输入 x 原样加到输出上，即 y=F(x)+x，也叫跳过连接（skip connection）
- 退化问题（degradation problem）＝网络加深到二三十层以后，训练误差和测试误差反而一起变大，不是过拟合
- 基本块（BasicBlock）＝ResNet-18/34 的最小单元：两个 3×3 卷积＋BN＋ReLU＋一条绕过两者的跳过连接
- 瓶颈块（Bottleneck）＝ResNet-50/101/152 的单元：1×1 降维、3×3、1×1 升维，再绕过整组加回输入
- 批归一化（batch normalization, BN）＝把每层激活按批标准化，让深层网络好优化；每个通道带两个可学习参数
- 1×1 卷积（1×1 conv）＝只看单个像素、在通道之间做线性组合，用来升降通道数，几乎不增加空间计算
- 感受野（receptive field）＝输出上一个像素能看到输入图像多大范围；两层 3×3 叠起来相当于一层 5×5
- 自适应平均池化（adaptive average pooling）＝不管输入特征图多大，都池化成指定尺寸（代码里是 1×1）
- 平移不变性（shift invariance）＝图像里的小幅平移不应改变分类结果，池化让特征对小平移更稳
- 迁移学习（transfer learning）＝拿别人在大数据集上训好的主干，冻住它，只重训自己的分类头

### 0.3 用小数字走一遍

先拿 LeNet-5（4.1 节代码）算一遍形状和参数。卷积输出边长的公式是（输入边长−核边长＋2×填充）÷步幅＋1；这里卷积都不填充、步幅 1，池化是 2×2、步幅 2。卷积的参数量＝输出通道数×输入通道数×核高×核宽＋输出通道数（偏置）。

| 层 | 计算 | 输出形状 | 参数量 |
|---|---|---|---|
| conv1 5×5，1→6 | (32−5)÷1＋1＝28 | 6×28×28 | 6×(1×25)＋6＝156 |
| 平均池化 2×2 | 28÷2＝14 | 6×14×14 | 0 |
| conv2 5×5，6→16 | (14−5)÷1＋1＝10 | 16×10×10 | 16×(6×25)＋16＝2,416 |
| 平均池化 2×2 | 10÷2＝5 | 16×5×5 | 0 |
| 展平 | 16×5×5 | 400 | 0 |
| fc1 400→120 | 400×120＋120 | 120 | 48,120 |
| fc2 120→84 | 120×84＋84 | 84 | 10,164 |
| fc3 84→10 | 84×10＋10 | 10 | 850 |

把最后一列加起来：156＋2,416＋48,120＋10,164＋850＝61,706，与原课打印的 `params: 61,706` 一致（原课参考）。再看残差连接：取输入 x＝2，如果这一块学到的 F(x)＝0，输出 y＝0＋2＝2，等于什么都没做；如果 F(x)＝0.1，输出 y＝2.1，只比输入多了一点修改。这就是“每个块可以选择不动”的算术含义。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按顺序读四块：`LeNet5`（定模板：两个卷积—池化块＋三个全连接层）→ `VGGBlock` 与 `MiniVGG`（把“两卷积＋BN＋ReLU＋池化”封成可重复的块）→ `BasicBlock`（ResNet 的最小单元，重点看 `shortcut` 在什么条件下换成 1×1 卷积）→ `TinyResNet`（用 `_make_group` 把基本块堆成四组，步幅 2 配合通道翻倍）→ 最后 `summary` 把三个网络放在同一输入尺寸下比较。核心数据结构都是 `nn.Module` 子类：`__init__` 里声明层，`forward` 里规定数据怎么流；张量形状记作 (N, C, H, W)（批大小、通道、高、宽）。原文只有第 1 步写了 `import torch`、`import torch.nn as nn`、`import torch.nn.functional as F`，第 2～5 步的代码块和 Use It 第二段都依赖这三行，单独运行会报未定义，第五节补齐并给出可手算断言。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么说有了 `+ x`，1,000 层 ResNet 最多也就和 1 层网络一样差？

**参考答案：** 因为每个残差块都可以把 F(x) 学到 0，于是 y＝0＋x＝x，这一块退化成恒等映射、什么都不改变。多出来的块至少可以选择“不添乱”，所以深度本身不再是变差的理由；优化器只需要让每个块稍微有用一点，叠很多次就强了。

**问题2：** 普通深层网络有批归一化帮忙，为什么还会越深越差？

**参考答案：** 梯度反向传播时要一层层乘上每层的导数项，每项量级大约是权重幅度乘激活增益；增益小于 1 时连乘 100 次，梯度实际变成零。批归一化把激活尺度稳住，所以 VGG-19 能训，但到 30 层左右它也救不了——问题出在优化，而不是数据不够或过拟合。

**问题3：** Inception 为什么要把 1×1、3×3、5×5 卷积和池化并行放在一起？

**参考答案：** 因为不知道哪种核尺寸最合适，就全都用：不同尺寸各自抓不同尺度的模式，拼接后让下一层自己挑有用的分支。每个分支内部再用 1×1 卷积做瓶颈，把参数量压住。

能答上这三问，再看下面的谱系和代码就顺了。

---

## 一、这一课解决什么问题？

2011 年，最好的 ImageNet 分类器 top-5 准确率约为 74%。2012 年 AlexNet 拿到 85%。2015 年 ResNet 拿到 96%。没有新数据，没有新一代 GPU。这些提升来自架构思想。一个真正干活的视觉工程师必须知道哪个想法出自哪篇论文，因为你在 2026 年部署的每一个生产主干，都是这些相同零件的重新组合——而且这些想法一直在迁移：分组卷积从 CNN 走进了 Transformer，残差连接从 ResNet 走进了现存每一个大语言模型，批归一化活在扩散模型里。

按顺序学习这些网络，还能让你对一种常见错误产生免疫力：明明一个 LeNet 大小的网络就能解决问题，却伸手去拿最大的可用模型。MNIST 不需要 ResNet。知道每个家族的缩放曲线，你才知道自己该坐在曲线的哪个位置。

原课学习目标（Learning Objectives）的翻译：

- 梳理 LeNet-5 → AlexNet → VGG → Inception → ResNet 的架构谱系，并说出每个家族贡献的那一个新想法。
- 用 PyTorch 实现 LeNet-5、一个 VGG 风格块和一个 ResNet BasicBlock，每个都在 40 行以内。
- 解释为什么残差连接能把一个 1,000 层网络从无法训练变成最先进水平。
- 读一个现代主干（ResNet-18、ResNet-50），在看源码之前预测它的输出形状、感受野和参数量。

## 二、核心概念与推导

### 2.1 改变计算机视觉的四个想法

原文此处是一张以年份为轴的时间线图，本笔记按流程图规范重画：

```mermaid
flowchart LR
    A["1998 · LeNet-5<br/>卷积＋池化＋全连接<br/>用于数字识别，CPU 训练，约 6 万参数"] --> B["2012 · AlexNet<br/>更深＋ReLU＋dropout＋两块 GPU<br/>以 10 个百分点优势赢下 ImageNet"]
    B --> C["2014 · VGG / Inception<br/>VGG：3×3 堆叠<br/>Inception：并行多尺寸卷积核"]
    C --> D["2015 · ResNet<br/>恒等跳过连接<br/>解锁 100 层以上训练"]
    classDef firstFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef secondFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef thirdFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class A,D firstFill
    class B secondFill
    class C thirdFill
```

（对应原文 mermaid 时间线图翻译重画：原文用 `timeline` 语法，本库规范只允许 `flowchart`，故改成从左到右的流程图并用箭头连接相邻年份；蓝色＝首尾两个里程碑 LeNet-5 与 ResNet，黄色＝AlexNet，绿色＝VGG/Inception。）读图说明：四个节点就是四个年份、四个家族，每跳一步加一个新想法——LeNet 给出模板，AlexNet 换训练组件，VGG/Inception 改块的设计，ResNet 改连接方式。

在经典视觉里，没有什么比这四次跃迁更重要。

### 2.2 LeNet-5（1998）

Yann LeCun 的数字识别器。60,000 个参数。两个卷积—池化块，两个全连接层，tanh 激活。它定义了每一个 CNN 都继承的模板：

~~~text
输入 (1, 32, 32)
  卷积 5×5 -> (6, 28, 28)
  平均池化 2×2 -> (6, 14, 14)
  卷积 5×5 -> (16, 10, 10)
  平均池化 2×2 -> (16, 5, 5)
  展平 -> 400
  全连接 -> 120
  全连接 -> 84
  全连接 -> 10
~~~

现代世界称之为 CNN 的一切——交替的卷积和下采样，后面接一个小分类头——都是 LeNet 加上更多层、更大通道数和更好的激活函数。

### 2.3 AlexNet（2012）

三个改动合在一起，打破了 ImageNet：

1. **ReLU** 取代 tanh。梯度不再消失。训练提速到原来的六倍。
2. **Dropout** 放在全连接头里。正则化变成一个层，而不再是小技巧。
3. **深度与宽度**。五个卷积层、三个全连接层、6,000 万参数，在两块 GPU 上训练，模型被拆分到两块卡上。

论文的图 2 至今仍把这种 GPU 拆分画成两条并行流。那种并行是硬件上的权宜之计，不是架构洞见——但上面三个想法至今仍在你用的每个模型里。

### 2.4 VGG（2014）

VGG 问的是：如果你只用 3×3 卷积并且往深里走，会发生什么？

~~~text
堆叠：  卷积 3×3 -> 卷积 3×3 -> 池化 2×2
重复：  16 或 19 个卷积层
~~~

两个 3×3 卷积看到的输入区域和单个 5×5 卷积一样大，但参数更少（$2 \cdot 9 \cdot C^2 = 18C^2$ 对 $25 \cdot C^2$），而且中间多一次 ReLU。VGG 把这个观察做成了一整个架构。它的简洁——只有一种块，反复堆叠——使它成为后来一切的参照点。

代价：1.38 亿参数，训练慢，推理也贵。

（补充核对：两层 3×3 的感受野边长是 3＋3−1＝5；原文的参数量式子省略了偏置项，比较的是权重部分。）

### 2.5 Inception（2014，同年）

Google 对“我该用多大的卷积核？”这个问题的回答是：全都用，并行。

```mermaid
flowchart LR
    IN["输入特征图"] --> A["1×1 卷积"]
    IN --> B["3×3 卷积"]
    IN --> C["5×5 卷积"]
    IN --> D["3×3 最大池化"]
    A --> CAT["沿通道轴<br/>拼接"]
    B --> CAT
    C --> CAT
    D --> CAT
    CAT --> OUT["下一个块"]
    classDef branchFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef concatFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef outputFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class IN,A,B,C,D branchFill
    class CAT concatFill
    class OUT outputFill
```

（对应原文 mermaid 图翻译重画：原文用 `style` 指令给节点上色，本笔记统一改为三色 `classDef`；蓝色＝输入与四条并行卷积分支，黄色＝拼接节点，绿色＝输出块。）读图说明：同一张输入特征图同时送进 1×1、3×3、5×5 卷积和 3×3 最大池化四条分支，结果沿通道轴拼在一起，再交给下一个块。

每个分支各司其职——1×1 负责通道混合，3×3 负责局部纹理，5×5 负责更大的模式，池化负责平移不变特征——拼接让下一层可以挑选任何一个有用的分支。Inception v1 在每个分支内部用 1×1 卷积作瓶颈，把参数量控制在合理范围。

### 2.6 退化问题

到 2015 年，VGG-19 能训，VGG-32 不能。深度本应帮忙，但超过约 20 层之后，训练损失和测试损失都变差。这不是过拟合。这是优化器找不到有用权重，因为梯度每过一层就乘性地缩小。

~~~text
普通深层网络：
  y = f_L( f_{L-1}( ... f_1(x) ... ) )

对浅层权重的梯度：
  dL/dW_1 = dL/dy * df_L/df_{L-1} * ... * df_2/df_1 * df_1/dW_1

每个相乘的项，量级大约是（权重幅度）×（激活增益）。
把 100 个增益小于 1 的项乘起来，梯度实际上就是零。
~~~

VGG 在 19 层能工作，是因为批归一化（同期发表）让激活保持良好尺度。但即使是批归一化，也救不了超过 30 层左右的深度。

### 2.7 ResNet（2015）

He、Zhang、Ren、Sun 提出一个改动，修好了所有问题：

$$\begin{aligned}
\text{标准块：} \quad & y = F(x) \\
\text{残差块：} \quad & y = F(x) + x
\end{aligned}$$

公式解读：y 是这一块的输出，x 是输入，F 是这一块要学的残差映射（在 ResNet 里通常是“卷积＋BN＋ReLU＋卷积＋BN”）。标准块要求网络直接从零学出整个 y＝F(x)；残差块只让网络学“在输入基础上改多少”F(x)，再把 x 原路加回去。如果这一层最好什么也不改，优化器只要把 F(x) 压到 0，就能精确得到恒等映射——这比学一个恒等函数容易得多。

`+ x` 意味着这一层永远可以选择什么都不做——只要把 `F(x)` 驱动到零。一个 1,000 层 ResNet 现在最多也就和 1 层网络一样差，因为每个额外的块都有一条平凡逃生通道。有了这个保证，优化器愿意让每个块*稍微*有用一点——而稍微有用，叠 100 次，就是最先进水平。

```mermaid
flowchart LR
    X["输入 x"] --> F["F(x)<br/>卷积＋BN＋ReLU<br/>卷积＋BN"]
    X -->|"恒等跳过连接"| PLUS(["＋"])
    F --> PLUS
    PLUS --> RELU["ReLU"]
    RELU --> OUT["y"]
    classDef pathFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef addFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class X,F,RELU pathFill
    class PLUS addFill
    class OUT outFill
```

（对应原文 mermaid 图翻译重画：原文用 `style` 指令上色并有一条虚线恒等边，本笔记统一为三色 `classDef`，虚线边改为实线箭头；蓝色＝输入、残差主路径与 ReLU，黄色＝逐元素相加节点，绿色＝最终输出 y。）读图说明：输入 x 分两路，一路经过两卷积＋BN 的残差分支得到 F(x)，另一路经恒等跳过连接原样送到加法节点，相加后再过 ReLU 得到 y。

这个块有两个变体，到处都能见到：

- **BasicBlock**（ResNet-18、ResNet-34）：两个 3×3 卷积，跳过连接绕过两者。
- **Bottleneck**（ResNet-50、-101、-152）：1×1 降维、3×3 居中、1×1 升维，跳过连接绕过这三个卷积。通道数高时更便宜。

当跳过连接必须跨过一次下采样（stride=2）时，恒等路径会被替换成一个 1×1、stride=2 的卷积来对齐形状。

### 2.8 残差为何在视觉之外也重要

这个想法其实不真的关于图像分类。它关于把深层网络从“祈祷梯度能活下来”变成可靠、可扩展的工程工具。你下一阶段要读的每个 Transformer，都在每个块里有完全相同的跳过连接。没有 ResNet，就没有 GPT。

原文此处配有名为 pooling 的插图（本笔记未收录原图）。

## 三、操作前准备

前置知识：第三阶段第 11 课（PyTorch 的 `nn.Module`、张量、优化器）与第四阶段第 02 课（卷积、池化、输出形状公式）；本课不重新推导卷积，只把它当积木用。

运行环境：Windows 或 WSL 均可，原课未固定 Python 版本；本笔记的 `ast.parse` 静态检查使用 Python 3.12.10，实际运行建议 Python 3.10 及以上。原课代码涉及两类外部依赖，按原文 import 列出：

- `torch`（`torch.nn`、`torch.nn.functional`）：Build It 的 5 步全部需要；
- `torchvision`（`torchvision.models`）：仅 Use It 加载预训练模型时需要，并会下载 ImageNet 权重（需要网络）。

按需安装命令（本次没有替你安装或下载）：

~~~bash
python -m pip install torch torchvision
~~~

原文缺失的导入声明：只有第 1 步写了 `import torch`、`import torch.nn as nn`、`import torch.nn.functional as F`；第 2～5 步的代码块单独取出时缺这三行，Use It 第二段用的 `nn.Linear` 也依赖 `nn`。这些在第 5 步和第六节说明，第五节给出补充导入块。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 5 个步骤：LeNet-5 → VGG 块 → ResNet BasicBlock → 微型 ResNet → 比较参数量。以下代码逐字转录，只加一行中文说明，不改逻辑。

### 4.1 第 1 步：LeNet-5

原文导语：“一个最小但忠实的 LeNet。tanh 激活，平均池化。唯一向现代妥协的地方是我们下游用 `nn.CrossEntropyLoss`，而不是原版的 Gaussian 连接。”

~~~python
# 本块中文说明：定义 LeNet-5 并打印输出形状与参数量。
import torch
import torch.nn as nn
import torch.nn.functional as F

class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.AvgPool2d(2)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(torch.tanh(self.conv1(x)))
        x = self.pool(torch.tanh(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)

net = LeNet5()
x = torch.randn(1, 1, 32, 32)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
~~~

原文给出的预期输出是 `output: torch.Size([1, 10])`、`params: 61,706`（原课参考；0.3 节已逐层手算核对为同一数字）。这就是开启现代视觉的那个数字分类器。补充核对：原文前文说“60,000 个参数”是约数，按代码含偏置精确为 61,706。

### 4.2 第 2 步：一个 VGG 块

原文导语：“一个可复用的块：两个 3×3 卷积、ReLU、批归一化、最大池化。”

~~~python
# 本块中文说明：定义 VGG 块与三块堆叠的 MiniVGG 并打印形状和参数量。
class VGGBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.pool(x)

class MiniVGG(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stack = nn.Sequential(
            VGGBlock(3, 32),
            VGGBlock(32, 64),
            VGGBlock(64, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.stack(x))

net = MiniVGG()
x = torch.randn(1, 3, 32, 32)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
~~~

原文解说：CIFAR 尺寸输入上的三个 VGG 块，一个自适应池化，一个线性层。约 29 万参数。对 CIFAR-10 绰绰有余。（补充核对：按代码逐层手算为 289,194，见第五节。）

### 4.3 第 3 步：一个 ResNet BasicBlock

原文导语：“ResNet-18 和 ResNet-34 的核心构建块。”

~~~python
# 本块中文说明：定义带形状对齐 shortcut 的 ResNet BasicBlock。
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)
~~~

原文解说：卷积层上的 `bias=False` 是批归一化的惯例——BN 的 beta 参数已经承担了偏置，再带一份卷积偏置是浪费。只有当步幅或通道数变化时，`shortcut` 才需要一个真正的卷积；否则它就是什么都不做的恒等映射。补充核对：前向顺序因此是 conv-BN-ReLU-conv-BN-加-shortcut-ReLU，与第十节 Key Terms 里基本块的描述一致。

### 4.4 第 4 步：一个迷你 ResNet

原文导语：“堆叠四组 BasicBlock，得到一个能处理 CIFAR 尺寸输入的可用 ResNet。”

~~~python
# 本块中文说明：定义由 stem、四组基本块和分类头组成的 TinyResNet。
class TinyResNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_group(32, 32, num_blocks=2, stride=1)
        self.layer2 = self._make_group(32, 64, num_blocks=2, stride=2)
        self.layer3 = self._make_group(64, 128, num_blocks=2, stride=2)
        self.layer4 = self._make_group(128, 256, num_blocks=2, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )

    def _make_group(self, in_c, out_c, num_blocks, stride):
        blocks = [BasicBlock(in_c, out_c, stride=stride)]
        for _ in range(num_blocks - 1):
            blocks.append(BasicBlock(out_c, out_c, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.head(x)

net = TinyResNet()
x = torch.randn(1, 3, 32, 32)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
~~~

原文解说：四组，每组两个块。第 2、3、4 组的开头步幅为 2。每次下采样通道数翻倍。大约 280 万参数。这就是那套能干净扩展上去直到 ResNet-152 的标准配方。（补充核对：按代码逐块手算为 2,797,610，见第五节。）

### 4.5 第 5 步：比较参数量与特征效率

原文导语：“把同一个输入送过三个网络，比较参数量。”

~~~python
# 本块中文说明：用 summary 打印三个网络在同一尺寸输入下的输出形状与参数量。
def summary(name, net, x):
    y = net(x)
    params = sum(p.numel() for p in net.parameters())
    print(f"{name:12s}  input {tuple(x.shape)} -> output {tuple(y.shape)}  params {params:>10,}")

x = torch.randn(1, 3, 32, 32)
summary("LeNet5",     LeNet5(),       torch.randn(1, 1, 32, 32))
summary("MiniVGG",    MiniVGG(),      x)
summary("TinyResNet", TinyResNet(),   x)
~~~

原文解说：三个模型，三个时代，参数量相差三个数量级。要在 CIFAR-10 上训练几个 epoch 达到大致如下的准确率，你需要：LeNet 60%，MiniVGG 89%，TinyResNet 93%（原课参考，不是本笔记实测）。

（补充核对：按代码逐层手算，三个网络的参数量分别是 61,706、289,194、2,797,610。最大约为最小的 45 倍，约 1.7 个数量级，不是严格的“三个数量级”；原文这句是修辞性说法。另外上述准确率依赖训练轮数、优化器和数据增强，不能当作固定结论。）

## 五、把代码运行起来：补充入口与检查

原文第 2～5 步的代码块和第 1 步写在同一个文件里时能直接跑；如果分开抄，需要补上第 1 步的导入（补充）：

~~~python
# 本块中文说明：补充后续代码块依赖的导入（与第 1 步相同）。
import torch
import torch.nn as nn
import torch.nn.functional as F
~~~

把 4.1～4.4 的类定义按顺序放在同一文件后，追加下面这段入口与可手算断言。本篇未执行，数值以实际运行为准（断言中的数字均已按代码逐层手算核对）：

~~~python
# 本块中文说明：对三个网络做形状和参数量的可手算断言检查。
# 可手算预期：LeNet-5 输出 10 类；参数量 156＋2,416＋48,120＋10,164＋850＝61,706。
assert LeNet5()(torch.randn(1, 1, 32, 32)).shape == (1, 10)
assert sum(p.numel() for p in LeNet5().parameters()) == 61706

# 可手算预期：MiniVGG 输出 10 类；参数量 10,272＋55,680＋221,952＋1,290＝289,194。
assert MiniVGG()(torch.randn(1, 3, 32, 32)).shape == (1, 10)
assert sum(p.numel() for p in MiniVGG().parameters()) == 289194

# 可手算预期：TinyResNet 输出 10 类；参数量 928＋37,120＋131,712＋525,568＋2,099,712＋2,570＝2,797,610。
assert TinyResNet()(torch.randn(1, 3, 32, 32)).shape == (1, 10)
assert sum(p.numel() for p in TinyResNet().parameters()) == 2797610

# 可手算预期：BasicBlock(32, 64, stride=2) 把 32×32 降为 16×16，输出 (1, 64, 16, 16)。
blk = BasicBlock(32, 64, stride=2)
assert blk(torch.randn(1, 32, 32, 32)).shape == (1, 64, 16, 16)
# 可手算预期：步幅 1 且通道不变时 shortcut 是恒等映射，0 个参数。
assert isinstance(BasicBlock(32, 32).shortcut, nn.Identity)
assert sum(p.numel() for p in BasicBlock(32, 32).shortcut.parameters()) == 0
~~~

手算口径（便于复核）：每块参数＝卷积权重＋BN 的 2×通道数；卷积不带偏置时是“输入通道×输出通道×核面积”，带偏置再加输出通道数；1×1 shortcut 卷积是“输入通道×输出通道”，接一个 BN；线性层是“输入维×输出维＋输出维”。MiniVGG 三块分别是 10,272、55,680、221,952，头是 1,290；TinyResNet 是 stem 928、layer1 37,120、layer2 131,712、layer3 525,568、layer4 2,099,712、头 2,570。补充检查方法：实际运行时打印 `net(x).shape` 看输出维度，打印 `sum(p.numel() ...)` 与手算对账；`BasicBlock` 的 `shortcut` 打印出来应分别是 `Identity()` 与含 `Conv2d`、`BatchNorm2d` 的 `Sequential`。

## 六、Use It：使用现成工具

`torchvision.models` 提供了上面所有网络的预训练版本。跨家族的调用签名是相同的，这正是主干抽象的意义所在。

~~~python
# 本块中文说明：加载 ResNet-18 与 VGG-16 的 ImageNet 预训练权重并打印参数量。
from torchvision.models import resnet18, ResNet18_Weights, vgg16, VGG16_Weights

r18 = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
r18.eval()

print(f"ResNet-18 params: {sum(p.numel() for p in r18.parameters()):,}")
print(r18.layer1[0])
print()

v16 = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
v16.eval()
print(f"VGG-16   params: {sum(p.numel() for p in v16.parameters()):,}")
~~~

原文解说：ResNet-18 有 1,170 万参数。VGG-16 有 1.38 亿。ImageNet top-1 准确率相近（69.8% 对 71.6%）。残差连接换来了约 12 倍的参数效率优势。这就是为什么 ResNet 变体从 2016 年一直统治到 2021 年 ViT 出现——而且在算力受限的真实部署里仍然占主导。

对于迁移学习，配方永远一样：加载预训练模型，冻结主干，替换分类头。

~~~python
# 本块中文说明：冻结 ResNet-18 主干并把全连接头换成 10 类输出。
for p in r18.parameters():
    p.requires_grad = False
r18.fc = nn.Linear(r18.fc.in_features, 10)
~~~

原文解说：三行。你现在有了一个 10 类 CIFAR 分类器，它继承了 ImageNet 花代价学到的表示。

核对声明：第一段会从网络下载 torchvision 的 ImageNet 预训练权重，本次未下载、未运行；11.7M、138M、69.8%、71.6% 均为原课参考。第二段假设 `r18` 与 `nn` 已在前面定义（`nn` 来自第 1 步导入，独立运行需自行补 `import torch.nn as nn`，补充），且 `r18.fc.in_features` 为 512（补充）。冻结主干后新换的 `nn.Linear` 参数默认 `requires_grad=True`，所以这一步等价于“只训新头”。

## 七、失败模式、原文边界与工程注意

1. 深度本身不是免费的：原文的退化问题说明，超过约 20 层普通卷积网络后训练损失和测试损失一起变差，这是优化失败，不是过拟合，靠更多数据解决不了（原文）。
2. 批归一化不是万能药：原文说它让 VGG-19 能训，但救不了 30 层以上的深度；想在深处继续加层，需要残差连接这类结构改动（原文）。
3. 跳过连接形状不对会直接报错：原文强调步幅或通道数变化时，恒等路径必须换成 1×1、stride=2 的卷积；Ship It 的技能也要检查“步幅变化时缺少 shortcut、shortcut 激活顺序、BN 相对加法的位置”（原文）。
4. 带 BN 的卷积不要偏置：原文说明 `bias=False` 是惯例，因为 BN 的 beta 已经承担偏置，再加卷积偏置是浪费（原文）。
5. “1,000 层最多和 1 层一样差”是表达能力与优化路径上的保证，不是测试准确率的保证；残差连接不会阻止过拟合，也不会自动让模型在数据量小时变好（补充）。
6. 不要一上来就选最大的模型：原文点名 MNIST 不需要 ResNet，MiniVGG 的约 29 万参数对 CIFAR-10 已足够；先看数据规模再选家族（原文＋补充）。
7. 原文“三个数量级”只是修辞：按代码算 61,706 到 2,797,610 约为 45 倍（约 1.7 个数量级）；原文的 CIFAR 准确率（60%/89%/93%）是概括数字，实际结果取决于训练轮数、优化器与数据增强（补充核对）。
8. 迁移学习别漏了模式与冻结：用预训练主干做推理或微调前要 `eval()`（原文代码已调用）；先把主干参数 `requires_grad=False` 再换头；torchvision 的预训练权重需要联网下载，离线环境要提前缓存（补充）。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单：

- `outputs/prompt-backbone-selector.md`——一个提示词：给定任务、数据集大小和算力预算，挑选合适的 CNN 家族（LeNet/VGG/ResNet/MobileNet/ConvNeXt）。
- `outputs/skill-residual-block-reviewer.md`——一个技能：读取 PyTorch 模块并标出跳过连接错误（步幅变化时缺少 shortcut、shortcut 激活顺序、BN 相对加法的位置）。

下面按这两份产出的检查点整理成本课可复用的中文模板（补充）：

~~~markdown
检查所选 CNN 家族：说明任务、数据集大小、算力预算，以及为什么 LeNet/VGG/ResNet/MobileNet/ConvNeXt 中这一档够用；能说清为什么不该直接上更大的模型（例如 MNIST 不需要 ResNet）。
检查形状账：写出输入 (N, C, H, W)，逐层列出卷积核大小、步幅、填充、输出通道与输出特征图尺寸；每次下采样通道是否翻倍、步幅是否为 2。
检查基本块前向顺序：conv → BN → ReLU → conv → BN → 加 shortcut → ReLU；BN 是否在加法之前；带 BN 的卷积是否设了 bias=False。
检查跳过连接：步幅或通道变化时 shortcut 是否为 1×1、stride 相同的卷积＋BN；其余情况是否为 nn.Identity；F(x) 与 shortcut(x) 形状是否一致。
检查分类头：自适应池化 → 展平 → 线性层，输出维度是否等于类别数；通道数是否与最后一个块的输出一致。
检查参数量：逐块手算并与 sum(p.numel() for p in net.parameters()) 对账；区分原课参考数值与自己的实测数值。
检查迁移学习：加载预训练权重后是否 eval()；是否先冻结主干再替换头；新头是否可训练；记录预训练权重的来源与下载要求。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 逐层手算 `TinyResNet` 的参数量，并与 `sum(p.numel() for p in net.parameters())` 比较。参数预算的大部分去了哪里——卷积、BN 还是分类头？验收标准：能列出 stem、四组基本块（含 shortcut）与分类头各自的参数量并加总得到 2,797,610（与 4.4 节代码报数一致）；能指出大头在 layer4 的两个 256 通道基本块，分类头只有 2,570（补充）。
2. **（Medium）** 实现 Bottleneck 块（1×1 → 3×3 → 1×1，带跳过连接），并用它搭一个面向 CIFAR 的 ResNet-50 风格网络。与 `TinyResNet` 比较参数量。验收标准：前向输出形状为 (1, 10)，逐块形状账成立；给出与 `TinyResNet` 的参数量对照表，并能用“3×3 卷积在缩减后的宽度上运行”解释瓶颈设计省在哪里（补充）。
3. **（Hard）** 从 `BasicBlock` 去掉跳过连接，在 CIFAR-10 上分别训练 10 个 epoch 的 34 块“普通”网络和 34 块 ResNet。画出两者的训练损失随 epoch 变化的曲线。复现 He 等人的图 1 结果：普通深层网络收敛到比它的浅层孪生网络更高的损失。验收标准：给出两条训练损失曲线及完整训练配置（优化器、学习率、是否用数据增强）；能观察到普通深层网络的训练损失高于残差版本或对应的浅层对照，并能说明这是优化困难而不是过拟合（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 主干（Backbone） | “就是那个模型” | 产生特征图并送入任务头的那一串卷积块 |
| 残差连接（Residual connection） | “跳过连接” | `y = F(x) + x`；让优化器通过把 F 置零来学恒等映射，从而任意深度都可训练 |
| 基本块（BasicBlock） | “两个 3×3 卷积加一条跳过连接” | ResNet-18/34 的构建块：conv-BN-ReLU-conv-BN-add-ReLU |
| 瓶颈块（Bottleneck） | “1×1 降、3×3、1×1 升” | ResNet-50/101/152 的块；3×3 在缩减后的宽度上运行，所以高通道数时更省 |
| 退化问题（Degradation problem） | “越深越差” | 超过约 20 层普通卷积层后，训练误差和测试误差都上升；靠残差连接解决，而不是靠更多数据 |
| 初始层（Stem） | “第一层” | 把 3 通道输入转成基础特征宽度的初始卷积；ImageNet 常用 7×7、步幅 2，CIFAR 用 3×3、步幅 1 |
| 分类头（Head） | “分类器” | 最后一个主干块之后的层：自适应池化、展平、一个或多个线性层 |
| 迁移学习（Transfer learning） | “预训练权重” | 加载在 ImageNet 上训练的主干，只在自己的任务上微调头 |

完成检查：

- 能按时间顺序说出 LeNet-5、AlexNet、VGG/Inception、ResNet 各贡献的一个新想法。
- 能手算 LeNet-5 的 61,706 个参数，并说清 TinyResNet 各组参数的大头在哪里（0.3 节、4.4 节）。
- 能解释退化问题与 `y = F(x) + x` 的“至少不会更差”论证。
- 能写出 BasicBlock 的前向顺序，并指出步幅或通道变化时 shortcut 换成 1×1 卷积的条件。
- 能区分 BasicBlock 与 Bottleneck 分别服务哪些 ResNet 型号，以及各自的参数取舍。
- 能用 torchvision 加载预训练主干并完成评估模式、冻结主干、替换分类头三步。
- 能判断什么时候不该上大模型，并说明 MNIST 不需要 ResNet 的理由。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为 Phase04 第 03 课的新笔记，按新标准从头撰写。原文内容全译情况：Learning Objectives 4 条、The Problem 2 段、The Concept 8 个小节（含 3 张 mermaid 图、1 个 math 公式块、3 个 ASCII 示意图、1 处 `figure` 引用）、Build It 5 步、Use It 2 段代码与全部解说、Ship It 2 个产出、Exercises 3 题、Key Terms 8 个术语、Further Reading 4 条。3 张 mermaid 图均翻译重画并配读图说明：原文时间线图改为 `flowchart`；原文 `style` 指令统一改为三色 `classDef`；ResNet 图的虚线恒等边改为实线箭头。1 个 `math` 公式块转为 `$$` 并配公式解读；原文没有行内公式需要提升为显示公式。原文代码块跨步骤依赖第 1 步的 `import torch`、`import torch.nn as nn`、`import torch.nn.functional as F`，Use It 第二段也用到 `nn`，已在第三、五、六节标注并在第五节补齐。补充核对 2 处：第 5 步原文“相差三个数量级”与按代码手算的 61,706／289,194／2,797,610（最大约 45 倍、约 1.7 个数量级）不符，正文按代码数字说明这是修辞说法；LeNet“60,000 参数”为约数，代码精确值 61,706 与原课预期输出一致。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

自查结果：

- 计数对照（原文 → 笔记）：LO 4 → 4 条；The Problem 2 段 → 2 段；概念小节 8 → 2.1～2.8 共 8 节；Build It 5 步 → 4.1～4.5 共 5 步；mermaid 3 → 3 张；figure 1 → 1 处提及；math 块 1 → 1 处 `$$`＋公式解读；python 块 7 → 7 块逐字转录（另加第五节补充 2 块，笔记共 9 块）；练习题 3 → 3 题；Key Terms 8 → 8 行；Further Reading 4 → 4 条。
- 代码块比对：从原文抽取的 7 个 python 块去掉笔记首行中文说明后，均在笔记中逐字找到（0 处缺失）。
- 引号检查：围栏外（忽略行内代码）无直引号 `"`、`'`，无 `「」`。
- 静态语法检查：笔记全部 9 个 python 块逐个 `ast.parse` 通过。
- 标题结构：零～十一共 12 个一级小节全部在位、编号连续；2.1～2.8、4.1～4.5 连续。

原文 Further Reading 部分的中译：

- [Deep Residual Learning for Image Recognition（He 等，2015）](https://arxiv.org/abs/1512.03385)——ResNet 论文；每一张图都值得仔细看。
- [Very Deep Convolutional Networks（Simonyan & Zisserman，2014）](https://arxiv.org/abs/1409.1556)——VGG 论文；至今仍是解释“为什么用 3×3”的最佳参考。
- [ImageNet Classification with Deep CNNs（Krizhevsky 等，2012）](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)——AlexNet；终结手工特征时代的论文。
- [Going Deeper with Convolutions（Szegedy 等，2014）](https://arxiv.org/abs/1409.4842)——Inception v1；这种并行卷积核的想法至今仍出现在视觉 Transformer 里。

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
