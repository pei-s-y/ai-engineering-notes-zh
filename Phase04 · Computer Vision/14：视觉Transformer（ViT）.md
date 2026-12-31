# 14：视觉Transformer（ViT）

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/14-vision-transformers) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/14-vision-transformers/docs/en.md)。原题：Vision Transformers (ViT)。原文一句话导语：“把图像切成图块，把每个图块当作一个词，再跑一个标准的 transformer。别回头。”原文元信息：类型 Build；语言 Python；前置第七阶段第 02 课（自注意力）、本阶段第 04 课（图像分类）；时长约 45 分钟。

## 零、初学者先读：把一张图变成“一句话”，再用处理句子的办法处理它

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要先有第七阶段第 02 课（自注意力）的注意力直觉，以及本阶段[第04课](<04：图像分类.md>)的图像分类流水线概念。

### 0.1 先理解这一课在做什么

处理一句话的 transformer 把每个词变成一个向量，让它们互相做注意力。本课的想法粗暴而有效：把一张 224×224 的图切成 14×14＝196 个 16×16 的小图块（patch），每个图块当作一个“词”，再拼一个可学习的 [CLS] 汇总位、给每个位置加上位置嵌入，然后把整串 token 丢进标准 transformer 编码器；跑完后只读 [CLS] 的输出，接一个 MLP 分类头。这就是 ViT 的全部。它的历史很有戏剧性：2020 年刚出来时，在 ImageNet-1k 上输给 ResNet，要先在 ImageNet-21k 或 JFT-300M 上预训练才能反超——人们一度以为“transformer 缺卷积先验，必须海量数据喂”；后来 DeiT 靠强增强＋蒸馏、MAE 靠遮块自监督，证明 ImageNet-1k 上也能把 ViT 训好。到 2026 年，分割、检测、多模态、视频几乎全被 transformer 统治，而它们的地基都是本课要亲手搭的 ViT 块结构。

### 0.2 本课术语先翻成白话

- 图块（patch）＝把图像切成的小方块（如 16×16 像素一块），相当于句子里的一个“词”
- 图块嵌入（patch embedding）＝一个“核大小＝步长＝图块大小”的卷积，一步同时完成切块和线性投影
- class token（[CLS]）＝一个可学习的向量，拼在序列最前面；最后一层它的输出就代表整张图
- 位置嵌入（positional embedding）＝加在每个 token 上的可学习向量，告诉 transformer 每个 patch 原来在图的哪个位置
- pre-LN（Pre-LayerNorm）＝残差结构写成 x＋sublayer(LN(x))，比 post-LN 训深网络更稳，不用 warmup
- 多头自注意力（multi-head self-attention）＝注意力拆成 num_heads 个子空间并行算，再拼回来
- MLP（前馈层）＝两层的全连接：Linear(d→4d) → GELU → Linear(4d→d)
- ViT-B/16＝标准尺寸：dim＝768、深度 12、头数 12、patch 16、图 224，约 86M 参数（原课参考）
- DeiT＝“数据高效的 ViT”：靠强增强＋随机深度＋重复增强＋蒸馏，只用 ImageNet-1k 训练
- MAE（masked autoencoder，掩码自编码器）＝随机遮住 75% 图块、只编码可见部分、训小解码器重建的自监督预训练
- Swin＝窗口注意力：每块只在局部窗口内注意，交替块平移窗口，把 CNN 式局部先验带回来
- ConvNeXt＝按现代配方重新设计的 CNN，证明差距在“训练配方＋架构”而不在“注意力 vs 卷积”
- linear-probe（线性探针）＝冻结骨干、只训一个线性分类头，用来评估特征本身的质量

### 0.3 用小数字走一遍

算例 A 与 B：token 数与注意力的平方代价。

~~~text
算例 A：图块数＝token 数。
  224×224 图、16×16 块：224 ÷ 16 ＝ 14，14 × 14 ＝ 196 个 token；加 [CLS] 后序列长 197
  224×224 图、32×32 块：224 ÷ 32 ＝ 7，7 × 7 ＝ 49 个 token
  224×224 图、8×8 块：224 ÷ 8 ＝ 28，28 × 28 ＝ 784 个 token
  本课 Build It 的小 ViT：64×64 图、16×16 块：64 ÷ 16 ＝ 4，4 × 4 ＝ 16 个 token；加 [CLS] 后 17 个

算例 B：注意力要算的“对数”随 token 数平方地涨。
  49 个 token：49 × 49 ＝ 2,401 对
  197 个 token：197 × 197 ＝ 38,809 对
  785 个 token（784＋[CLS]）：785 × 785 ＝ 616,225 对，约为 197 情形的 15.9 倍（(785 ÷ 197)² ≈ 15.9）
  ——这就是 2.7 节“8×8 图块更细，但 O(n²) 代价涨得凶”的数字版
~~~

算例 C：Build It 小 ViT 的参数量（按默认 dim＝192、depth＝6、num_heads＝3、mlp_ratio＝4、64×64 图、16×16 块、10 类手算）。

| 部件 | 计算 | 参数 |
|---|---|---|
| PatchEmbedding 卷积（含偏置） | 192×3×16×16＋192 | 147,648 |
| cls_token | 192 | 192 |
| pos_embed | 1×17×192 | 3,264 |
| 每个 Block | 384＋148,224＋384＋295,872 | 444,864 |
| 6 个 Block | 444,864×6 | 2,669,184 |
| 末层 LayerNorm | 192×2 | 384 |
| 分类头 Linear(192→10) | 192×10＋10 | 1,930 |
| 合计 | | 2,822,602 |

其中每个 Block 的构成：两个 LayerNorm 各 384；多头注意力 148,224＝in_proj 权重 3×192×192＋in_proj 偏置 3×192＋out_proj 192×192＋192；MLP 295,872＝(192×768＋768)＋(768×192＋192)。合计 2,822,602≈2.8M，与原文“About 2.8M parameters”吻合。用同样的办法核对 ViT-B/16（dim＝768、depth＝12、heads＝12）：每块 7,087,872、12 块 85,054,464，加嵌入与末层 LN 约 85.8M（不含分类头）——与原文“86M”（原课参考）一致。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按原课 Build It 顺序读四段：`PatchEmbedding`（第 1 步，一个卷积＋flatten＋transpose）→ `Block`（第 2 步，pre-LN＋多头自注意力＋MLP）→ `ViT` 类（第 3 步，把图块、[CLS]、位置嵌入、N 个块和分类头串起来，末尾四行是实例化小 ViT 并打印的顶层演示代码）→ 第 4 步健全性检查（拿第 3 步的 `vit` 做一次单图前向）。核心数据结构是张量形状的变化链：`(N, 3, 64, 64)` → 卷积 `(N, 192, 4, 4)` → `flatten(2).transpose(1, 2)` 后 `(N, 16, 192)` → 拼 [CLS] 后 `(N, 17, 192)` → 过 6 个 Block 形状不变 → 取 `x[:, 0]` 过 LN 与 Linear 得 `(N, 10)`。原文缺口：第 2、4 步的代码块不带 import（依赖第 1 步的 `import torch` 与 `import torch.nn as nn`），第 4 步还依赖第 3 步实例化的 `vit` 变量；原文只做前向、没有训练循环。第五节补一个单文件入口与可手算断言。原文没有 math 公式块，唯一一处行内公式 $O(n^2)$ 保留在 2.7 节。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么“核大小＝步长＝16”的一个卷积就够了，不需要先切块再投影？

**参考答案：** 步长等于核大小时，卷积的每个输出位置恰好对应一个互不重叠的 16×16 图块；这一层卷积等价于把每个图块拉直成 768 维向量后乘同一个投影矩阵——切块和线性投影一次完成。

**问题2：** [CLS] token 和位置嵌入分别解决什么问题？

**参考答案：** 注意力本身对输入顺序不敏感（把 token 打乱、注意力输出跟着乱序，信息不变），位置嵌入把“这个 patch 在图里哪个位置”加回每个 token；[CLS] 则是一个可学习的“汇总位”，N 个块跑完后它的输出被当作整张图的全局表示，分类头只读它，省掉了对 196 个 token 做池化。

**问题3：** “ViT 需要海量预训练数据”这句话是怎么来的，后来又为什么不成立了？

**参考答案：** ViT 没有卷积的局部性与平移等变先验，这些先验得从数据里重新学：ImageNet-1k 上从零训练输给 ResNet，ImageNet-21k／JFT-300M 预训练后才反超，于是有了这句话。DeiT 用强增强＋随机深度＋重复增强＋蒸馏、MAE 用遮块自监督，把“学先验”的成本降下来，ImageNet-1k 也能训好——问题不在架构，在训练配方。

能答上这三问，再看下面的架构图与代码就顺了。

---

## 一、这一课解决什么问题？

十年来，卷积就是计算机视觉的同义词。CNN 有很强的归纳偏置（inductive bias）——局部性、平移等变性——没人觉得它们可以被替代。然后 Dosovitskiy et al.（2020）证明：一个朴素的 transformer 直接作用在展平的图像图块上、完全不带任何卷积机制，就能在足够大的规模上追平或超过最好的 CNN。

问题出在“规模”两个字上。在 ImageNet-1k 上训练的 ViT 输给了 ResNet。先在 ImageNet-21k 或 JFT-300M 上预训练、再在 ImageNet-1k 上微调的 ViT 则反超（以上数值均为原课参考）。当时的结论是：transformer 缺少有用的先验，但能从足够多的数据里把它们学出来。后续工作（DeiT、MAE、DINO）表明：只要训练配方对——强增强、自监督预训练、蒸馏——ViT 在小数据上也能训好。

到 2026 年，纯 CNN 在边缘设备上仍有竞争力（ConvNeXt 是其中最强的），但 transformer 统治了其余一切：分割（Mask2Former、SegFormer）、检测（DETR、RT-DETR）、多模态（CLIP、SigLIP）、视频（VideoMAE、VJEPA）。ViT 的块结构，就是那个你必须掌握的结构。

原课学习目标（Learning Objectives）的翻译：

- 从零实现图块嵌入、可学习位置嵌入、class token 和 transformer 编码器块，搭出一个最小 ViT。
- 解释为什么 ViT 曾被认为需要海量预训练数据，直到 DeiT 和 MAE 证明并非如此。
- 从架构先验的角度（无先验、局部窗口注意力、卷积骨干）比较 ViT、Swin 与 ConvNeXt。
- 用 `timm` 与标准的 linear-probe／fine-tune 配方，在小数据集上微调一个预训练 ViT。

## 二、核心概念与推导

### 2.1 流水线

原文用一张图给出从图像到分类结果的整条链路：

```mermaid
flowchart LR
    IMG["图像<br/>(3, 224, 224)"] --> PATCH["图块嵌入<br/>卷积 16×16，步长 16<br/>→ (768, 14, 14)"]
    PATCH --> FLAT["展平成<br/>(196, 768) 个 token"]
    FLAT --> CAT["前置<br/>[CLS] token"]
    CAT --> POS["加上可学习的<br/>位置嵌入"]
    POS --> ENC["N 个 transformer<br/>编码器块"]
    ENC --> CLS["取 [CLS]<br/>token 的输出"]
    CLS --> HEAD["MLP 分类器"]

    classDef embedFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef encFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef headFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class IMG,PATCH,FLAT,CAT,POS embedFill
    class ENC encFill
    class CLS,HEAD headFill
```

（对应原文 mermaid 图翻译重画：蓝色＝从图像到 token 序列的准备段（图像、图块嵌入、展平、前置 [CLS]、位置嵌入），黄色＝N 个 transformer 编码器块，绿色＝读 [CLS] 输出并分类的头；原文只用 style 给 PATCH、ENC、HEAD 三个节点上色，本图按三色 classDef 把同类节点归组上色，无跨子图虚线。）读图两句：图像先被切成图块、每块变成一个 token，加上 [CLS] 与位置信息后进一串 transformer 块；最后只取 [CLS] 的输出送分类器，patch token 的输出不直接参与分类。

七步。图块 → token → 注意力 → 分类器。每一个变体（DeiT、Swin、ConvNeXt、MAE 预训练）都只改这七步中的一两步，其余照旧。

### 2.2 图块嵌入（Patch embedding）

第一个卷积是全部秘密。核大小 16、步长 16，于是一张 224×224 的图变成 14×14 网格的 16×16 图块，每块被投影成一个 768 维嵌入。这单独一个卷积同时完成了“切块”和“线性投影”。

~~~text
输入：    (3, 224, 224)
卷积（3 -> 768，k=16，s=16，无 padding）：
输出：    (768, 14, 14)
空间展平：(196, 768)
~~~

196 个图块＝196 个 token。每个 token 的特征维度是 768（ViT-B）、1024（ViT-L）或 1280（ViT-H）。

### 2.3 class token

一个单独的可学习向量，拼在序列最前面：

~~~text
tokens = [CLS; patch_1; patch_2; ...; patch_196]   形状 (197, 768)
~~~

过 N 个 transformer 块之后，[CLS] 的输出就是整张图的全局表示。分类头只读这一个向量。

### 2.4 位置嵌入（Positional embedding）

transformer 没有内建的空间位置概念。给每个 token 加一个可学习向量：

~~~text
tokens = tokens + learned_pos_embedding   （同为 (197, 768) 形状）
~~~

这个嵌入是模型的参数；基于梯度的训练会把它调整到适配二维图像结构。二维正弦位置编码这类替代方案存在，但实践中很少用。

### 2.5 Transformer 编码器块

标准结构。多头自注意力、MLP、残差连接、pre-LayerNorm。

~~~text
x = x + MSA(LN(x))
x = x + MLP(LN(x))

MLP 是带 GELU 的两层：Linear(d -> 4d) -> GELU -> Linear(4d -> d)
~~~

ViT-B/16 堆 12 个这样的块，每块 12 个注意力头，总计 86M 参数（原课参考）。

### 2.6 为什么用 pre-LN

早期的 transformer 用 post-LN（`x = LN(x + sublayer(x))`），不加 warmup 就很难训过 6～8 层。pre-LN（`x = x + sublayer(LN(x))`）不用 warmup 也能稳定训练更深的网络。每一个 ViT、每一个现代 LLM，用的都是 pre-LN。

### 2.7 图块大小的权衡

- 16×16 图块 → 196 个 token，标准。
- 32×32 图块 → 49 个 token，更快但分辨率更低。
- 8×8 图块 → 784 个 token，更细，但 $O(n^2)$ 的注意力代价涨得太凶。

图块越大＝token 越少＝越快，但空间细节越少。SwinV2 在分层窗口里用 4×4 图块。

### 2.8 DeiT 的 ImageNet-1k 训练配方

原始 ViT 要靠 JFT-300M 才能打赢 CNN。DeiT（Touvron et al., 2020）只靠四项改动、只在 ImageNet-1k 上，就把 ViT-B 训到了 81.8% top-1（原课参考）：

1. 重度增强：RandAugment、Mixup、CutMix、Random Erasing。
2. 随机深度（stochastic depth，训练时随机丢弃整个块）。
3. 重复增强（同一张图每批采 3 次）。
4. 从 CNN 教师蒸馏（可选，进一步提升精度）。

每一个现代 ViT 训练配方，都是 DeiT 的后代。

### 2.9 Swin vs ConvNeXt

- **Swin**（Liu et al., 2021）——窗口注意力。每个块只在局部窗口内做注意力；交替的块平移窗口，让信息跨窗口混合。在保留注意力算子的同时，把 CNN 式的局部先验带回来。
- **ConvNeXt**（Liu et al., 2022）——重新设计的 CNN，刻意对齐 Swin 的架构选择（深度可分离卷积、LayerNorm、GELU、倒瓶颈）。它证明差距不在“注意力 vs 卷积”，而在“现代训练配方＋架构”。

2026 年，ConvNeXt-V2 与 Swin-V2 都是生产级水平；选哪个取决于你的推理栈（ConvNeXt 对边缘设备编译更友好）和预训练语料。

### 2.10 MAE 预训练

掩码自编码器（Masked Autoencoder，He et al., 2022）：随机遮住 75% 的图块，让编码器只处理可见的 25%，再训一个小解码器，从编码器的输出重建被遮住的图块。预训练完成后，丢掉解码器，微调编码器。

MAE 让 ViT 只用 ImageNet-1k 就能训练、拿下 SOTA，是当前默认的自监督配方。

原文此处配有名为 batchnorm-inference 的插图（本笔记未收录原图）。（补充：插图名指向“BatchNorm 推理”，与本节 MAE 主题的关联原文未作说明，本笔记按原位置仅保留提及，不转述其内容。）

## 三、操作前准备

前置知识：第七阶段第 02 课（自注意力）的 Q/K/V、缩放点积与多头机制；本阶段[第04课](<04：图像分类.md>)的分类流水线；图块嵌入的输出尺寸可对照[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)的卷积输出尺寸公式手算。

运行环境：Windows 或 WSL 均可；Python 3.10 以上（本机静态检查用 3.12）。依赖按原文 import 列表：`torch` 与 `torch.nn`（第 1 步统一导入）；Use It 另需 `timm`（`python -m pip install timm`，本篇未安装、未联网）。

原文缺的导入声明（供第五节呼应）：Build It 第 2、4 步的代码块不带 import，复用第 1 步的 `import torch` 与 `import torch.nn as nn`；第 4 步依赖第 3 步末尾实例化的 `vit` 变量。四步按顺序放进同一个文件即可运行。另外，原文只有前向与形状检查，没有训练循环、损失函数与优化器——这是本课的范围设定，不是缺口。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 4 步，以下代码逐字转录（仅在各块首行加中文说明，不改逻辑）；第 1 步自带导入，第 2～4 步按顺序复用。

### 4.1 第 1 步：图块嵌入

原文导语之后的话：“一个卷积、一次展平、一次转置。这就是‘图像变 token’的全部步骤。”默认参数对应小配置（64×64 图、16×16 块、192 维）；对 224×224 图取 dim＝768 就得到 (N, 196, 768)。`flatten(2)` 把 (N, dim, 4, 4) 的两个空间维压成一维，`transpose(1, 2)` 再交换成 (N, 16, dim)——transformer 要的是“序列在前”。

~~~python
# 本块中文说明：图块嵌入——一个卷积把图像切成图块并线性投影成 token。
import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, patch_size=16, dim=192, image_size=64):
        super().__init__()
        assert image_size % patch_size == 0
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.num_patches = num_patches

    def forward(self, x):
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)
~~~

### 4.2 第 2 步：Transformer 块

原文导语：“Pre-LN、多头自注意力、带 GELU 的 MLP、残差连接。”核对（补充）：`forward` 里对 `self.ln1(x)` 连调三次，是 q、k、v 共用同一个 pre-LN 输出的写法；`need_weights=False` 表示不需要返回注意力权重。

~~~python
# 本块中文说明：pre-LN 的 transformer 编码器块（多头自注意力＋MLP＋残差）。
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x
~~~

原文块后说明：`nn.MultiheadAttention` 负责分头、缩放点积和输出投影。`batch_first=True` 让形状是 `(N, seq, dim)`。

### 4.3 第 3 步：ViT 主体

原文块后说明：“约 2.8M 参数——一个 CPU 上也跑得动的小 ViT。真正的 ViT-B 是 86M；同一份类定义改成 `dim=768, depth=12, num_heads=12` 即可。”补充核对：0.3 算例 C 手算总参数 2,822,602，打印的 `params` 应显示 2,822,602、`output` 形状为 (2, 10)（可手算预期，需实际运行核对）。`pos_embed` 的形状是 (1, num_patches＋1, dim)，多出的 1 正是 [CLS] 的位置；两个 `trunc_normal_` 把它们从全零初始化成 std＝0.02 的截断正态。块末四行是顶层演示代码。

~~~python
# 本块中文说明：把图块嵌入、[CLS]、位置嵌入、N 个块和分类头串成完整 ViT，并实例化小模型。
class ViT(nn.Module):
    def __init__(self, image_size=64, patch_size=16, in_channels=3,
                 num_classes=10, dim=192, depth=6, num_heads=3, mlp_ratio=4):
        super().__init__()
        self.patch = PatchEmbedding(in_channels, patch_size, dim, image_size)
        num_patches = self.patch.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.blocks = nn.ModuleList([
            Block(dim, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x = self.patch(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x[:, 0])
        return self.head(x)

vit = ViT(image_size=64, patch_size=16, num_classes=10, dim=192, depth=6, num_heads=3)
x = torch.randn(2, 3, 64, 64)
print(f"output: {vit(x).shape}")
print(f"params: {sum(p.numel() for p in vit.parameters()):,}")
~~~

### 4.4 第 4 步：健全性检查——单张图推理

原文导语：“应当无报错地跑通。概率和为 1。”（补充：随机初始化的模型，logits 数值本身没有意义，这一步只查形状与 softmax 归一。）

~~~python
# 本块中文说明：单张图前向的健全性检查，打印 logits 与 softmax 概率。
logits = vit(torch.randn(1, 3, 64, 64))
print(f"logits: {logits}")
print(f"probs:  {logits.softmax(-1)}")
~~~

## 五、把代码运行起来：补充入口与检查

原文 4 步代码是分开的片段：第 2、4 步缺 import（第 1 步已有），第 4 步依赖第 3 步实例化的 `vit`；第 3 步末尾还有顶层演示代码。下面的补充入口（补充，非原课代码）把第 1～4 步的类按顺序放进同一个文件后，接上 `main()` 与可手算断言。**本篇不运行任何代码，标注“可手算预期”的断言由手算得出（对照 0.3 节），输出数值以实际运行为准。**

~~~python
# 本块中文说明：补充 main 式入口——形状与参数量的可手算断言（需放在第 1～4 步代码之后；未执行）。
def main():
    pe = PatchEmbedding(in_channels=3, patch_size=16, dim=192, image_size=64)
    # 可手算预期（对照 0.3 算例 A）：64÷16＝4，4×4＝16 个图块。
    assert pe.num_patches == 16
    # 可手算预期：(1, 3, 64, 64) → 卷积 (1, 192, 4, 4) → 展平转置 (1, 16, 192)。
    assert tuple(pe(torch.randn(1, 3, 64, 64)).shape) == (1, 16, 192)
    # 可手算预期：224÷16＝14，14×14＝196 个图块，ViT-B 的输入规模。
    pe224 = PatchEmbedding(3, 16, 768, 224)
    assert pe224.num_patches == 196
    assert tuple(pe224(torch.randn(1, 3, 224, 224)).shape) == (1, 196, 768)

    vit = ViT(image_size=64, patch_size=16, num_classes=10, dim=192, depth=6, num_heads=3)
    # 可手算预期（对照 0.3 算例 A）：16 个图块＋[CLS]＝17 个 token；输出 (2, 10)。
    x = torch.randn(2, 3, 64, 64)
    assert tuple(vit(x).shape) == (2, 10)
    # 可手算预期（对照 0.3 算例 C）：按代码结构手算总参数 2,822,602（约 2.8M，与原文一致；
    # 若所用 PyTorch 版本改变 MultiheadAttention 的参数布局，此断言需实际运行核对）。
    assert sum(p.numel() for p in vit.parameters()) == 2_822_602

    # 可手算预期：pre-LN 残差不改变序列长度与维度，(1, 17, 192) 进、(1, 17, 192) 出。
    blk = Block(dim=192, num_heads=3)
    assert tuple(blk(torch.randn(1, 17, 192)).shape) == (1, 17, 192)

    # 第 4 步健全性检查：softmax 后每行概率和为 1。
    logits = vit(torch.randn(1, 3, 64, 64))
    probs = logits.softmax(-1)
    assert torch.allclose(probs.sum(-1), torch.ones(1), atol=1e-6)


if __name__ == "__main__":
    main()
~~~

补充检查方法：把第 1～4 步的类与本入口放进同一个 `.py` 文件、在装好 `torch` 的环境里运行；逐个图块手数 token（`num_patches` 断言）、逐层追形状（`(1, 3, 64, 64)`→`(1, 16, 192)`→`(1, 17, 192)`→`(2, 10)`）；参数量断言依赖 PyTorch 对 `nn.MultiheadAttention` 的参数布局（in_proj／out_proj），需实际运行核对。训练相关的数值（准确率、损失）本课原文没有给出，本篇也不虚构。

## 六、Use It：使用现成工具

原文正文：`timm` 把每一种 ViT 变体连同 ImageNet 预训练权重一起打包好了。一行搞定：

~~~python
# 本块中文说明：timm 一行创建带 ImageNet 预训练权重的 ViT-B/16。
import timm

model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=10)
~~~

到 2026 年，`timm` 是视觉 transformer 的生产默认选项。支持 ViT、DeiT、Swin、Swin-V2、ConvNeXt、ConvNeXt-V2、MaxViT、MViT、EfficientFormer，以及同一 API 之下的几十个其他模型。

做多模态（图像＋文本）时，`transformers` 提供 CLIP、SigLIP、BLIP-2、LLaVA。它们里面的图像编码器全都是 ViT 变体。

核对声明（补充）：`pretrained=True` 首次运行会联网下载 ImageNet 权重（本篇不联网、不下载）；`num_classes=10` 会替换掉预训练的分类头。微调与 linear-probe 的通用做法可对照本阶段[第05课](<05：迁移学习与微调.md>)。

## 七、失败模式、原文边界与工程注意

1. （原文）ViT 缺卷积先验是结构性的：局部性、平移等变性要靠数据重新学，ImageNet-1k 从零训练输给 ResNet；小数据上用 ViT，先想 DeiT 式增强＋蒸馏或 MAE 自监督，别硬从零训。
2. （原文＋补充）注意力对序列长度是 $O(n^2)$：8×8 图块 785 个 token 的注意力对数约是 16×16 情形（197 个）的 15.9 倍（0.3 算例 B）。改小 patch 前先算 token 数与显存。
3. （补充）位置嵌入的形状必须与序列长度对齐：`pos_embed` 是 (1, num_patches＋1, dim)，换图像尺寸或 patch 大小后忘了重建它，是最常见的移植 bug——原课 Ship It 的检查技能查的正是这个。
4. （原文）post-LN 不加 warmup 很难训过 6～8 层；自己搭块时把 LN 放进残差分支内（pre-LN），ViT 与现代 LLM 全是这么做的。
5. （原文，原课参考）“DeiT 81.8% top-1”“MAE 拿下 SOTA”“ViT-B 86M 参数”等数值是原课转述的论文结果，不是本机实测。
6. （补充）第 3 步打印的具体数值原文未展示，本笔记的 (2, 10) 与 2,822,602 是“可手算预期”，需实际运行核对；`assert image_size % patch_size == 0` 意味着图像边长必须被 patch 整除，否则直接断言失败。
7. （补充）教学用小 ViT（dim＝192、depth＝6）没有随机深度、重复增强等 DeiT 配件，也没带 MAE；它的收敛行为不能当生产配方的参考。多头注意力里头数必须整除 dim（192÷3＝64），否则报错。
8. （原文）选骨干看推理栈与语料：ConvNeXt 对边缘设备编译更友好；`timm` 与 `transformers` 里多模态模型的图像侧都是 ViT 变体，学一个块结构等于学了它们的图像编码器。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单：

- `outputs/prompt-vit-vs-cnn-picker.md`——一个提示词：依据数据集大小、算力与推理栈，在 ViT、ConvNeXt、Swin 之间做选型。
- `outputs/skill-vit-patch-and-pos-embed-inspector.md`——一个技能：核对一个 ViT 的图块嵌入与位置嵌入形状是否与模型期望的序列长度一致，抓最常见的移植 bug。

以上两个文件是原课列出的产出物，本笔记未生成或收录其内容；下面给出可直接复用的中文检查模板（补充）：

~~~markdown
ViT 检查模板（补充，不是原课产出原文）：

- 任务与骨干：分类／检测／分割／多模态？ViT（无先验）、Swin（局部窗口先验）、
  ConvNeXt（卷积先验）各自的适用场景写清楚；边缘设备优先评估 ConvNeXt。
- patch 大小与序列长度：patch＝16／32／8？token 数＝(H÷patch)×(W÷patch)＋1 个 [CLS]；
  注意力代价按 O(n²) 涨，写清序列长度与显存预算。
- 形状对齐：pos_embed 是 (1, num_patches＋1, dim) 吗？换图像尺寸后重建了吗？
  [CLS] 拼在 dim=1 上、分类头是否只读 x[:, 0]？
- 块结构：pre-LN（x＋sublayer(LN(x))）还是 post-LN？深度、头数、mlp_ratio 写清楚；
  头数必须整除 dim。
- 训练配方：从零／预训练＋微调／linear-probe？小数据用 DeiT 式增强＋蒸馏还是 MAE 自监督？
- 工具与权重：timm 还是 transformers？pretrained 权重的许可证、输入尺寸与归一化参数核对了吗？
  离线环境先缓存权重。
- 数值标注：所有未实际运行的数字标“原课参考”或“需实际运行核对”。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 打印上面小 ViT 一次前向中每个中间张量的形状。确认：输入 (N, 3, 64, 64) → 图块 (N, 16, 192) → 加 CLS 后 (N, 17, 192) → 分类器输入 (N, 192) → 输出 (N, num_classes)。验收标准：形状链逐级列出且与 0.3 算例 A 的 token 数一致；能指出每次形状变化发生在哪一行代码（`flatten(2).transpose(1, 2)`、`torch.cat`、`x[:, 0]`）（补充）。
2. **（Medium）** 在[第04课](<04：图像分类.md>)的合成 CIFAR 数据集上微调一个预训练的 timm ViT-S/16，与同数据上的 ResNet-18 微调对比。报告训练时间与最终准确率。验收标准：两个模型用同一数据划分与训练预算；训练时间与最终准确率两个数字注明为实测；能讨论差异来自架构先验还是预训练语料（补充）。
3. **（Hard）** 为上面的迷你 ViT 实现 MAE 预训练：随机遮住 75% 的图块，训练编码器＋一个小解码器来重建被遮住的图块。评估预训练前后在合成数据上的 linear-probe 准确率。验收标准：被遮比例确为 75%（16 个图块遮 12 个，编码器只吃可见的 4 个）；报告预训练前后 linear-probe 准确率的对比并注明为实测；能说明重建损失只算在被遮图块上、[CLS] 通常不参与遮罩（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 图块嵌入（Patch embedding） | “第一个卷积” | 核大小＝步长＝图块大小的卷积；把图像变成一网格的 token 嵌入 |
| class token（Class token） | “[CLS]” | 拼在 token 序列最前面的可学习向量；它的最终输出是整图的全局表示 |
| 位置嵌入（Positional embedding） | “learned pos” | 加在每个 token 上的可学习向量，让 transformer 知道每个 patch 来自哪里 |
| pre-LN（Pre-LN） | “子层前做 LayerNorm” | 稳定的 transformer 变体：x＋sublayer(LN(x))，而不是 LN(x＋sublayer(x)) |
| 多头注意力（Multi-head attention） | “并行注意力” | 标准 transformer 注意力拆成 num_heads 个独立子空间，之后再拼回来 |
| ViT-B/16 | “Base、patch 16” | 标准尺寸：dim＝768、depth＝12、heads＝12、patch_size＝16、image＝224；约 86M 参数 |
| DeiT | “数据高效的 ViT” | 只在 ImageNet-1k 上靠强增强训练的 ViT；证明大规模预训练数据并非必需 |
| MAE | “掩码自编码器” | 自监督预训练：遮 75% 图块、重建；当前主导的 ViT 预训练配方 |

完成检查：

- 能手算 224×224 图在 patch 16／32／8 下的 token 数（196／49／784）与加 [CLS] 后的序列长度。
- 能说清 patch 嵌入的那一个卷积怎样同时完成切块与投影，并手算其参数量。
- 能写出 pre-LN 与 post-LN 的差别，并说出哪个不用 warmup 也能训深网络。
- 能解释 [CLS] 与位置嵌入各自解决什么问题。
- 能讲出 ViT“先要大数据、后又被 DeiT／MAE 翻案”的来龙去脉。
- 能从架构先验角度比较 ViT、Swin、ConvNeXt，并用 timm 一行加载预训练模型。
- 能手算小 ViT 的总参数 2,822,602（约 2.8M），核对原文说法。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为新笔记，按新标准从头撰写，只读取原文与规则，未改动仓库其他文件。原文内容全译情况：Learning Objectives 4 条；The Problem 3 段；The Concept 10 个小节（2.1 流水线、2.2 图块嵌入、2.3 class token、2.4 位置嵌入、2.5 Transformer 编码器块、2.6 为什么用 pre-LN、2.7 图块大小的权衡、2.8 DeiT 配方、2.9 Swin vs ConvNeXt、2.10 MAE 预训练）；Build It 4 步（4 个 python 块）；Use It 1 段导语＋1 个代码块＋2 段正文；Ship It 2 个产出；Exercises 3 题（Easy／Medium／Hard 标签按原文直译保留）；Key Terms 8 个术语；Further Reading 4 条。译入并重画 mermaid 图 1 张（2.1 流水线；原文用 style 给 3 个节点上色，本笔记统一为三色 classDef 归组上色，无跨子图虚线）。公式 0 处——原文没有 math 块；唯一一处行内公式 $O(n^2)$（2.7 节）按规则原样保留，未提升为显示公式，故无公式解读段。原文 4 个无语言标注的围栏块（图块嵌入尺寸链、class token 拼接、位置嵌入相加、编码器块两行式）全部转为 `~~~text` 并翻译英文标注。原文缺依赖：Build It 第 2、4 步的 import 依赖第 1 步、第 4 步依赖第 3 步实例化的 `vit`，已在第三节说明并在第五节补齐单文件入口与可手算断言。与原文对不上的勘误：无；补充核对 1 处——原文“About 2.8M parameters”经按代码结构手算为 2,822,602，一致。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

静态检查结果（2026-12-29，临时脚本 `p4check_14_check.py` 存于 `C:\Users\FTS5S40\AppData\Local\Temp\opencode`）：

- 原文计数对照：Learning Objectives 4／4，The Problem 3 段／3，概念小节 10／10，Build It 步数 4／4，mermaid 图 1／1，figure 1／1（batchnorm-inference，仅保留提及），`math` 块 0（行内 $ 1 处保留），原文 python 块 5／5，无语言围栏块 4／4（转为 `~~~text`），练习题 3／3，Key Terms 8 行／8，Further Reading 4／4。
- 围栏代码块：原文 5 个 python 块在笔记中逐字存在（去掉首行中文说明后比对通过）；笔记 python 块共 6 个（原文逐字转录 5 个＋第五节补充入口 1 个）；`~~~text` 块共 6 个（原文 4 个＋0.3 节算例 1 个＋MIT 许可 1 个）；`~~~markdown` 模板 1 个。
- ast.parse：正文 6 个 python 块全部通过静态语法检查。
- 引号检查：围栏外、行内代码外无半角直引号与直角引号。
- 标题结构：零～十一全部在位；0.1–0.5、2.1–2.10、4.1–4.4 编号连续。
- 未运行任何代码；手算断言与“需实际运行核对”的标注见第五节。

原文 Further Reading 部分的中译：

- [An Image is Worth 16x16 Words (Dosovitskiy et al., 2020)](https://arxiv.org/abs/2010.11929)——ViT 论文。
- [DeiT: Data-efficient Image Transformers (Touvron et al., 2020)](https://arxiv.org/abs/2012.12877)——怎样只在 ImageNet-1k 上训练 ViT。
- [Masked Autoencoders are Scalable Vision Learners (He et al., 2022)](https://arxiv.org/abs/2111.06377)——MAE 预训练。
- [timm documentation](https://huggingface.co/docs/timm)——你将在生产中用到的每一个视觉 transformer 的参考。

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
