# 17：自监督视觉——SimCLR、DINO与MAE

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/17-self-supervised-vision) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/17-self-supervised-vision/docs/en.md)。原题：Self-Supervised Vision — SimCLR, DINO, MAE。原文一句话导语：“标签是监督视觉的瓶颈。自监督预训练把它去掉：从 1 亿张无标注图像学视觉特征，再在 1 万张有标注图像上微调。”原文元信息：类型 Learn＋Build；语言 Python；前置[第04课](<04：图像分类.md>)（图像分类）、[第14课](<14：视觉Transformer（ViT）.md>)（ViT）；时长约 75 分钟。

## 零、初学者先读：不靠标签，让模型自己给自己出题

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。建议先有[第04课](<04：图像分类.md>)的监督分类训练经验与[第14课](<14：视觉Transformer（ViT）.md>)的 ViT 图块化输入概念。

### 0.1 先理解这一课在做什么

监督学习要人给每张图打标签：ImageNet 的 130 万张标注据估计花了 1000 万美元，医疗、工业数据更小更贵。自监督的思路是：不找人标，让模型从图像自身“出题”——同一张图裁两份，问“这两个视图是不是同一张图”（SimCLR 的对比学习）；遮住 75% 的图块让模型补全（MAE 的掩码重建）；让学生网络去追一个缓慢移动的教师网络（DINO 的教师—学生蒸馏）。为了把这些“假任务”做好，模型被迫学会图像的语义内容。预训练结束后丢掉做题用的头，编码器就是一个现成的特征提取器，下游任务通常加个线性头就够用。本课把三个流派各自优化什么讲清楚，并从零实现 InfoNCE 损失与 MAE 式掩码。

### 0.2 本课术语先翻成白话

- 自监督学习（self-supervised learning）＝不用人工标签，从数据自身构造训练信号
- 前置任务（pretext task）＝给模型出的“假任务”，逼它学特征；预训练完就丢掉
- 对比学习（contrastive learning）＝同一图像的两个视图拉近、不同图像的视图推开
- 正样本对（positive pair）＝同一张图经两次随机增强得到的两个视图
- 负样本（negatives）＝同一批次里其他图像的视图
- InfoNCE 损失（InfoNCE loss）＝对比学习的目标函数：在余弦相似度上做 softmax 交叉熵
- 温度（temperature，tau）＝除在相似度上的缩放系数：tau 越小，损失越“尖锐”
- 投影头（projection head）＝编码器后面接的小 MLP，对比损失算在它的输出上
- 教师—学生（teacher-student）＝学生在线学习，教师是学生的 EMA，提供稳定目标
- EMA（exponential moving average）＝指数移动平均：旧权重占大头，慢慢吸收新权重
- 中心化（centering）＝教师输出减去各维均值，防止某一维独大
- 锐化（sharpening）＝教师输出除以小温度，防止输出坍缩成均匀分布
- 掩码重建（masked reconstruction）＝遮住大部分图块，让模型补被遮的像素
- 线性探针（linear probe）＝冻结编码器、只训一个线性分类器的标准评估法
- 表示坍缩（representation collapse）＝编码器对所有输入输出同一向量的失败模式

### 0.3 用小数字走一遍

**InfoNCE 小例（可手算）。** 批次里只有 2 张图像（N＝2），每张 2 个视图，共 4 个视图；向量取单位向量；先取温度 tau＝1 方便手算。按 `info_nce` 的拼接顺序 z＝[A₁, B₁, A₂, B₂]（下标 1、2 是两个视图）。

对齐好的情形：图像 A 的两个视图都是 [1,0]，图像 B 的两个视图都是 [0,1]。对第 1 行（A₁）：与自己的相似度被掩成 −∞，与 B₁ 的相似度是 0，与 A₂（正样本）是 1，与 B₂ 是 0。logits＝[−∞, 0, 1, 0]，交叉熵目标指向 A₂ → 命中概率＝e/(e＋2)≈0.576，损失＝−ln 0.576＝ln(1＋2/e)≈0.551。四行完全对称，平均损失≈0.551。

随机对齐的情形：四个视图两两正交（4 维单位向量：A₁=[1,0,0,0]、B₁=[0,1,0,0]、A₂=[0,0,1,0]、B₂=[0,0,0,1]）。每行 logits＝[−∞, 0, 0, 0] → 命中概率＝1/3 → 损失＝ln 3≈1.099，恰好等于公式 log(2N−1)＝log 3。这正是原文第 3 步“随机对给 log(2N−1)”在 N＝2 时的样子；N＝16 时是 log 31≈3.43。（补充：本例所有非自身相似度全为 0，是温度恰好不起作用的特例；一般的随机嵌入相似度参差不齐，降温会让损失上升——那是练习 1 要验证的现象。）

温度的作用：对齐情形取 tau＝0.1，logits 变为 [−∞, 0, 10, 0] → 损失＝ln(1＋2e⁻¹⁰)≈9.1×10⁻⁵，接近 0。温度越低，“对与错”的 logit 差被放得越大，损失越尖锐。

**MAE 掩码计数（可手算）。** 224×224 输入按 16×16 切块 → 14×14＝196 块（正是原文第 4 步的 num_patches＝196）；mask_ratio＝0.75 时 n_keep＝int(196×0.25)＝49 个可见、147 个被掩。8 块的小例 → int(8×0.25)＝2 个可见、6 个被掩。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按顺序读四个部分：第 1 步的 `TwoViewDataset`（数据侧：一张图出两个增强视图）→ 第 2 步的 `info_nce`（损失侧：核心张量运算 `z @ z.T`）→ 第 3 步的健全性检查（只吃随机张量，不需要数据集）→ 第 4 步的 `random_mask_indices`（MAE 的掩码采样）。核心数据结构：`z1`、`z2` 是 (N, D) 的 L2 归一化嵌入；`sim` 是 (2N, 2N) 相似度矩阵；`visible`/`masked` 是图块下标张量。原文导入基本齐全（torch、torchvision.transforms、F 各自在块内 import），但第 3 步的块单独运行会缺 `F`（它的 import 在第 2 步的块里）；Use It 的 `pil_image` 原文未定义——第五节核对。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么 SimCLR 批次 32 会失败、512 行得通？

**参考答案：** InfoNCE 里每个正样本的损失分母是批内所有其他视图。批次 32 时每个视图只有 2×32−2＝62 个负样本，负样本不足以把“不同图像应远离”的约束铺开；批次 512 时约有 1022 个负样本，损失才有效。MoCo 用由过往批次组成的动量队列把负样本数量与批次大小解耦。

**问题2：** DINO 没有负样本，为什么不会坍缩成“输出常数”？

**参考答案：** 教师输出做两件事——中心化（减各维均值）防止某一维独大；锐化（除以小温度）防止输出趋于均匀分布。再加上教师是学生的 EMA，目标缓慢移动，学生追的是一个稳定而非自我强化的目标。

**问题3：** MAE 为什么掩 75%，BERT 却只掩 15%？

**参考答案：** 信息密度不同。图像相邻图块高度相关，掩少了靠空间插值就能糊弄过去，必须掩得狠才能逼编码器学语义；语言每个 token 熵高，掩 15% 已经很难预测。

能答上这三问，再看三个流派的形式化就顺了。

---

## 一、这一课解决什么问题？

有监督的 ImageNet 有 130 万张标注图像，据估计花了 1000 万美元标注。医疗与工业数据集更小、标注更贵。每个视觉团队都在问：能不能在便宜的无标注数据上预训练——YouTube 帧、网页爬取、摄像头录像、卫星扫描——然后再在一个小的有标注集上微调？

自监督学习就是答案。一个在现代大规模数据（LAION 或 JFT）上训练的自监督 ViT，微调后达到或超过有监督 ImageNet 的准确率。它向下游任务（检测、分割、深度估计）的迁移也比有监督预训练更好。DINOv2（Meta，2023）与 MAE（Meta，2022）是当前可迁移视觉特征的生产默认选择。

概念上的转变在于：前置任务（pretext task）——模型被训练去做的事——不必是下游任务。要紧的是它逼模型学到有用的特征。预测灰度图的颜色、旋转图像并让模型分类旋转角度、掩住图块再重建——这些都行得通。能规模化的三条路线是对比学习、教师—学生蒸馏与掩码重建。

原课学习目标（Learning Objectives）的翻译：

- 梳理自监督三大流派——对比学习（SimCLR）、教师—学生（DINO）、掩码重建（MAE）——并说出各自优化什么。
- 从零实现 InfoNCE 损失，并解释为什么批次 512 行得通而批次 32 会失败。
- 解释 MAE 的 75% 掩码比例为什么不是随便定的，以及它与 BERT 文本 15% 的差异在哪。
- 用 DINOv2 或 MAE 的 ImageNet 检查点做线性探针与零样本检索。

## 二、核心概念与推导

### 2.1 三大流派

原文用一张图概括三条能规模化的路线：

```mermaid
flowchart LR
    A["对比学习<br/>SimCLR、MoCo、CLIP"] --> AT["正样本对<br/>（同一图像、两次增强）<br/>被拉近，<br/>负样本被推开"]
    B["教师—学生<br/>DINO、BYOL、iBOT"] --> BT["学生预测<br/>教师的输出；<br/>教师是学生的 EMA"]
    C["掩码重建<br/>MAE、BEiT、SimMIM"] --> CT["掩掉 75% 的图块；<br/>重建像素目标<br/>或 token 目标"]

    classDef blueFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef yellowFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef greenFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class A blueFill
    class B yellowFill
    class C greenFill
```

（对应原文 mermaid 图翻译重画：蓝色＝对比学习家族，黄色＝教师—学生家族，绿色＝掩码重建家族；原文用 style 语句配了另外三组色值，本图按本库规范改用三色 classDef。）读图说明：每个家族节点指向它做的事——对比学习靠正负样本的推拉，教师—学生靠学生追 EMA 教师且不需要负样本，掩码重建靠遮掉大部分图块再补目标。2.2～2.4 逐个展开。

### 2.2 对比学习（SimCLR）

取一张图像，施加两次随机增强，得到两个视图。把两个视图都送进同一个编码器加一个投影头。最小化这样一个损失：它说“这两个嵌入应该接近”，同时说“这个嵌入应该远离批次里其他所有图像的嵌入”。

原文以纯文本给出损失（照原文翻译转录）：

~~~text
每个批次 2N 个视图中，正样本对 (z_i, z_j) 的损失：

   L_ij = -log( exp(sim(z_i, z_j) / tau) / sum_k in batch \ {i} exp(sim(z_i, z_k) / tau) )

sim ＝余弦相似度
tau ＝温度（标准取 0.1）
~~~

补充解读：分子只看正样本对的相似度，分母把批内所有其他视图（负样本）都算进来；最小化这个比值取负对数，等于把“从一堆负样本里认出自己的正样本”当成一个 2N−1 类的分类问题来做。这就是 InfoNCE 损失。

它要求每个正样本配很多负样本，因此批次大小很重要——SimCLR 需要 512～8192。MoCo 引入了由过往批次组成的动量队列，把负样本数量与批次大小解耦。

### 2.3 教师—学生（DINO）

两个结构相同的网络：学生与教师。教师是学生权重的指数移动平均（EMA）。两个网络都看图像的增强视图。学生的输出被训练去匹配教师的输出——没有显式的负样本。

原文以纯文本给出损失与教师更新（照原文翻译转录，式中无英文可译，保持原样）：

~~~text
loss = CE( student_output(view_1),  teacher_output(view_2) )
     + CE( student_output(view_2),  teacher_output(view_1) )

teacher_weights = m * teacher_weights + (1 - m) * student_weights   (m ≈ 0.996)
~~~

补充解读：两行 CE 是对称的——学生看视图 1 时要对齐教师看视图 2 的输出，反之亦然。教师权重每步只吸收学生的 (1−m)≈0.4%，所以教师是学生的“慢影子”。CE 是交叉熵（cross entropy）。

为什么它不会坍缩成“预测一个常数”：教师的输出被中心化（减去逐维均值）并锐化（除以一个小温度）。中心化防止某一维独大；锐化防止输出坍缩成均匀分布。

DINO 就是 DINOv2 所放大的方法，训练数据是 1.42 亿张精选图像。得到的特征是当前零样本视觉检索与密集预测的最优水平（SOTA）。

### 2.4 掩码重建（MAE）

把 ViT 输入的 75% 图块掩掉。只把可见的 25% 送进编码器。一个小的解码器接收编码器输出加上被掩位置上的掩码 token，被训练去重建被掩图块的像素。

原文以纯文本给出流程（照原文翻译转录）：

~~~text
编码器：  可见的 25% 图块 → 特征
解码器：  特征 ＋ 被掩位置的掩码 token → 重建像素
损失：     只在被掩图块上算重建像素与原始像素的 MSE
~~~

让 MAE 成立的关键设计选择：

- **75% 掩码比例**——很高。逼迫编码器学习语义特征；只掩 25% 的话重建近乎平凡（相邻像素相关性太强，一个 CNN 都能搞定）。
- **非对称的编码器/解码器**——大的 ViT 编码器只看可见图块；一个小的解码器（8 层、512 维）负责重建。比朴素的 BEiT 预训练快 3 倍。
- **像素空间重建目标**——比 BEiT 的 token 化目标更简单，且在 ViT 上效果更好。

预训练之后，丢掉解码器。编码器就是特征提取器。

### 2.5 为什么是 75% 而不是 15%

BERT 掩 15% 的 token。MAE 掩 75%。差别在信息密度。

- 自然语言每个 token 的熵高。预测 15% 的 token 仍然很难，因为每个被掩位置有许多合理的补全。
- 图像图块的熵低——未掩的邻域常常几乎完全决定了被掩图块的像素。要让预测需要语义理解，就必须掩得狠。

75% 高到让简单的空间外推无法解决任务；编码器必须表示图像内容。

### 2.6 线性探针评估

自监督预训练之后，标准的评估方式是线性探针（linear probe）：冻结编码器，在其上用 ImageNet 标签训练单个线性分类器。报告 top-1 准确率。

- SimCLR ResNet-50：约 71%（2020）
- DINO ViT-S/16：约 77%（2021）
- MAE ViT-L/16：约 76%（2022）
- DINOv2 ViT-g/14：约 86%（2023）

（以上为原课参考数值。）线性探针是特征质量的纯度量；微调通常再加 2～5 个百分点，但也混入了头重训的效果。

原文此处配有名为 data-augmentation 的插图（本笔记未收录原图）。

## 三、操作前准备

- 前置知识：[第04课](<04：图像分类.md>)的分类训练与评估流程；[第14课](<14：视觉Transformer（ViT）.md>)的 ViT 图块划分与 [CLS] token。
- 运行环境：Windows/WSL 均可；原文未指定 Python 版本，建议 3.10＋（补充）。
- 依赖（按原文 import 列出）：torch、torchvision（第 1 步）；transformers（Use It）。安装命令只供按需执行，本次没有替你安装或下载任何模型：

~~~bash
# 本块中文说明：安装本课依赖。
python -m pip install torch torchvision transformers
~~~

- 缺失声明（供第五节呼应）：原文各代码块自带所需 import，无缺依赖；但第 3 步的块依赖第 2 步块中的 `import torch.nn.functional as F`，Use It 的 `pil_image` 原文未定义（见第六节核对）。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 4 步。以下代码逐字转录（各块首行为本库加的中文说明，逻辑与原有注释未改）。

### 4.1 第 1 步：两视图增强流水线

原文说明：每个 `__getitem__` 返回同一图像的两个增强视图；不需要标签。补充解读增强件：`RandomResizedCrop(96, scale=(0.2, 1.0))` 随机裁剪面积 20%～100% 再缩到 96×96；`ColorJitter` 扰动颜色；`RandomGrayscale(p=0.2)` 两成概率转灰度——组合起来让模型不能只靠颜色或位置等单一线索认图。

~~~python
# 本块中文说明：把同一图像变成两个增强视图的数据集包装器。
import torch
import torchvision.transforms as T

two_view_train = lambda: T.Compose([
    T.RandomResizedCrop(96, scale=(0.2, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.4, 0.4, 0.4, 0.1),
    T.RandomGrayscale(p=0.2),
    T.ToTensor(),
])


class TwoViewDataset(torch.utils.data.Dataset):
    def __init__(self, base):
        self.base = base
        self.aug = two_view_train()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, _ = self.base[i]
        v1 = self.aug(img)
        v2 = self.aug(img)
        return v1, v2
~~~

### 4.2 第 2 步：InfoNCE 损失

原文说明：调用前先做 L2 归一化；`tau=0.1` 是 SimCLR 默认值，调低会让损失更尖锐、需要更多负样本。补充解读实现：把 z1、z2 拼成 2N 行，`z @ z.T` 一步算出全部两两余弦相似度（前提是已归一化）；对角线用 −∞ 掩掉自身；`targets` 把每一行指向同一图像的另一视图；最后一次 `cross_entropy` 就完成整个批次的 InfoNCE。

~~~python
# 本块中文说明：从零实现的 InfoNCE 对比损失。
import torch.nn.functional as F

def info_nce(z1, z2, tau=0.1):
    """
    z1, z2: (N, D) L2-normalised embeddings of paired views
    """
    N, D = z1.shape
    z = torch.cat([z1, z2], dim=0)  # (2N, D)
    sim = z @ z.T / tau              # (2N, 2N)

    mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float("-inf"))

    targets = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(z.device)
    return F.cross_entropy(sim, targets)
~~~

### 4.3 第 3 步：InfoNCE 的健全性检查

原文说明：完全相同的对应该给低损失（大批次＋冷温度时接近 0）；随机对在 16 对的批次下应给 $\log(2N-1) \approx \log(31) \approx 3.4$。补充：ln 31＝3.434 是可手算预期；两个打印值的具体数字需实际运行核对。

~~~python
# 本块中文说明：用随机张量检查 InfoNCE 的两种极端情形。
z1 = F.normalize(torch.randn(16, 32), dim=-1)
z2 = z1.clone()
loss_same = info_nce(z1, z2, tau=0.1).item()
z2_random = F.normalize(torch.randn(16, 32), dim=-1)
loss_random = info_nce(z1, z2_random, tau=0.1).item()
print(f"InfoNCE with identical pairs:  {loss_same:.3f}")
print(f"InfoNCE with random pairs:     {loss_random:.3f}")
~~~

### 4.4 第 4 步：MAE 式掩码

原文说明：简单、快速，且对给定种子是确定性的。真实 MAE 实现会把这一步批量化，并为每个样本保留各自的掩码。补充：`int()` 向下取整，num_patches＝196、mask_ratio＝0.75 时可见块数＝int(196×0.25)＝49（见 0.3 节手算）。

~~~python
# 本块中文说明：按比例随机划分可见与被掩的图块下标。
def random_mask_indices(num_patches, mask_ratio=0.75, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_keep = int(num_patches * (1 - mask_ratio))
    perm = torch.randperm(num_patches, generator=g)
    visible = perm[:n_keep]
    masked = perm[n_keep:]
    return visible.sort().values, masked.sort().values


num_patches = 196
visible, masked = random_mask_indices(num_patches, mask_ratio=0.75)
print(f"visible: {len(visible)} / {num_patches}")
print(f"masked:  {len(masked)} / {num_patches}")
~~~

## 五、把代码运行起来：补充入口与检查

原文导入在各代码块内齐全，无缺依赖需补齐；两处边界（补充）：第 3 步的块用到的 `F` 由第 2 步的块导入，单独运行需先执行第 2 步；Use It 的 `pil_image` 原文未定义。下面是最小检查入口，需先执行第四节的第 2 步（`info_nce`）与第 4 步（`random_mask_indices`）代码。未执行，数值以实际运行为准。

~~~python
# 本块中文说明：补充的最小检查入口与可手算断言（未执行，数值以实际运行为准）。
import math

import torch

# —— 检查 1：InfoNCE 的可手算断言（对照 0.3 节算例）——
# 两张“图像”各自的两个视图完全对齐，两图互相正交（2 维单位向量）。
z1 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
z2 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
# 可手算预期：tau=1 时损失＝ln(1＋2/e)≈0.551（0.3 节推导）。
assert abs(info_nce(z1, z2, tau=1.0).item() - math.log(1 + 2 / math.e)) < 1e-6
# 可手算预期：tau=0.1 时温度把 logit 差从 1 拉到 10，损失≈9.1e-5。
assert info_nce(z1, z2, tau=0.1).item() < 1e-4

# 四个视图两两正交（“随机”对齐，4 维单位向量）：损失与温度无关。
z1r = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
z2r = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
# 可手算预期：每个正样本在 3 个候选里概率 1/3，损失＝ln 3≈1.0986＝log(2N−1)。
assert abs(info_nce(z1r, z2r, tau=0.1).item() - math.log(3.0)) < 1e-6

# —— 检查 2：MAE 式掩码的计数断言 ——
visible, masked = random_mask_indices(196, mask_ratio=0.75)
# 可手算预期：196×(1−0.75)＝49 个可见、147 个被掩。
assert len(visible) == 49 and len(masked) == 147
# randperm 是置换：可见＋被掩恰好不重不漏地覆盖 0..195。
assert torch.equal(torch.cat([visible, masked]).sort().values, torch.arange(196))

visible8, masked8 = random_mask_indices(8, mask_ratio=0.75)
# 可手算预期：int(8×0.25)＝2 个可见、6 个被掩。
assert len(visible8) == 2 and len(masked8) == 6
~~~

补充检查方法：第 1 步的 `TwoViewDataset` 需要一个返回 (图像, 标签) 的 base 数据集，其两个视图是否“同图不同样”需实际运行核对；第 3 步的打印值中，随机对的损失应接近 ln 31≈3.434（可手算预期），完全相同的对应明显低于它。

## 六、Use It：使用现成工具

原文：DINOv2 是 2026 年的生产标准：

~~~python
# 本块中文说明：用 DINOv2 检查点抽图像嵌入（原文示例）。
import torch
from transformers import AutoImageProcessor, AutoModel

processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = AutoModel.from_pretrained("facebook/dinov2-base")
model.eval()

# Per-image embeddings for zero-shot retrieval
with torch.no_grad():
    inputs = processor(images=[pil_image], return_tensors="pt")
    outputs = model(**inputs)
    embedding = outputs.last_hidden_state[:, 0]  # CLS token
~~~

由此得到的 768 维嵌入是现代图像检索、密集对应与零样本迁移流水线的骨干。下游任务微调很少需要超过一个线性头。

图像—文本嵌入方面，SigLIP 或 OpenCLIP 是同等角色；MAE 式微调方面，`timm` 仓库提供每一个 MAE 检查点。

核对：此处的 `pil_image` 是示例变量，原课未在本块定义，运行前需自备一个 PIL 图像对象（原文边界，补充声明）。

## 七、失败模式、原文边界与工程注意

1. InfoNCE 的负样本数量与批次大小直接挂钩：SimCLR 需要 512～8192 的批次，批次 32 会失败；MoCo 用动量队列把负样本数与批次解耦（原文）。
2. 调用 `info_nce` 前必须先 L2 归一化嵌入，否则 `z @ z.T` 不是余弦相似度，损失几何被向量长度扭曲（原文说明句，机制为补充展开）。
3. tau 调低让损失更尖锐，同时要求更多负样本——温度与批次大小要一起调（原文）。
4. 自监督的典型失败是表示坍缩：编码器对所有输入输出同一向量；用中心化、锐化或负样本防止（原文）。
5. MAE 预训练完要丢掉解码器，编码器才是特征提取器；下游微调通常只需线性头（原文）。
6. 线性探针是特征质量的纯度量，微调多出的 2～5 个百分点混入了头重训的效果，两者不要混着比（原文）。
7. Use It 的 `pil_image` 是示例变量，原文未定义，直接运行会报 NameError（补充）。
8. 第 3 步的代码块依赖第 2 步块里的 `import torch.nn.functional as F`，单独复制运行会缺导入（补充）。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单：

- `outputs/prompt-ssl-pretraining-picker.md`——一个提示词：给定数据集规模、算力与下游任务，在 SimCLR / MAE / DINOv2 之间做选择。
- `outputs/skill-linear-probe-runner.md`——一个技能：为任意冻结编码器＋有标注数据集写线性探针评估。

本课可复用的中文检查模板（补充）：

~~~markdown
检查自监督视觉方案：说明选择 SimCLR / MAE / DINOv2 的依据（无标注数据量、算力、下游任务是分类还是密集预测）；对比学习报告批次大小与负样本来源（批内或动量队列）及温度 tau 取值；MAE 报告 mask_ratio 与重建目标（像素或 token）并确认预训练后丢弃解码器；DINO 报告 EMA 动量 m、中心化与锐化设置；评估统一用线性探针（冻结编码器、只训线性头、报告 top-1），并与微调结果分开报告；所有未实际运行的数值标为参考。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 验证：对对齐良好的嵌入，降低温度会让 InfoNCE 损失下降；对随机嵌入，降低温度会让损失上升。画出 tau 取 [0.05, 0.1, 0.2, 0.5] 时损失对 tau 的图。验收标准：四档温度各给出对齐与随机两种情形的损失值，图中对齐曲线随 tau 减小而下降、随机曲线随 tau 减小而上升（至少 0.05 处方向明确），数值可复现（补充）。
2. **（Medium）** 实现一个 DINO 式的中心化缓冲。展示：没有中心化时，学生网络会在几个 epoch 内坍缩为常数向量。验收标准：给出有无中心化两种设置的输出方差（或唯一值计数）对比——无中心化时方差趋 0，有中心化时保持非平凡分布（补充）。
3. **（Hard）** 在 CIFAR-100 上用[第10课](<10：图像生成——扩散模型.md>)的 TinyUNet 作主干训练 MAE。报告 10、50、200 epoch 的线性探针准确率。展示：在同一 1000 张图像子集上，MAE 预训练的线性探针胜过从零监督训练的线性探针。验收标准：三个 epoch 的探针准确率成表；同子集对比中 MAE 预训练版严格高于从零监督版；说明探针设置是冻结主干、只训线性头（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 自监督（Self-supervised） | “免标签” | 一个能从无标注数据产出有用表示的前置任务 |
| 前置任务（Pretext task） | “假任务” | 自监督预训练期间用的目标（重建图块、匹配视图）；预训练后即丢弃 |
| 线性探针（Linear probe） | “冻结编码器＋线性头” | 标准自监督评估：在冻结特征之上只训练一个线性分类器 |
| InfoNCE | “对比损失” | 对余弦相似度做 softmax；正样本对是目标类，其余全是负样本 |
| EMA 教师（EMA teacher） | “移动平均教师” | 权重是学生权重指数移动平均的教师；BYOL、MoCo、DINO 使用 |
| 掩码比例（Mask ratio） | “遮掉的图块百分比” | MAE 期间被掩图块的比例；视觉 75%，文本 15% |
| 表示坍缩（Representation collapse） | “常数输出” | 编码器对所有输入输出同一向量的自监督失败模式；用中心化、锐化或负样本防止 |
| DINOv2 | “生产级自监督骨干” | Meta 2023 年的自监督 ViT；2026 年最强通用图像特征 |

完成检查：

- 能说出三大流派各自优化什么、各举一个代表方法。
- 能手算 0.3 节的 InfoNCE 小例，并复现随机基线 log(2N−1)。
- 能解释批次大小为何决定负样本数量、SimCLR 为何要 512～8192、MoCo 队列解决什么。
- 能说出 DINO 防坍缩的两个机制及各自防什么。
- 能用信息密度论证解释 75% 与 15% 的差异。
- 能描述线性探针流程，并说出四个代表方法的量级（约 71/77/76/86，原课参考）。
- 能说明 MAE 预训练后为何丢掉解码器。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为新笔记，按新标准从头撰写。原文内容全译情况：Learning Objectives 4 条、The Problem 3 段、概念小节 6 个（三大流派、对比学习 SimCLR、教师—学生 DINO、掩码重建 MAE、为什么 75% 而不是 15%、线性探针评估）、Build It 4 步、Use It 1 段（含 1 个代码块）、Ship It 2 项产出、练习 3 题、Key Terms 8 行、Further Reading 4 条，均已译入。原文 mermaid 图 1 张，按三色 classDef 规范翻译重画并配读图说明。原文无 math 公式块；原文以无语言围栏给出的纯文本公式 3 处（InfoNCE 损失、DINO 损失与教师 EMA 更新、MAE 编码器/解码器/损失）按 ~~~text 翻译转录，未新增原文没有的公式块；正文行内公式 $\log(2N-1) \approx \log(31) \approx 3.4$ 原样保留。原文 figure 引用 1 处（data-augmentation），已按规则注明未收录。原文代码导入在各块内齐全，无缺依赖需第五节补齐；第五节另核对了两处边界（第 3 步依赖第 2 步的 import、Use It 的 pil_image 未定义）。无与原文对不上的勘误。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

检查结果：正文 ~~~python 围栏块共 6 个（Build It 4＋Use It 1＋第五节补充 1），逐一抽出为临时 .py 文件，全部通过 `python -c "import ast; ast.parse(...)"` 静态语法检查；与原文 5 个 python 块逐字比对，去掉本库加的首行中文说明后全部逐字一致。引号检查：围栏与行内代码之外无直引号、无直角引号。

原文 Further Reading 部分的中译：

- [SimCLR（Chen et al., 2020）](https://arxiv.org/abs/2002.05709)——对比学习的参考论文。
- [DINO（Caron et al., 2021）](https://arxiv.org/abs/2104.14294)——带动量、中心化与锐化的教师—学生方法。
- [MAE（He et al., 2022）](https://arxiv.org/abs/2111.06377)——面向 ViT 的掩码自编码器预训练。
- [DINOv2（Oquab et al., 2023）](https://arxiv.org/abs/2304.07193)——把自监督 ViT 扩展到生产级特征。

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
