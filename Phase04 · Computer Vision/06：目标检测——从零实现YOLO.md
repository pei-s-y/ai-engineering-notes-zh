# 06：目标检测——从零实现YOLO

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/06-object-detection-yolo) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/06-object-detection-yolo/docs/en.md)。原题：Object Detection — YOLO from Scratch。原文一句话导语：“检测就是分类加回归，在特征图的每个位置都跑一遍，再用非极大值抑制清理。”原文元信息：类型 Build；语言 Python；前置 本阶段第 03 课（CNNs／卷积神经网络）、第 04 课（图像分类）、第 05 课（迁移学习）；时长约 75 分钟。

## 零、初学者先读：把检测拆成“网格预测＋去重”

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要先有[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)的特征图与感受野直觉，以及[第04课](<04：图像分类.md>)的分类头、损失与评估概念。

### 0.1 先理解这一课在做什么

目标检测（object detection）把“看图说是什么”升级成“看图说出每个东西在哪、是什么”。原课的做法是：把骨干网络输出的特征图切成 S×S 个格子，每个格子放 B 个预定义形状的锚框（anchor），让网络对每个“格子＋锚框”预测四件事——框中心怎么偏、框比锚框大多少倍、这里有没有物体（objectness）、物体是哪一类。网络吐出的只是一串原始数字，还要经过解码（decode）把偏移换算回像素坐标，再用非极大值抑制（NMS）把同一物体上的重复框删到只剩一个。训练时用三部分损失：框回归、目标置信度和分类。评估时不用准确率，而用 IoU、精确率、召回率、AP 与 mAP 这一套检测指标。本课从 IoU 和 NMS 这两个小零件写起，一路搭到最小 YOLO 检测头与完整推理流水线，最后用 torchvision 与 ultralytics 的现成检测器收尾。

### 0.2 本课术语先翻成白话

- 目标检测（object detection）＝不仅说出图里有什么，还要用框标出每个物体在哪
- 边界框（bounding box）＝包住物体的矩形，常用左上角与右下角坐标 (x1, y1, x2, y2) 表示
- 密集预测（dense prediction）＝在特征图每个位置都做一次预测，而不是整张图只出一个结果
- 网格（grid）＝把特征图分成 S×S 个单元，每个单元负责中心落在它里面的那个物体
- 锚框（anchor）＝每个格子预设的几种框形状，网络只预测相对锚框的小偏移
- 检测头（detection head）＝接在骨干网络之后、用 1×1 卷积输出框与类别预测的那一层
- 目标置信度（objectness）＝每个格子每个锚框回答“这里有没有物体中心”的那一个数
- 交并比（IoU）＝两个框交集面积除以并集面积，0 表示不重叠、1 表示完全重合
- 非极大值抑制（NMS）＝按分数从高到低留框，把与已留框重叠超过阈值的候选框删掉
- 步长（stride）＝特征图上一个格子对应原图多少像素，416 输入配 13×13 特征图时步长是 32
- 编码与解码（encode／decode）＝在像素框坐标与网络回归的 (tx, ty, tw, th) 之间互相换算
- 精确率（precision）＝被算作正例的预测里真正正确的比例
- 召回率（recall）＝所有真实物体里被找到的比例
- AP／mAP＝精确率—召回率曲线下面积，按类别平均；mAP 再按 IoU 阈值平均

### 0.3 用小数字走一遍

~~~text
输出张量大小（VOC 设置：S=13，B=2，C=20）：
  每个格子 = B × (5 + C) = 2 × 25 = 50 个数
  整张图 = S × S × 50 = 13 × 13 × 50 = 8,450 个数

IoU 手算：
  A = (0, 0, 4, 4)，面积 4 × 4 = 16
  B = (2, 0, 6, 4)，面积 4 × 4 = 16
  交集 = (6 − 2) × 4 = 2 × 4 = 8
  并集 = 16 + 16 − 8 = 24
  IoU = 8 / 24 = 1/3 ≈ 0.333

解码手算（cell_x=3，cell_y=2，stride=16，anchor=(20, 40)，tx=ty=tw=th=0）：
  sigmoid(0) = 0.5，exp(0) = 1
  中心 x = (0.5 + 3) × 16 = 56
  中心 y = (0.5 + 2) × 16 = 40
  宽 = 20 × 1 = 20，高 = 40 × 1 = 40
  框 = (56 − 10, 40 − 20, 56 + 10, 40 + 20) = (46, 20, 66, 60)

NMS 手算（iou_threshold = 0.3，三个候选框 A、B、C）：
  A 分数 0.9，B 分数 0.8，C 分数 0.7；IoU(A, B) = 1/3 ≈ 0.333，IoU(A, C) = 0
  先留 A；B 与 A 的 IoU 0.333 > 0.3，删除；C 与 A 的 IoU 0 ≤ 0.3，保留
  结果：[A, C]。若阈值改为 0.45，则 0.333 ≤ 0.45，B 也保留。
~~~

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按原课顺序读七步：第 1 步 `box_iou`（算两组框两两的 IoU 矩阵）→ 第 2 步 `nms`（按分数贪心删重叠框）→ 第 3 步 `encode`、`decode`、`sigmoid`（在像素框与回归目标之间换算）→ 第 4 步 `YOLOHead`（一个 1×1 卷积把特征图变成检测输出）→ 第 5 步 `assign_targets`（把每个真值框分配给一个“格子＋锚框”槽位）→ 第 6 步 `yolo_loss`（框回归、objectness、分类三部分损失加权求和）→ 第 7 步 `postprocess`（解码、阈值过滤、NMS，得到最终框）。核心数据结构：框是形如 `(N, 4)` 的 NumPy 数组，列顺序为 `(x1, y1, x2, y2)`；`box_iou` 返回 `(N_a, N_b)` 的 IoU 矩阵；检测头输出形状 `(N, H, W, num_anchors, 5 + C)`，最后一维是 `[tx, ty, tw, th, obj, cls_0, …, cls_{C-1}]`；`assign_targets` 产出同结构的 `(S, S, A, 5 + C)` 目标张量和一个 `(S, S, A)` 的布尔 `has_obj` 掩码。原文没有缺函数（七个块里有全部定义），但导入是分散的：`numpy` 在第 1 步，`torch` 与 `torch.nn` 在第 4 步；`nms` 依赖 `box_iou`，`decode` 与 `postprocess` 依赖 `sigmoid`，所以必须按顺序放进同一个文件执行。原文也没有给出数据集、优化器与训练循环——Build It 写到损失函数和推理流水线就结束了。第五节会补一个接在第 7 步之后的入口与可手算断言，并说明这些缺口。

### 0.5 理解检查（含参考答案）

**问题1：** 检测头输出最后一维的 `5 + C` 个数分别是什么？

**参考答案：** 前 4 个是框回归目标 `tx, ty, tw, th`，第 5 个是 objectness（这里有没有物体中心），后 C 个是 C 个类别的分数（训练时按二值交叉熵与 one-hot 目标比较，推理时取 sigmoid 后最大值作为类别置信度）。

**问题2：** 为什么 NMS 必须先按分数排序？

**参考答案：** NMS 是贪心算法：每次留下当前分数最高的框，再删掉与它重叠超过阈值的框。不先排序就不知道哪个是“当前最高”，也就不能保证留下的总是最好的那个。

**问题3：** 训练时为什么空格子只算 objectness 损失？

**参考答案：** 空格子没有真值框可回归，也没有类别可分类，只负责“教模型在这里保持沉默”；而且空格子占绝大多数，所以负样本的 objectness 项要乘一个较小的权重（原课参考约 0.5），否则会把总损失淹没。

能答上这三问，再看下面的推导和代码就顺了。

---

## 一、这一课解决什么问题？

分类说“这张图是一只狗”。检测说“在像素 (112, 40, 280, 210) 有一只狗，在 (400, 180, 560, 310) 有一只猫，画面里没有别的了”。就是这一个结构性的改变——预测可变数量的带标签框，而不是每张图一个标签——让自动驾驶系统、监控产品、文档版面解析器和工厂视觉产线都离不开它。

检测也是视觉中每一种工程权衡同时登场的舞台。你要框准确（回归头），你要每个框的类别正确（分类头），你要模型知道什么时候没有东西可检（objectness 分数），你还要每个真实物体恰好只有一个预测（非极大值抑制）。漏掉其中任何一条，流水线要么漏掉物体，要么报出幻觉框，要么把同一个物体在略有差异的位置上报告十五次。

YOLO（You Only Look Once，Redmon 等，2016）就是让这一切实时跑起来的设计：只用卷积网络的一次前向传播完成全部预测；同样的结构性决策至今仍是现代检测器的骨架（YOLOv8、YOLOv9、YOLO-NAS、RT-DETR）。学会核心之后，每一种变体都只是同样零件的重新排列。

原课学习目标（Learning Objectives）的翻译：

- 解释把检测变成密集预测问题的网格＋锚框设计，并说出输出张量中每个数字的含义。
- 计算框与框之间的交并比（IoU），并从零实现非极大值抑制。
- 在预训练骨干网络之上搭一个最小的 YOLO 式检测头，包括分类、目标置信度和框回归三部分损失。
- 读懂一行检测指标（precision@0.5、recall、mAP@0.5、mAP@0.5:0.95），并选出下一步该动哪个旋钮。

## 二、核心概念与推导

### 2.1 检测即密集预测

分类器每张图输出 C 个数。YOLO 式检测器每张图输出 `(S x S x (5 + C))` 个数，其中 S 是空间网格大小。原文用一张流程图给出从输入到最终框的完整链路：

```mermaid
flowchart LR
    IMG["输入 416×416 RGB"] --> BB["骨干网络<br/>（ResNet、DarkNet 等）"]
    BB --> FM["特征图<br/>（C_feat，13×13）"]
    FM --> HEAD["检测头<br/>（1×1 卷积）"]
    HEAD --> OUT["输出张量<br/>（13×13×B×(5+C)）"]
    OUT --> DEC["解码<br/>（网格＋sigmoid＋exp）"]
    DEC --> NMS["非极大值抑制"]
    NMS --> RESULT["最终框"]
    classDef inFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef headFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef postFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class IMG,BB,FM inFill
    class HEAD,OUT headFill
    class DEC,NMS,RESULT postFill
```

（对应原文 mermaid 图翻译重画：蓝色＝输入、骨干网络与特征图，黄色＝检测头与输出张量，绿色＝解码、非极大值抑制与最终框。）读图说明：一张 416×416 的 RGB 图先进骨干网络得到 13×13 的特征图，再经 1×1 卷积的检测头变成输出张量；输出张量本身还不是框，要经“网格＋sigmoid＋exp”解码成像素坐标，再用 NMS 去重，才是最终框。

`S * S` 个网格单元中的每一个都预测 `B` 个框。对每个框而言：

- 4 个数描述几何形状：`tx, ty, tw, th`。
- 1 个数是 objectness 分数：“这个格子里有没有一个中心在其中的物体？”
- C 个数是类别概率。

每个格子的总数是：`B * (5 + C)`。对 VOC 数据集，`S=13, B=2, C=20`，就是每个格子 50 个数。

核对（补充）：本小节首句把输出写成 `(S x S x (5 + C))`，没有乘 B；而同节后文、mermaid 图里的 `(13, 13, B * (5 + C))` 以及 2.2 的“每格 B 个锚框”都带 B。按上下文应以 `S × S × B × (5 + C)` 为准，原文首句属表述省略或笔误，本篇保留原句并在此加注（见第十一节记录）。

### 2.2 为什么需要网格与锚框

朴素回归会为每个物体预测绝对坐标 `(x, y, w, h)`。这对卷积网络来说很难，因为把图像平移时，并不应该让所有预测都平移同样的量——每个物体在空间上是被锚定在原位的。网格的回答是：把每个真值框分配给其中心落入的那个网格单元，只有那个单元对这个物体负责。

锚框（anchor）解决第二个问题。一个 3×3 卷积很难从一个感受野只有 16 像素的特征单元里回归出一个 500 像素宽的框。于是我们在每个单元预定义 `B` 个先验框形状（锚框），并从每个锚框预测小的偏移量（delta）。模型学会的是挑出正确的锚框再轻轻推一下，而不是从零开始回归。

~~~text
锚框先验形状（以 416×416 输入为例）：

  小：  (30,  60)
  中：  (75,  170)
  大：  (200, 380)

在每个网格单元，每个锚框输出 (tx, ty, tw, th, obj, c_1, ..., c_C)。
~~~

现代检测器常常使用 FPN（特征金字塔网络），为不同分辨率配不同的锚框集合——浅层高分辨率特征图上放小锚框，深层低分辨率特征图上放大锚框。想法相同，只是尺度更多。

### 2.3 解码预测

原始的 `tx, ty, tw, th` 并不是框坐标；它们是在画框之前必须经过变换的回归目标：

$$\begin{aligned}
\text{中心 } x &= (\sigma(t_x) + \text{cell}_x) \cdot \text{stride} \\
\text{中心 } y &= (\sigma(t_y) + \text{cell}_y) \cdot \text{stride} \\
\text{宽度} &= \text{anchor}_w \cdot \exp(t_w) \\
\text{高度} &= \text{anchor}_h \cdot \exp(t_h)
\end{aligned}$$

公式解读：前两行把网络输出的 $t_x$、$t_y$ 送进 sigmoid，压到 $(0, 1)$ 区间，再加该框所在格子的坐标 $\text{cell}_x$、$\text{cell}_y$，最后乘步长 $\text{stride}$ 换回像素坐标——sigmoid 保证中心偏移不会跑出当前格子。后两行里 $\exp(t_w)$、$\exp(t_h)$ 恒为正，让宽度和高度可以相对锚框尺寸 $\text{anchor}_w$、$\text{anchor}_h$ 自由放大（$t$ 为正）或缩小（$t$ 为负），而不会出现负宽度。这里的 $\sigma$ 就是 sigmoid。

`sigmoid` 把中心偏移限制在格子内部。`exp` 让宽度可以相对锚框自由缩放而不会翻转符号。`stride` 把网格坐标换算回像素。这个解码步骤在 YOLO v2 之后的每一个版本里都是一样的。

### 2.4 IoU

检测中两个框之间通用的相似度度量：

$$\mathrm{IoU}(A, B) = \frac{\mathop{\mathrm{area}}(A \cap B)}{\mathop{\mathrm{area}}(A \cup B)}$$

公式解读：分子 $\mathop{\mathrm{area}}(A \cap B)$ 是两个框重叠部分的面积，分母 $\mathop{\mathrm{area}}(A \cup B)$ 是两个框覆盖的总面积（等于面积 A＋面积 B−交集面积）；所以 IoU 取值在 0 到 1 之间，交集越大越接近 1。

$\mathrm{IoU} = 1$ 表示两个框完全相同；$\mathrm{IoU} = 0$ 表示完全没有重叠。预测框与真值框之间的 IoU 决定一个预测是否算作真阳性（典型阈值是 $\mathrm{IoU} \ge 0.5$）。两个预测框之间的 IoU 则是 NMS 用来去重的依据。

### 2.5 非极大值抑制

在相邻锚框上训练出来的卷积网络，常常会对同一个物体预测出多个重叠的框。NMS 保留置信度最高的那个预测，并删除其他任何与它 IoU 超过阈值的预测。

~~~text
NMS(框列表, 分数列表, iou_threshold):
    按分数降序排列框
    keep = []
    当框列表非空时：
        取出分数最高的框，加入 keep
        删除所有与所取框的 IoU > iou_threshold 的框
    返回 keep
~~~

物体检测中典型的阈值是 0.45。近期的检测器用 `soft-NMS`、`DIoU-NMS` 取代标准 NMS，或者直接学习抑制过程（RT-DETR），但它们在结构上的目的是一样的。

### 2.6 损失

YOLO 的损失是三个损失按权重相加：

$$\begin{aligned}
L = {} & \lambda_{\text{coord}} \cdot L_{\text{box}}(\text{pred}, \text{target}, \text{obj}=1 \text{ 处}) \\
+ {} & \lambda_{\text{obj}} \cdot L_{\text{obj}}(\text{pred}, 1, \text{obj}=1 \text{ 处}) \\
+ {} & \lambda_{\text{noobj}} \cdot L_{\text{obj}}(\text{pred}, 0, \text{obj}=0 \text{ 处}) \\
+ {} & \lambda_{\text{cls}} \cdot L_{\text{cls}}(\text{pred}, \text{target}, \text{obj}=1 \text{ 处})
\end{aligned}$$

公式解读：四项按“在哪里算”分成三部分。第一项是框回归损失 $L_{\text{box}}$，只在有物体的位置（obj=1）计算，权重 $\lambda_{\text{coord}}$；第二、三项合起来是目标置信度损失 $L_{\text{obj}}$，分别把有物体的位置往 1 拉（权重 $\lambda_{\text{obj}}$）、把没物体的位置往 0 拉（权重 $\lambda_{\text{noobj}}$）；第四项是分类损失 $L_{\text{cls}}$，只在有物体的位置计算，权重 $\lambda_{\text{cls}}$。第 4.6 节代码里把第二、三项拆成 `loss_obj_pos` 与 `loss_obj_neg` 分别算，再乘各自的权重。

只有包含物体的格子才对框回归损失和分类损失有贡献。没有物体的格子只对 objectness 损失有贡献（教模型保持沉默）。`lambda_noobj` 通常很小（约 0.5），因为绝大多数格子都是空的，否则它们会主导总损失。

现代变体把 MSE 框损失换成 CIoU／DIoU（直接优化 IoU），用 focal loss 处理类别不平衡，用 quality focal loss 平衡 objectness。三成分的结构没有变。

### 2.7 检测指标

准确率不能直接搬到检测上。能用的是下面四个数：

- **Precision@IoU=0.5**——在被算作正例的预测里，实际有多少是正确的。
- **Recall@IoU=0.5**——在真实物体里，我们找到了多少。
- **AP@0.5**——IoU 阈值 0.5 时精确率—召回率曲线的面积；每个类别一个数。
- **mAP@0.5:0.95**——AP 在 IoU 阈值 0.5、0.55、…、0.95 上的平均。COCO 指标；最严格，也信息量最大。

四项都要报告。一个在 mAP@0.5 上强、在 mAP@0.5:0.95 上弱的检测器，说明它能大致定位但定得不够紧；用更好的框回归损失来修。精确率高但召回率低的检测器太保守；降低置信度阈值，或提高 objectness 的权重。

原文此处配有名为 object-detection-nms 的插图（本笔记未收录原图）。

## 三、操作前准备

前置知识：本阶段第 03 课（卷积神经网络）的特征图、感受野与卷积层；[第04课](<04：图像分类.md>)的分类头、损失与评估概念；本阶段第 05 课（迁移学习）的预训练骨干网络思想（原课在前置里列出了这一课，本篇未链接到文件）。本课不使用预训练骨干，第 4 步的 `YOLOHead` 可以接在任意通道数为 `in_c` 的特征图上。

运行环境：Windows 与 WSL 均可；Python 3.10 及以上（补充，原课未写明版本）；PyTorch 与 torchvision 需为支持 `weights` 参数的较新版本（Use It 使用 `weights="DEFAULT"`，补充说明）。

依赖按原文 import 列出：Build It 需要 `numpy`（第 1 步）、`torch` 与 `torch.nn`（第 4 步）；Use It 需要 `torch` 与 `torchvision.models.detection`；原文 Use It 还提到可选的 `ultralytics`（仅出现在正文行内代码里，不在代码块中）。安装命令：

~~~bash
python -m pip install numpy torch torchvision
~~~

如需尝试原文提到的 ultralytics 一行示例，再自行执行 `python -m pip install ultralytics`（补充）。以上安装命令只供你按需执行，本次没有替你安装或下载任何东西；Use It 的 `weights="DEFAULT"` 会联网下载预训练权重，`YOLO('yolov8n.pt')` 也会下载权重文件，离线环境需提前准备好缓存。

原文缺的导入与声明（供第五节呼应）：

- 七个 Build It 步骤的导入分散在第 1 步（`import numpy as np`）与第 4 步（`import torch`、`import torch.nn as nn`），必须按 4.1～4.7 的顺序放在同一个文件里执行；若单独运行某一后续块（如 `yolo_loss` 或 `postprocess`），需自行补 `import torch` 或 `import numpy as np`。
- `decode` 与 `postprocess` 用到的 `sigmoid` 定义在第 3 步块的末尾，`nms` 用的是第 1 步的 `box_iou`——按顺序放同一文件即可，调用发生时函数已定义。
- 原文没有给出数据集、数据加载、优化器与训练循环；`assign_targets` 与 `yolo_loss` 是训练所需的零件，但把零件接成训练脚本需要读者自己补。第五节给一个最小入口与手算断言，不训练模型。
- 补进入口后断言用到 `math.log`，原课代码没有 `import math`；第五节补充代码里自行导入。
- 原文 `postprocess` 只解码 `pred[0, ...]`（batch 中第 0 张图），且参数 `img_size` 在函数体内没有用到；`yolo_loss` 的目标张量由 `torch.from_numpy` 建在 CPU 上，需要与 `pred` 同设备。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 7 步。以下代码逐字转录，仅添加首行中文说明；代码块之间的依赖与原文缺口见 0.4、第三节与第五节。

### 4.1 第 1 步：IoU

整节课的主力工具。作用于两组格式为 `(x1, y1, x2, y2)` 的框数组。

~~~python
# 本块中文说明：计算两组框两两之间的 IoU 矩阵。
import numpy as np

def box_iou(boxes_a, boxes_b):
    ax1, ay1, ax2, ay2 = boxes_a[:, 0], boxes_a[:, 1], boxes_a[:, 2], boxes_a[:, 3]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])

    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-8, None)
~~~

返回一个 `(N_a, N_b)` 的两两 IoU 矩阵。要让它对一个真值框算 IoU，只需把其中一个数组做成 `(1, 4)` 的形状。

### 4.2 第 2 步：非极大值抑制

~~~python
# 本块中文说明：按分数贪心执行非极大值抑制并返回保留框的下标。
def nms(boxes, scores, iou_threshold=0.45):
    order = np.argsort(-scores)
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ious = box_iou(boxes[[i]], boxes[rest])[0]
        order = rest[ious <= iou_threshold]
    return np.array(keep, dtype=np.int64)
~~~

结果是确定性的，排序带来 `O(N log N)` 复杂度，并且在相同输入上与 `torchvision.ops.nms` 的行为一致。

### 4.3 第 3 步：框的编码与解码

在像素坐标与网络实际回归的 `(tx, ty, tw, th)` 目标之间互相转换。

~~~python
# 本块中文说明：在像素框与 (tx, ty, tw, th) 回归目标之间编码与解码。
def encode(box_xyxy, cell_x, cell_y, stride, anchor_wh):
    x1, y1, x2, y2 = box_xyxy
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = x2 - x1
    h = y2 - y1
    off_x = np.clip(cx / stride - cell_x, 1e-6, 1 - 1e-6)
    off_y = np.clip(cy / stride - cell_y, 1e-6, 1 - 1e-6)
    tx = np.log(off_x / (1 - off_x))
    ty = np.log(off_y / (1 - off_y))
    tw = np.log(w / anchor_wh[0] + 1e-8)
    th = np.log(h / anchor_wh[1] + 1e-8)
    return np.array([tx, ty, tw, th])


def decode(tx_ty_tw_th, cell_x, cell_y, stride, anchor_wh):
    tx, ty, tw, th = tx_ty_tw_th
    cx = (sigmoid(tx) + cell_x) * stride
    cy = (sigmoid(ty) + cell_y) * stride
    w = anchor_wh[0] * np.exp(tw)
    h = anchor_wh[1] * np.exp(th)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))
~~~

测试方法：先编码一个中心严格位于格子内部的框，再解码，应该得到原来的框（只差浮点误差）。`encode` 把中心偏移保存成 logit，也就是 `decode` 中 `sigmoid` 的逆运算。clip 让 logit 保持有限；中心恰好落在格子边缘时，最多被挪动 `1e-6` 个格子。后面的 `assign_targets` 存的是同样的 logit，因此检测头是在 `decode` 期望的空间里接受训练的。

### 4.4 第 4 步：一个最小 YOLO 检测头

在特征图上做一次 1×1 卷积，再重排成 `(B, S, S, num_anchors, 5 + C)`。

~~~python
# 本块中文说明：用 1×1 卷积实现最小 YOLO 检测头并重排输出维度。
import torch
import torch.nn as nn

class YOLOHead(nn.Module):
    def __init__(self, in_c, num_anchors, num_classes):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        self.conv = nn.Conv2d(in_c, num_anchors * (5 + num_classes), kernel_size=1)

    def forward(self, x):
        n, _, h, w = x.shape
        y = self.conv(x)
        y = y.view(n, self.num_anchors, 5 + self.num_classes, h, w)
        y = y.permute(0, 3, 4, 1, 2).contiguous()
        return y
~~~

输出形状是：`(N, H, W, num_anchors, 5 + C)`。最后一维依次放着 `[tx, ty, tw, th, obj, cls_0, ..., cls_{C-1}]`。

### 4.5 第 5 步：真值分配

对每个真值框，决定由哪个 `(格子, 锚框)` 对它负责。

~~~python
# 本块中文说明：把每个真值框分配给最匹配的（网格单元、锚框）槽位并写入目标张量。
def assign_targets(boxes_xyxy, classes, anchors, stride, grid_size, num_classes):
    num_anchors = len(anchors)
    target = np.zeros((grid_size, grid_size, num_anchors, 5 + num_classes), dtype=np.float32)
    has_obj = np.zeros((grid_size, grid_size, num_anchors), dtype=bool)

    for box, cls in zip(boxes_xyxy, classes):
        x1, y1, x2, y2 = box
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        gx, gy = int(cx / stride), int(cy / stride)
        bw, bh = x2 - x1, y2 - y1

        ious = np.array([
            (min(bw, aw) * min(bh, ah)) / (bw * bh + aw * ah - min(bw, aw) * min(bh, ah))
            for aw, ah in anchors
        ])
        best = int(np.argmax(ious))
        aw, ah = anchors[best]

        off_x = np.clip(cx / stride - gx, 1e-6, 1 - 1e-6)
        off_y = np.clip(cy / stride - gy, 1e-6, 1 - 1e-6)
        target[gy, gx, best, 0] = np.log(off_x / (1 - off_x))
        target[gy, gx, best, 1] = np.log(off_y / (1 - off_y))
        target[gy, gx, best, 2] = np.log(bw / aw + 1e-8)
        target[gy, gx, best, 3] = np.log(bh / ah + 1e-8)
        target[gy, gx, best, 4] = 1.0
        target[gy, gx, best, 5 + cls] = 1.0
        has_obj[gy, gx, best] = True
    return target, has_obj
~~~

锚框选择用“与真值框的形状 IoU 最大”——一个廉价的代理指标，与 YOLOv2／v3 的分配方式一致。v5 及之后使用更精细的策略（任务对齐匹配、dynamic k），是对同一想法的改良。

### 4.6 第 6 步：三部分损失

~~~python
# 本块中文说明：计算框回归、目标置信度与分类三部分损失并加权求和。
def yolo_loss(pred, target, has_obj, lambda_coord=5.0, lambda_obj=1.0, lambda_noobj=0.5, lambda_cls=1.0):
    has_obj_t = torch.from_numpy(has_obj).bool()
    target_t = torch.from_numpy(target).float()

    # box-regression loss: only on cells with objects
    box_pred = pred[..., :4][has_obj_t]
    box_true = target_t[..., :4][has_obj_t]
    loss_box = torch.nn.functional.mse_loss(box_pred, box_true, reduction="sum")

    # objectness loss
    obj_pred = pred[..., 4]
    obj_true = target_t[..., 4]
    loss_obj_pos = torch.nn.functional.binary_cross_entropy_with_logits(
        obj_pred[has_obj_t], obj_true[has_obj_t], reduction="sum")
    loss_obj_neg = torch.nn.functional.binary_cross_entropy_with_logits(
        obj_pred[~has_obj_t], obj_true[~has_obj_t], reduction="sum")

    # classification loss on cells with objects
    cls_pred = pred[..., 5:][has_obj_t]
    cls_true = target_t[..., 5:][has_obj_t]
    loss_cls = torch.nn.functional.binary_cross_entropy_with_logits(
        cls_pred, cls_true, reduction="sum")

    total = (lambda_coord * loss_box
             + lambda_obj * loss_obj_pos
             + lambda_noobj * loss_obj_neg
             + lambda_cls * loss_cls)
    return total, {"box": loss_box.item(), "obj_pos": loss_obj_pos.item(),
                   "obj_neg": loss_obj_neg.item(), "cls": loss_cls.item()}
~~~

四个损失权重，每个 YOLO 教程要么把它们写死，要么拿它们做扫描。比例很重要：`lambda_coord=5, lambda_noobj=0.5` 复刻原版 YOLOv1 论文，至今仍是一个合理的默认值。

核对（补充）：`yolo_loss` 里的布尔掩码 `has_obj_t` 形状是 `(S, S, A)`；为让掩码维度对齐，本节与第五节的示例都传入形如 `(S, S, A, 5 + C)` 的 4 维 `pred`（即单张图、去掉 batch 维）。若直接传入 4.4 的 5 维头输出 `(N, H, W, A, 5 + C)`，需要按实际 PyTorch 版本的布尔掩码维度规则核对，见第七节第 7 条。

### 4.7 第 7 步：推理流水线

解码检测头的原始输出，施加 sigmoid／exp，按 objectness 阈值过滤，再做 NMS。

~~~python
# 本块中文说明：解码检测头输出、按置信度过滤并执行 NMS 得到最终框。
def postprocess(pred_tensor, anchors, stride, img_size, conf_threshold=0.25, iou_threshold=0.45):
    pred = pred_tensor.detach().cpu().numpy()
    grid_h, grid_w = pred.shape[1], pred.shape[2]
    num_anchors = len(anchors)

    boxes, scores, classes = [], [], []
    for gy in range(grid_h):
        for gx in range(grid_w):
            for a in range(num_anchors):
                tx, ty, tw, th, obj, *cls = pred[0, gy, gx, a]
                score = sigmoid(obj) * sigmoid(np.array(cls)).max()
                if score < conf_threshold:
                    continue
                cls_idx = int(np.argmax(cls))
                cx = (sigmoid(tx) + gx) * stride
                cy = (sigmoid(ty) + gy) * stride
                w = anchors[a][0] * np.exp(tw)
                h = anchors[a][1] * np.exp(th)
                boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                scores.append(float(score))
                classes.append(cls_idx)

    if not boxes:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)
    boxes = np.array(boxes)
    scores = np.array(scores)
    classes = np.array(classes)
    keep = nms(boxes, scores, iou_threshold)
    return boxes[keep], scores[keep], classes[keep]
~~~

这就是完整的评估路径：检测头 → 解码 → 阈值过滤 → NMS。

## 五、把代码运行起来：补充入口与检查

原文七个步骤是一组彼此依赖的函数：第 1 步给出 `box_iou` 与 `np`，第 2 步的 `nms` 调用 `box_iou`，第 3 步给出 `encode`、`decode`、`sigmoid`，第 4 步给出 `YOLOHead` 与 `torch`，第 5 步 `assign_targets`，第 6 步 `yolo_loss`，第 7 步 `postprocess` 调用 `nms` 与 `sigmoid`。把 4.1～4.7 按顺序贴进同一个 `.py` 文件后，已经不存在未定义的函数；原文没有提供的是把它们串起来的入口、训练循环和数据集。下面给一个接在第 7 步之后的入口片段，只做本篇能手算的检查，**未执行，数值以实际运行为准**。其中 `np` 与 `torch` 已由第 1、4 步导入，`import math` 是本入口新增的。

~~~python
# 本块中文说明：接在第 7 步之后的补充入口与可手算断言（未执行，数值以实际运行为准）。
import math

# 1) IoU：A=(0,0,4,4)、B=(2,0,6,4) 的 IoU = 8/24；另一框与 A 不相交，IoU = 0。
boxes_a = np.array([[0.0, 0.0, 4.0, 4.0]])
boxes_b = np.array([[2.0, 0.0, 6.0, 4.0], [10.0, 10.0, 12.0, 12.0]])
ious = box_iou(boxes_a, boxes_b)
assert ious.shape == (1, 2)
# 可手算预期：交集 2×4=8，并集 16+16−8=24，IoU=8/24。
assert np.isclose(ious[0, 0], 8.0 / 24.0)
assert ious[0, 1] == 0.0

# 2) NMS：分数 A=0.9、B=0.8、C=0.7；IoU(A,B)=1/3，IoU(A,C)=0。
boxes = np.array([[0.0, 0.0, 4.0, 4.0],
                  [2.0, 0.0, 6.0, 4.0],
                  [10.0, 10.0, 12.0, 12.0]])
scores = np.array([0.9, 0.8, 0.7])
# 可手算预期：阈值 0.3 时 1/3 > 0.3，B 被删，保留 [0, 2]。
assert nms(boxes, scores, iou_threshold=0.3).tolist() == [0, 2]
# 可手算预期：阈值 0.45 时 1/3 ≤ 0.45，B 保留，结果为 [0, 1, 2]。
assert nms(boxes, scores, iou_threshold=0.45).tolist() == [0, 1, 2]

# 3) 解码与编码：手算例的原始框 (46, 20, 66, 60)，cell=(3, 2)，stride=16，anchor=(20, 40)。
decoded = decode(np.array([0.0, 0.0, 0.0, 0.0]), 3, 2, 16, (20.0, 40.0))
# 可手算预期：sigmoid(0)=0.5，中心 (3.5×16, 2.5×16)=(56, 40)，宽高 (20, 40)。
assert np.allclose(decoded, [46.0, 20.0, 66.0, 60.0])
roundtrip = decode(encode(decoded, 3, 2, 16, (20.0, 40.0)), 3, 2, 16, (20.0, 40.0))
# 可手算预期：off_x=off_y=0.5 → tx=ty=0，tw=th≈0（含 1e-8 偏移），解码应还原原框。
assert np.allclose(roundtrip, decoded, atol=1e-5)

# 4) 真值分配：一个中心在格子 (3, 2) 的 20×40 框，应选中同样大小的第 0 个锚框。
target, has_obj = assign_targets(
    boxes_xyxy=np.array([[46.0, 20.0, 66.0, 60.0]]),
    classes=[2],
    anchors=[(20.0, 40.0), (40.0, 20.0)],
    stride=16,
    grid_size=4,
    num_classes=3,
)
# 可手算预期：中心 (56, 40) → (gx, gy) = (3, 2)；锚框 0 形状 IoU = 1，锚框 1 形状 IoU = 1/3，选 0。
assert has_obj[2, 3, 0] and has_obj.sum() == 1
assert target.shape == (4, 4, 2, 8)
# 可手算预期：tx=ty=log(1)=0，tw=th=log(1+1e-8)≈0，objectness=1，类别 2 的 one-hot 位=1。
assert np.isclose(target[2, 3, 0, 0], 0.0)
assert np.isclose(target[2, 3, 0, 2], 0.0, atol=1e-7)
assert target[2, 3, 0, 4] == 1.0 and target[2, 3, 0, 5 + 2] == 1.0

# 5) YOLO 头输出形状：1 张图、8 个输入通道、4×5 特征图、2 个锚框、3 个类别。
head = YOLOHead(in_c=8, num_anchors=2, num_classes=3)
out = head(torch.zeros(1, 8, 4, 5))
# 可手算预期：(N, H, W, num_anchors, 5 + C) = (1, 4, 5, 2, 8)。
assert tuple(out.shape) == (1, 4, 5, 2, 8)

# 6) 损失：4 维 pred（单张图、无 batch 维）与 3 维 has_obj 掩码对齐；全 0 预测、只有 1 个正样本。
pred = torch.zeros(4, 4, 2, 8)
total, parts = yolo_loss(pred, target, has_obj)
# 可手算预期：正样本 objectness 贡献 log 2；31 个负样本槽位贡献 31×log 2×0.5；
#              3 个类别位贡献 3×log 2；框回归误差 ≈ 2×(1e-8)² 可忽略。
#              合计 = log 2 × (1 + 15.5 + 3) = 19.5 × log 2。
assert abs(total.item() - 19.5 * math.log(2)) < 1e-5
assert abs(parts["cls"] - 3 * math.log(2)) < 1e-5

# 7) 推理后处理：全 0 输出时 obj=0.5，类别 sigmoid 最大值=0.5，乘积 0.25；阈值 0.5 下全部被过滤。
empty_pred = torch.zeros(1, 4, 4, 2, 8)
boxes_out, scores_out, classes_out = postprocess(
    empty_pred, [(20.0, 40.0), (40.0, 20.0)], 16, 64, conf_threshold=0.5)
# 可手算预期：0.25 < 0.5，所有候选被跳过，返回三个空数组。
assert boxes_out.shape == (0, 4) and scores_out.shape == (0,) and classes_out.shape == (0,)
~~~

补充检查方法：实际运行时，先用 `box_iou` 与 `torchvision.ops.box_iou` 对照随机框（第九节第 1 题）；再用 `encode`／`decode` 做往返测试，看最大绝对误差是否在浮点误差量级；然后给一个真值框跑 `assign_targets`，确认只有一个 `(gy, gx, best)` 槽位为真、目标值符号合理；把 `YOLOHead` 的输出先 `.detach()` 再传给 `yolo_loss` 时注意上面的维度与设备说明。真跑起来的损失数值与过滤结果需实际运行核对，不能从本笔记推算。

## 六、Use It：使用现成工具

`torchvision.models.detection` 自带生产级检测器，结构与上面搭好的概念相同。加载一个预训练模型只要三行。

~~~python
# 本块中文说明：用 torchvision 加载预训练的 Faster R-CNN 并对随机输入做一次推理。
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
model.eval()
with torch.no_grad():
    predictions = model([torch.randn(3, 400, 600)])
print(predictions[0].keys())
print(f"boxes:  {predictions[0]['boxes'].shape}")
print(f"scores: {predictions[0]['scores'].shape}")
print(f"labels: {predictions[0]['labels'].shape}")
~~~

核对声明（补充）：这里的输入是 `torch.randn(3, 400, 600)`，随机生成的单张图用列表包成一批，因此不依赖任何数据集变量；`weights="DEFAULT"` 会联网下载预训练权重，需提前准备网络与缓存，本次没有下载。输出 `predictions[0]` 按 torchvision 检测模型惯例是一个含 `boxes`、`scores`、`labels` 等键的字典，三类张量的具体形状取决于模型的后处理（如分数阈值与 NMS），原课未给出运行结果，本篇不虚构数字，需实际运行核对。

对实时推理流水线来说，`ultralytics`（YOLOv8／v9）是标准选择：`from ultralytics import YOLO; model = YOLO('yolov8n.pt'); model(img)`。模型在内部处理解码与 NMS，并返回与你上面搭好的相同的 `boxes / scores / labels` 三元组。

## 七、失败模式、原文边界与工程注意

1. 损失只让含物体的格子参与框回归与分类（原文）：空格子只参与 objectness 损失，教模型保持沉默；`lambda_noobj` 通常很小（约 0.5），因为绝大多数格子是空的，否则会把总损失淹没。
2. 指标要四项一起看（原文）：在 mAP@0.5 上强、在 mAP@0.5:0.95 上弱，说明定位粗糙，用更好的框回归损失来修；精确率高、召回率低，说明太保守，降低置信度阈值或提高 objectness 权重。
3. 现代变体换的是零件不是结构（原文）：NMS 阈值典型 0.45，`soft-NMS`、`DIoU-NMS`、RT-DETR 等只替换实现；CIoU／DIoU 框损失、focal loss、quality focal loss 也不改变三成分损失的骨架。原文“匹配 `torchvision.ops.nms` 行为”的说法需实际运行核对，本笔记未验证。
4. 输出张量维度有一处原文表述不一致（补充）：2.1 首句写 `(S x S x (5 + C))`，少了锚框数 B；按后文、图和 4.4 的代码，应为 `S × S × B × (5 + C)`。VOC 设置 `S=13, B=2, C=20` 时每格 50 个数（0.3 节）。
5. 编码与解码有数值边界（补充）：`off_x`、`off_y` 被 clip 到 `[1e-6, 1−1e-6]`，中心恰好压在格子边上时最多被挪动 `1e-6` 个格子（原文已说明）；`tw`、`th` 里的 `+ 1e-8` 用来防止框宽或高为 0 时对 0 取对数。
6. 真值分配有覆盖与越界风险（补充）：`assign_targets` 对每个真值框只写一个 `(gy, gx, best)` 槽位，两个物体的中心若落在同一格且选中同一锚框，后写的会覆盖先写的；`int(cx / stride)` 在框中心恰好落在图像右边界或下边界时可能取到等于 `grid_size` 的下标而越界，实际数据应保证中心在图像内部。
7. `yolo_loss` 有维度与设备两个坑（补充）：`has_obj_t` 是 3 维 `(S, S, A)` 布尔掩码，传给 4.4 的 5 维输出 `(N, H, W, A, 5 + C)` 时掩码维度对不上（原文未写明 `pred` 是否带 batch 维，需实际运行核对；可先取 `pred[0]` 去掉 batch 维，或把掩码扩成 `(N, S, S, A)`）；另外目标张量由 `torch.from_numpy` 建在 CPU 上，`pred` 在 GPU 上会设备不匹配，需要把掩码与目标张量搬到 `pred` 所在设备。
8. 原文边界（补充）：`postprocess` 只处理 `pred[0, ...]`，一次一张图；参数 `img_size` 在函数体内没有用到；原文也没有给出数据集、数据加载、优化器与训练循环，Build It 到损失函数和推理流水线为止，不能直接训练出一个检测器。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单（两个文件）：

- `outputs/prompt-detection-metric-reader.md`——一个提示词：把一行 `precision, recall, AP, mAP@0.5:0.95` 变成一句话诊断，以及唯一最有用的下一步实验。
- `outputs/skill-anchor-designer.md`——一个技能：给定由真值框组成的数据集，对 `(w, h)` 做 k-means，返回每个 FPN 层级的锚框集合，以及挑选合适锚框数量所需的覆盖率统计。

本课可复用的中文检查模板（按本课要点整理，补充）：

~~~markdown
检查目标检测流水线：
1. 数据与框格式：所有框是否统一成 (x1, y1, x2, y2)，是否检查 x2 > x1、y2 > y1，以及框是否在图像范围内。
2. 网格与锚框：输入尺寸、特征图尺寸与 stride 是否满足 输入 = 特征图 × stride；锚框形状与数量从哪里来（人工先验还是 k-means），各 FPN 层级是否记录覆盖率。
3. 检测头与解码：输出维度是否为 (N, H, W, num_anchors, 5 + C)；encode 与 decode 是否用同一组 stride、格子坐标与锚框，并做过往返误差检查。
4. 真值分配：每个真值框是否恰好写入一个 (gy, gx, best) 槽位；是否有同格同锚框覆盖；has_obj 的总数是否等于目标数（重叠覆盖时除外）。
5. 损失：记录四个权重（coord、obj、noobj、cls）与有/无物体格子比例；确认框回归与分类只在 obj=1 处算，objectness 正负样本分开算。
6. 推理：确认 score = sigmoid(obj) × max(sigmoid(cls)) 的公式、conf_threshold 与 iou_threshold 取值；NMS 是否按分数降序且删除 IoU 严格大于阈值的框；batch 维是否逐张处理。
7. 指标：报告 precision@IoU=0.5、recall@IoU=0.5、AP@0.5、mAP@0.5:0.95 四项；区分“定位粗糙”与“太保守”两类诊断及对应修法。
8. 声明：哪些数字是原课参考、哪些是可手算预期、哪些需要实际运行核对；未运行的代码与断言不得写成实测结论。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 实现 `box_iou`，并在 1,000 对随机框上把它与 `torchvision.ops.box_iou` 对比。验证最大绝对差小于 `1e-6`。验收标准：报告 1,000 对随机框上的最大绝对差并给出是否小于 `1e-6` 的结论；说明随机框的坐标范围、是否排序（`x1 < x2, y1 < y2`）以及允许面积为 0 的情形如何处理；对比结果需实际运行核对，本笔记未运行（补充）。
2. **（Medium）** 把 `yolo_loss` 移植成使用 `CIoU` 框损失代替 MSE 的版本。在一个 100 张图的合成数据集上，展示在相同 epoch 数下 CIoU 收敛到的最终 mAP@0.5:0.95 比 MSE 更好。验收标准：给出 CIoU 的实现与公式出处、相同数据划分／随机种子／epoch 数的对照设置，以及两者最终 mAP@0.5:0.95 的数值表；结论必须来自实际运行，若未出现“CIoU 更好”也如实报告，不得直接写原课预期（补充）。
3. **（Hard）** 实现多尺度推理：把同一张图以三种分辨率送入模型，把三组框预测合并，最后只跑一次 NMS。在一个留出集上测量它相对于单尺度推理的 mAP 提升。验收标准：写明三种分辨率与各自的解码／坐标还原方式（保证合并前都在原图像素坐标下）；说明框并集后只做一次 NMS 而不是每个尺度各做一次；在留出集上报单尺度与多尺度的 mAP@0.5:0.95 对照及提升值，数值需实际运行核对（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 锚框（Anchor） | “框先验” | 每个网格单元上预先定义的框形状；网络从它出发预测偏移量（delta），而不是直接回归绝对坐标 |
| 交并比（IoU） | “重叠度” | 两个框的交集面积除以并集面积；检测中通用的相似度度量 |
| 非极大值抑制（NMS） | “去重” | 贪心算法：保留分数最高的预测，删除与之重叠超过阈值的其他预测 |
| 目标置信度（Objectness） | “这里有没有东西” | 每个锚框、每个格子的一个标量，预测是否有一个物体的中心落在该格子中 |
| 网格步长（Grid stride） | “下采样倍数” | 每个网格单元对应的像素数；416 像素输入配 13×13 网格检测头时步长是 32 |
| 平均精度均值（mAP） | “Mean average precision” | 精确率—召回率曲线下面积按类别平均；对 COCO 还要在 IoU 阈值上再平均 |
| AP@0.5 | “PASCAL VOC AP” | IoU 阈值取 0.5 时的平均精度；该指标较宽松的版本 |
| mAP@0.5:0.95 | “COCO AP” | 在 IoU 阈值 0.5 到 0.95、步长 0.05 上对 AP 取平均；严格的版本，也是当前社区的标准 |

完成检查：

- 能说出输出张量每个位置 `5 + C` 个数的含义，并算出 VOC 设置下每格 50 个、整图 8,450 个数（0.3 节）。
- 能解释网格与锚框各自解决什么问题：物体在空间上被锚定，大框难以从零回归。
- 能手算 IoU、解码一个框，并走一遍两个阈值下的 NMS（0.3 节）。
- 能写出 YOLO 三部分损失，并说明哪些格子参与框回归、分类与 objectness 的哪一项。
- 能说清 NMS 的流程与 `O(N log N)` 的来源。
- 能读懂四项检测指标，并给出“定位粗糙”与“太保守”两种诊断及对应修法。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：新笔记按新标准从头撰写。原文内容全译情况：Learning Objectives 4 条、The Problem 3 段、The Concept 7 个小节（2.1–2.7，含 1 张 mermaid 图、2 个无语言 ASCII 示意块、3 个 math 公式块、1 处 object-detection-nms 插图提及）、Build It 7 步、Use It 2 段＋1 个代码块、Ship It 2 个产出、Exercises 3 题、Key Terms 8 个术语、Further Reading 4 条。译入并重画 mermaid 图 1 张（检测流水线，原文四色 style 节点按三色 classDef 规范归类）；原文 3 个 math 公式块全部转为 $$ 并各配“公式解读”；原文 2 个无语言 ASCII 块转为 ~~~text 并翻译英文标注。原文 import 分散（`numpy` 在第 1 步、`torch` 与 `torch.nn` 在第 4 步），按顺序放在同一文件即可互相调用，未见缺失函数；原文没有给出数据集、优化器与训练循环，已在第五节补充最小入口与可手算断言并说明维度／设备注意。勘误与边界：原文 2.1 首句输出维度 `(S x S x (5 + C))` 漏乘锚框数 B，与同节后文、mermaid 图与 4.4 代码不一致，本篇保留原文并在 2.1 与第七节加注；`yolo_loss` 的 3 维掩码与 5 维头输出的维度关系原文未写明，已在 4.6、第五节与第七节标注需实际运行核对；`postprocess` 只处理 batch 第 0 张且 `img_size` 未使用，已注明。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

静态检查结果（2026-12-29，临时脚本 p4check_06_*.py 存于 `C:\Users\FTS5S40\AppData\Local\Temp\opencode`）：

- 正文 python 代码块共 9 个（原文逐字转录 8 个＋第五节补充入口 1 个），全部通过 `ast.parse` 静态语法检查。
- 原文 8 个 python 块与笔记中对应的 8 个块去掉首行中文说明后逐字一致。
- 围栏外未发现半角直引号与直角引号。
- 标题结构：零～十一全部在位；0.1–0.5、2.1–2.7、4.1–4.7 编号连续。

原文 Further Reading 部分的中译：

- [YOLOv1: You Only Look Once (Redmon et al., 2016)](https://arxiv.org/abs/1506.02640)——奠基论文；此后的每一代 YOLO 都是对这套结构的改良。
- [YOLOv3 (Redmon & Farhadi, 2018)](https://arxiv.org/abs/1804.02767)——引入多尺度 FPN 式检测头的论文；至今仍是最清晰的示意图。
- [Ultralytics YOLOv8 docs](https://docs.ultralytics.com)——当前的生产参考；覆盖数据集格式、数据增强与训练配方。
- [The Illustrated Guide to Object Detection (Jonathan Hui)](https://jonathan-hui.medium.com/object-detection-series-24d03a12f904)——对完整检测器大家族最好的大白话导览；理解 DETR、RetinaNet、FCOS 与 YOLO 之间关系时极为宝贵。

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
