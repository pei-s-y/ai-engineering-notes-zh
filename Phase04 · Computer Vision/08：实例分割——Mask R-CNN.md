# 08：实例分割——Mask R-CNN

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/08-instance-segmentation-mask-rcnn) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/08-instance-segmentation-mask-rcnn/docs/en.md)。原题：Instance Segmentation — Mask R-CNN。原文一句话导语：“给 Faster R-CNN 检测器加一个很小的掩码分支，你就得到了实例分割。最难的部分是 RoIAlign，它比看起来更难。”原文元信息：类型 Build + Learn；语言 Python；前置 本阶段第 06 课（YOLO）、本阶段第 07 课（U-Net）；时长约 75 分钟。

## 零、初学者先读：给检测器加一个会画掩码的小分支

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要先有本阶段第 06 课（YOLO）的检测框与 NMS 直觉、第 07 课（U-Net）的像素级掩码直觉；卷积与分类基础可回看[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)与[第04课](<04：图像分类.md>)。

### 0.1 先理解这一课在做什么

语义分割给每个类别画一张掩码，两张桌子如果都属于“桌子”类，就会被涂成连在一起的一整片。实例分割要的是每个物体各画一张掩码：桌子 A 一张、桌子 B 另一张，哪怕它们是同一类。Mask R-CNN 的做法很直接：拿一个 Faster R-CNN 检测器，在它已经找出的每个候选框上，再接一个小小的全卷积分支，专门预测这个框里物体的像素级掩码。真正麻烦的工程细节是“从候选框里裁出一块固定大小的特征”——框的角点落在像素之间，裁剪时只要取整一次，掩码精度就会掉一截，所以本课重点讲不取整的 RoIAlign，并亲手从零写一遍。之后用 torchvision 的预训练模型跑推理、替换检测头做自定义类别微调。

### 0.2 本课术语先翻成白话

- 实例分割（instance segmentation）＝每个物体一张自己的掩码，同类物体也彼此分开
- 语义分割（semantic segmentation）＝每个类别一张掩码，同类物体合并成一片
- Mask R-CNN＝Faster R-CNN 检测器＋一个很小的全卷积掩码分支
- 骨干网络（backbone）＝ResNet-50 或 ResNet-101，逐级抽出多尺度特征图
- FPN（Feature Pyramid Network，特征金字塔网络）＝自顶向下＋横向连接，让每个步长层级的特征都带有丰富语义
- RPN（Region Proposal Network，区域候选网络）＝在特征图上每个位置判断“这里有没有物体”并微调框的小卷积头
- 候选框（proposal）＝RPN 输出的、可能包住物体的框
- RoIAlign＝从任意浮点坐标的框里双线性采样出固定大小特征网格，全程不取整
- RoIPool＝2017 年以前的裁剪方式，会把坐标取整，已过时
- 双线性采样（bilinear sampling）＝用周围 4 个特征点按距离加权，算出小数坐标处的值
- 掩码头（mask head）＝很小的全卷积网络，为每个候选框的每个类别输出 28×28 掩码
- NMS（非极大值抑制）＝把互相重叠的低分框压掉，只留最好的几个
- IoU（交并比）＝两个框或两张掩码的重叠面积除以并集面积
- Mask AP＝用掩码 IoU 而不是框 IoU 算出来的平均精度，COCO 实例分割指标

### 0.3 用小数字走一遍

拿原文 ASCII 示意里的框，手动算一遍 RoIAlign 的坐标换算：

~~~text
框（输入图像像素坐标）：(x1, y1, x2, y2) = (34.7, 51.3, 98.2, 142.9)
特征图步长 16，spatial_scale = 1/16 = 0.0625，输出网格 output_size = 7。

第 1 步：换到特征图坐标（先乘 spatial_scale，再减 0.5）：
  x1 = 34.7 × 0.0625 − 0.5 = 2.16875 − 0.5 = 1.66875
  y1 = 51.3 × 0.0625 − 0.5 = 3.20625 − 0.5 = 2.70625
  x2 = 98.2 × 0.0625 − 0.5 = 6.1375  − 0.5 = 5.6375
  y2 = 142.9 × 0.0625 − 0.5 = 8.93125 − 0.5 = 8.43125

第 2 步：每个格子（bin）的宽和高：
  bin_w = (5.6375 − 1.66875) / 7 = 3.96875 / 7 ≈ 0.566964
  bin_h = (8.43125 − 2.70625) / 7 = 5.725 / 7 ≈ 0.817857

第 3 步：7 个采样点取每个格子的中心（首项 = 起点 + 半个格子，公差 = 格子宽）：
  x：1.952232, 2.519196, 3.086161, 3.653125, 4.220089, 4.787054, 5.354018
  y：3.115179, 3.933036, 4.750893, 5.568750, 6.386607, 7.204464, 8.022321
正中间的采样点（第 4 行第 4 列）是 (x, y) = (3.653125, 5.56875)，它是首尾两项的
中点：(1.952232 + 5.354018) / 2 = 3.653125，(3.115179 + 8.022321) / 2 = 5.56875。

对照 RoIPool：它会在框和格子边界上取整。按原文 ASCII 示意，
(34.7, 51.3, 98.2, 142.9) 取整后写成 (34, 51, 98, 142)：
x1 处 34.7 → 34 就丢了 0.7 个输入像素，而且每个格子边界还要再取整一次；
RoIAlign 把 1.66875 这样的浮点数一直保留到双线性采样那一步。

输出张量形状：C 个通道 × 7 × 7，即每个通道采样 7 × 7 = 49 个点。
~~~

（原文的“round”示例结果实际是向下取整而非四舍五入，见第十一节勘误说明。）以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按原课顺序读：第 1 步 `roi_align_single`（本课核心，约 25 行，输入单张特征图、一个框，输出固定大小特征）→ 第 2 步与 `torchvision.ops.roi_align` 对照 → 第 3 步加载预训练的 `maskrcnn_resnet50_fpn_v2` → 第 4 步推理并读出输出字典 → 第 5 步换掉框头与掩码头 → 第 6 步冻结骨干网络与 FPN。核心数据结构：`feature` 是形状 (C, H, W) 的单图特征图；`box` 是原图像素坐标的 (x1, y1, x2, y2)；输出是 (C, output_size, output_size) 的特征块；推理结果 `p` 是一个字典，含 `boxes`、`labels`、`scores`、`masks` 四个键，形状分别为 (N, 4)、(N,)、(N,)、(N, 1, H, W)。原文缺口：第 2 步块直接用了 `torch.randn` 与 `torch.tensor`，却没有自己写 `import torch`；它还用第 1 步的 `roi_align_single`。第 5 步依赖第 3 步导入的 `maskrcnn_resnet50_fpn_v2` 与权重枚举，第 6 步依赖第 5 步的变量 `custom`。这些块放在同一个文件里按顺序执行可以衔接，单独粘贴则报错；第五节会补一个最小单文件入口把这些导入与衔接说明白。

### 0.5 理解检查（含参考答案）

**问题1：** 语义分割已经能标出每个像素属于什么类别，为什么还要实例分割？举原文中的三个需求。

**参考答案：** 语义分割把同类物体合并成一片，数不出“有几个”。实例分割每个物体一张掩码，所以数个体（counting individuals）、跨帧跟踪（tracking across frames）、逐个体测量（墙上的每一块砖、显微镜图像里的每一个细胞）都需要它。

**问题2：** RoIAlign 与 RoIPool 的关键区别是什么？为什么在 stride 32 的特征图上取整误差更致命？

**参考答案：** RoIPool 把框和格子边界取整到整数，RoIAlign 全程保留浮点坐标并用双线性插值采样。步长 32 时，特征图上的 1 个像素对应原图 32 个像素，特征图上的微小错位会被放大成原图上的大片偏移，原文说取整最多可错开足足一个特征图像素，在 stride 32 时是灾难性的。

**问题3：** 掩码头为每个候选框的每个类别都输出一张 28×28 掩码，推理时怎么用？

**参考答案：** 只保留框头预测类别对应的那个通道，其余通道忽略——这样掩码预测与分类解耦。保留下来的 28×28 掩码再上采样到候选框在原图中的像素尺寸（torchvision 的输出已经是整图分辨率、取值在 [0, 1] 的浮点掩码，以 0.5 为阈值得到二值掩码）。

能答上这三问，再看下面的架构图与 RoIAlign 代码就顺了。

---

## 一、这一课解决什么问题？

语义分割给每个类别一张掩码。实例分割则给每个物体一张掩码，即使两个物体属于同一个类别也是如此。数个体、跨帧跟踪、对物体逐一测量（墙上每一块砖的边界框、显微镜图像里每一个细胞的边界框），全都需要实例分割。

Mask R-CNN（He 等人，2017）解决这个问题的方法是把实例分割重新表述为“检测＋一张掩码”。这个设计非常干净，以至于此后五年里几乎每篇实例分割论文都是 Mask R-CNN 的变体，而 torchvision 的实现至今仍是中小型数据集上的生产默认选择。

最难的工程问题是采样：一个候选框的角点并不与像素边界对齐，怎样从它里面裁出一块固定大小的特征区域？这里做错，处处都会损失零点几个 mAP 点。RoIAlign 就是答案。

原课学习目标（Learning Objectives）的翻译：

- 端到端梳理 Mask R-CNN 架构：骨干网络（backbone）、FPN、RPN、RoIAlign、框头（box head）、掩码头（mask head）。
- 从零实现 RoIAlign，并解释为什么 RoIPool 不再被使用。
- 使用 torchvision 的 `maskrcnn_resnet50_fpn_v2` 预训练模型获得生产质量的实例掩码，并正确读懂它的输出格式。
- 在小规模自定义数据集上微调 Mask R-CNN：替换框头和掩码头，并保持骨干网络冻结。

## 二、核心概念与推导

### 2.1 整体架构

原文用一张流程图给出 Mask R-CNN 的整体结构：

```mermaid
flowchart LR
    IMG["输入图像"] --> BB["ResNet<br/>骨干网络"]
    BB --> FPN["特征<br/>金字塔网络"]
    FPN --> RPN["区域<br/>候选<br/>网络"]
    FPN --> RA["RoIAlign"]
    RPN -->|"前 K 个候选框"| RA
    RA --> BH["框头<br/>（分类＋细化）"]
    RA --> MH["掩码头<br/>（14×14 卷积）"]
    BH --> NMS["NMS"]
    MH --> NMS
    NMS --> OUT["边界框＋<br/>类别＋掩码"]
    classDef featFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef propFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef headFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class IMG,BB,FPN featFill
    class RPN,RA propFill
    class BH,MH,NMS,OUT headFill
```

（对应原文 mermaid 图翻译重画：蓝色＝输入与特征提取（输入图像、ResNet 骨干、FPN），黄色＝候选框生成与采样（RPN、RoIAlign），绿色＝预测头与输出（框头、掩码头、NMS、输出）。）读图两句：ResNet 骨干先抽出多尺度特征，FPN 把它整理成特征金字塔；RPN 在金字塔上提出前 K 个候选框，RoIAlign 为每个候选框采样出固定大小的特征块，再同时送给框头和掩码头；两路结果一起送进 NMS，最后输出每个物体的边界框、类别和掩码。

要理解五个部件：

1. **骨干网络（Backbone）**——在 ImageNet 上训练过的 ResNet-50 或 ResNet-101。产出步长为 4、8、16、32 的特征图层级。
2. **FPN（Feature Pyramid Network，特征金字塔网络）**——自顶向下＋横向连接，让每个层级都得到 C 通道的、语义丰富的特征。检测时按物体大小去查询对应步长的 FPN 层级。
3. **RPN（Region Proposal Network，区域候选网络）**——一个小卷积头，在每个锚点位置上预测“这里有没有物体？”以及“框该怎么微调？”。每张图产生约 1000 个候选框。
4. **RoIAlign**——从任意 FPN 层级上的任意框里采样出固定大小（例如 7×7）的特征块。用双线性采样，不做量化。
5. **头（Heads）**——一个两层的框头，负责细化边界框并选出类别；再加一个小卷积头，为每个候选框输出一张 `28x28` 的二值掩码。

### 2.2 为什么用 RoIAlign 而不是 RoIPool

最早的 Fast R-CNN 用的是 RoIPool：它把一个候选框切成网格，在每个格子里取特征最大值，并把所有坐标四舍五入到整数。这种取整让特征图相对输入像素坐标最多错开整整一个特征图像素——在 224×224 的图像上很小，但当特征图步长为 32 时是灾难性的。

原文用一段 ASCII 示意对照两种做法：

~~~text
RoIPool：
  框 (34.7, 51.3, 98.2, 142.9)
  取整 -> (34, 51, 98, 142)
  划分网格 -> 每个格子边界再取整
  误差在每一步累积

RoIAlign：
  框 (34.7, 51.3, 98.2, 142.9)
  用双线性插值在精确的浮点坐标处采样
  全程不取整
~~~

RoIAlign 不花额外代价就把 COCO 上的 Mask AP 提高了 3～4 个点。现在每个在意定位精度的检测器都在用它——YOLOv7 seg、RT-DETR、Mask2Former 都是如此。

### 2.3 一段话讲清 RPN

在特征图的每个位置上，放置 K 个不同大小和形状的锚框（anchor box）。为每个锚框预测一个“物体性”分数，以及一个回归偏移量，用来把锚框变成更贴合物体的框。按分数保留前约 1,000 个框，在 IoU 为 0.7 时做 NMS，再把幸存者交给后面的头。RPN 用自己的小损失训练——结构与第 06 课的 YOLO 损失相同，只是类别变成两个（有物体／无物体）。

### 2.4 掩码头

对每个候选框（RoIAlign 之后），掩码头是一个很小的 FCN：四个 3×3 卷积、一个 2 倍反卷积，最后是一个 1×1 卷积，在 `28x28` 分辨率上产生 `num_classes` 个输出通道。只保留预测类别对应的那个通道，其余通道忽略。这样就把掩码预测与分类解耦了。

把 28×28 的掩码上采样到候选框在原图中的像素大小，就得到最终的二值掩码。

### 2.5 损失

Mask R-CNN 的五个损失加在一起：

$$L = L_{\text{rpn\_cls}} + L_{\text{rpn\_box}} + L_{\text{box\_cls}} + L_{\text{box\_reg}} + L_{\text{mask}}$$

公式解读：总损失是五项之和，按“谁在学什么”分成三组——前两项训练 RPN（候选框的“有没有物体”二分类＋候选框坐标回归）；中间两项训练框头（在 C+1 个类别上的分类交叉熵，含背景；以及框细化上的 smooth L1）；最后一项训练掩码头（28×28 掩码上逐像素的二值交叉熵）。五项各自有一个默认权重，torchvision 实现把这些权重暴露成构造函数的参数，可按任务调节。

- `L_rpn_cls`、`L_rpn_box`——RPN 候选框的物体性（objectness）＋框回归。
- `L_box_cls`——框头分类器在 (C+1) 个类别（包括背景）上的交叉熵。
- `L_box_reg`——框头框细化上的 smooth L1。
- `L_mask`——28×28 掩码输出上的逐像素二值交叉熵。

每个损失都有自己的默认权重；torchvision 实现把它们作为构造函数参数暴露出来。

### 2.6 输出格式

`torchvision.models.detection.maskrcnn_resnet50_fpn_v2` 返回一个字典列表，每张图一个字典：

~~~text
{
    "boxes":  (N, 4)，像素坐标 (x1, y1, x2, y2)，
    "labels": (N,)，类别 ID，0 = 背景，所以真实类别下标从 1 开始，
    "scores": (N,)，置信度分数，
    "masks":  (N, 1, H, W)，取值在 [0, 1] 的浮点掩码——以 0.5 为阈值得到二值掩码，
}
~~~

掩码已经是整图分辨率了。28×28 的掩码头输出已在内部被上采样。

原文此处配有名为 cv3-roialign-sampling 的插图（本笔记未收录原图）。

## 三、操作前准备

前置知识：本阶段第 06 课（YOLO）的检测框、IoU 与 NMS，第 07 课（U-Net）的编码器—解码器结构与像素级掩码；[第04课](<04：图像分类.md>)的 torchvision 使用习惯。若对卷积特征图、步长（stride）与通道概念不熟，先回看[第02课](<02：从零实现卷积.md>)与[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)。

运行环境：Windows 与 WSL 均可；Python 版本随所安装的 PyTorch／torchvision 发行版而定，建议 Python 3.9 以上（补充）。依赖按原文 import 汇总：`torch`、`torch.nn.functional`；`torchvision.ops.roi_align`；`torchvision.models.detection` 的 `maskrcnn_resnet50_fpn_v2` 与 `MaskRCNN_ResNet50_FPN_V2_Weights`；`torchvision.models.detection.faster_rcnn.FastRCNNPredictor` 与 `torchvision.models.detection.mask_rcnn.MaskRCNNPredictor`。Use It 末尾提到的 `pycocotools` 评估器需要另行安装。原文没有给安装命令，下面按需补充：

~~~bash
# 本块中文说明：补充安装本课依赖（原文未给安装命令，未执行）。
python -m pip install torch torchvision pycocotools
~~~

先激活你已有的 WSL Python 虚拟环境；第 3～6 步用默认权重（`MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT`）会联网下载 COCO 预训练权重，离线环境需预先缓存。下文安装命令只供你按需执行，本次没有替你安装、下载模型或运行任何代码。

原文缺的导入声明（供第五节呼应）：第 1 步块有 `import torch` 与 `import torch.nn.functional as F`；第 2 步块只有 `from torchvision.ops import roi_align`，却直接调用 `torch.randn`、`torch.tensor`，单独粘贴会因缺少 `import torch` 报错，而且它依赖第 1 步的 `roi_align_single`；第 4 步块沿用第 3 步的 `model` 与 `torch`；第 5 步块沿用第 3 步导入的 `maskrcnn_resnet50_fpn_v2` 与 `MaskRCNN_ResNet50_FPN_V2_Weights`；第 6 步块沿用第 5 步的 `custom`。按顺序放在同一文件里即可衔接，第五节给出单文件入口与导入补齐。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 6 个步骤、7 个 python 代码块（第 4 步含两段连续代码）；加上 Use It 的 1 个块，原文共 8 个 python 块。以下代码逐字转录（原文块之间的导入与顺序依赖见第三节，补齐方式见第五节）。

### 4.1 第 1 步：从零实现 RoIAlign

原文导语：“这是 Mask R-CNN 里唯一一个用代码比用文字更好理解的组件。”

~~~python
# 本块中文说明：从零实现单个框的 RoIAlign，用双线性采样得到固定大小特征块。
import torch
import torch.nn.functional as F

def roi_align_single(feature, box, output_size=7, spatial_scale=1 / 16.0):
    """
    feature: (C, H, W) single-image feature map
    box: (x1, y1, x2, y2) in original image pixel coordinates
    output_size: side of the output grid (7 for box head, 14 for mask head)
    spatial_scale: reciprocal of the feature map stride
    """
    C, H, W = feature.shape
    x1, y1, x2, y2 = [c * spatial_scale - 0.5 for c in box]
    bin_w = (x2 - x1) / output_size
    bin_h = (y2 - y1) / output_size

    grid_y = torch.linspace(y1 + bin_h / 2, y2 - bin_h / 2, output_size)
    grid_x = torch.linspace(x1 + bin_w / 2, x2 - bin_w / 2, output_size)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    gx = 2 * (xx + 0.5) / W - 1
    gy = 2 * (yy + 0.5) / H - 1
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    sampled = F.grid_sample(feature.unsqueeze(0), grid, mode="bilinear",
                            align_corners=False)
    return sampled.squeeze(0)
~~~

每一个数都落在经双线性采样的位置上。没有取整，没有量化，也没有被丢弃的梯度。

代码要点（补充，对照 0.3 算例）：`box` 用原图像素坐标，先乘 `spatial_scale` 再减 `0.5`，换成与 `align_corners=False` 约定一致的特征图坐标；每个格子的采样点取格子中心，由 `torch.linspace` 生成；`gx`、`gy` 再把特征图坐标归一化到 `grid_sample` 所需的 [-1, 1] 区间；返回形状为 (C, output_size, output_size)。函数名里的 single 指一次处理一张图的一个框。

### 4.2 第 2 步：与 torchvision 的 RoIAlign 对照

原文只给代码、没有导语；块后说明：“当 `sampling_ratio=1` 且 `aligned=True` 时，两者在 `1e-5` 以内一致。”

~~~python
# 本块中文说明：把自写 RoIAlign 与 torchvision 的 roi_align 在同一随机特征图和框上对比。
from torchvision.ops import roi_align

feature = torch.randn(1, 16, 50, 50)
boxes = torch.tensor([[0, 10, 20, 100, 90]], dtype=torch.float32)  # (batch_idx, x1, y1, x2, y2)

ours = roi_align_single(feature[0], boxes[0, 1:].tolist(), output_size=7, spatial_scale=1/4)
theirs = roi_align(feature, boxes, output_size=(7, 7), spatial_scale=1/4, sampling_ratio=1, aligned=True)[0]

print(f"shape ours:   {tuple(ours.shape)}")
print(f"shape theirs: {tuple(theirs.shape)}")
print(f"max|diff|:    {(ours - theirs).abs().max().item():.3e}")
~~~

块内 `boxes` 的注释说明了 torchvision 的输入格式：每行是 (batch_idx, x1, y1, x2, y2)，所以传给自写函数时用 `boxes[0, 1:]` 去掉批索引。核对（补充）：此块单独运行缺少 `import torch`，且 `roi_align_single` 来自第 1 步；`1e-5` 是原文给出的参考结论，本次未运行验证。

### 4.3 第 3 步：加载预训练的 Mask R-CNN

原文只给代码、没有导语；块后说明：“46M 参数，91 个类别（COCO）。第一个类别（id 0）是背景；模型真正检测到的一切都从 id 1 开始。”

~~~python
# 本块中文说明：加载 torchvision 的 COCO 预训练 Mask R-CNN，并打印参数量与类别数。
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
model.eval()
print(f"params: {sum(p.numel() for p in model.parameters()):,}")
print(f"classes (including background): {len(model.roi_heads.box_predictor.cls_score.out_features * [0])}")
~~~

`46M` 与 `91` 都是原课参考数值，不是本机实测。核对（补充）：最后一行打印类别数时写的是 `len(...out_features * [0])`——把一个整数乘以 `[0]` 得到长度为该整数的列表再取长度，结果就等于 `out_features` 本身；写法绕了一圈但逻辑没错，本笔记逐字转录，不改代码。

### 4.4 第 4 步：运行推理

原文只给代码、没有导语；第一段代码用随机输入跑一次前向，打印四个输出张量的形状。

~~~python
# 本块中文说明：在无梯度模式下对随机输入运行预训练 Mask R-CNN，打印输出各张量的形状。
with torch.no_grad():
    x = torch.randn(3, 400, 600)
    predictions = model([x])
p = predictions[0]
print(f"boxes:  {tuple(p['boxes'].shape)}")
print(f"labels: {tuple(p['labels'].shape)}")
print(f"scores: {tuple(p['scores'].shape)}")
print(f"masks:  {tuple(p['masks'].shape)}")
~~~

掩码张量的形状是 `(N, 1, H, W)`。以 0.5 为阈值，就得到每个物体的二值掩码：

~~~python
# 本块中文说明：把浮点掩码按 0.5 阈值二值化，并去掉单通道维度。
binary_masks = (p['masks'] > 0.5).squeeze(1)  # (N, H, W) boolean
~~~

核对（补充）：`x` 是形状 (3, 400, 600) 的随机张量，只用来演示输入输出形状，不是真实图像，也不代表任何检测质量；块内注释 `(N, H, W) boolean` 已说明二值化后是布尔张量。具体数值与 `N` 的取值需实际运行核对。

### 4.5 第 5 步：替换检测头以适配自定义类别数

原文导语：“常见的微调配方：复用骨干网络、FPN 和 RPN，只替换两个分类头。”

~~~python
# 本块中文说明：构建自定义类别数的 Mask R-CNN：保留骨干、FPN、RPN，替换框头与掩码头。
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

def build_custom_maskrcnn(num_classes):
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    return model

custom = build_custom_maskrcnn(num_classes=5)
print(f"custom cls_score.out_features: {custom.roi_heads.box_predictor.cls_score.out_features}")
~~~

`num_classes` 必须把背景类算进去，所以有 4 个物体类别的数据集要用 `num_classes=5`。

代码要点（补充）：先用原框头的 `in_features` 读出输入特征维度，再新建 `FastRCNNPredictor`；掩码头同理，从 `mask_predictor.conv5_mask.in_channels` 读出输入通道数，隐藏层取 256，新建 `MaskRCNNPredictor`。块尾打印的分类输出维度应等于 `num_classes`（此处为 5），需实际运行核对。

### 4.6 第 6 步：冻结不需要训练的部分

原文导语：“在小数据集上，冻结骨干网络和 FPN。只有 RPN 的物体性＋回归以及两个头在学习。”

~~~python
# 本块中文说明：冻结骨干网络与 FPN 的全部参数，只留 RPN 和两个头可训练。
def freeze_backbone_and_fpn(model):
    # torchvision Mask R-CNN packs the FPN inside `model.backbone` (as
    # `model.backbone.fpn`), so iterating `model.backbone.parameters()` covers
    # both the ResNet feature layers and the FPN lateral/output convs.
    for p in model.backbone.parameters():
        p.requires_grad = False
    return model

custom = freeze_backbone_and_fpn(custom)
trainable = sum(p.numel() for p in custom.parameters() if p.requires_grad)
print(f"trainable after freeze: {trainable:,}")
~~~

在 500 张图像的数据集上，这就是收敛与过拟合之间的差别。

核对（补充）：代码注释说明 torchvision 的 Mask R-CNN 把 FPN 装在 `model.backbone` 里面（即 `model.backbone.fpn`），所以遍历 `model.backbone.parameters()` 会同时覆盖 ResNet 特征层和 FPN 的横向／输出卷积。变量 `custom` 来自第 5 步；“500 张图像上是收敛与过拟合的差别”是原文的经验说法（原课参考），不是本课实测结论；冻结后可训练参数量需实际运行核对。

## 五、把代码运行起来：补充入口与检查

原文代码块按顺序放在同一文件即可运行，但块与块之间的导入依赖需要补明白（见 0.4 与第三节）。下面有两个补充块：第一个补齐 `import torch` 入口并给出可手算的 RoIAlign 断言；第二个串起 torchvision 对照、替换头与冻结的核对入口，涉及预训练权重的部分标为“需实际运行核对”。**本篇不运行任何代码，以下数值以实际运行为准。**

~~~python
# 本块中文说明：补充导入、单文件 main 入口与可手算的 RoIAlign 断言（未执行）。
import torch
import torch.nn.functional as F

# 同一文件中先粘贴第 1 步的 roi_align_single；若要跑第 2～6 步，
# 再按顺序粘贴第 2～6 步代码，并保留第 3 步的 torchvision 导入。

def main():
    # 可手算预期：4×4 特征图 f(y, x) = 10y + x，
    # 框 (1.5, 1.5, 3.5, 3.5) 乘 spatial_scale=1 再减 0.5 得 (1, 1, 3, 3)，
    # output_size=2 时 bin_w = bin_h = 1，四个采样点为
    # (1.5, 1.5)、(2.5, 1.5)、(1.5, 2.5)、(2.5, 2.5)。
    # 双线性结果依次为 (11+12+21+22)/4 = 16.5、(12+13+22+23)/4 = 17.5、
    # (21+22+31+32)/4 = 26.5、(22+23+32+33)/4 = 27.5。
    feat = (torch.arange(4, dtype=torch.float32)[None, :]
            + 10 * torch.arange(4, dtype=torch.float32)[:, None]).unsqueeze(0)
    out = roi_align_single(feat, (1.5, 1.5, 3.5, 3.5), output_size=2, spatial_scale=1.0)
    assert tuple(out.shape) == (1, 2, 2)
    expected = torch.tensor([[[16.5, 17.5], [26.5, 27.5]]])
    assert torch.allclose(out, expected)

    # 可手算预期：10×10 特征图 g(y, x) = 100y + x，双线性采样对线性函数仍得该点线性值。
    # 框 (34.7, 51.3, 98.2, 142.9)、默认 stride 16、output_size=7 时，
    # 正中间采样点是 (x, y) = (3.653125, 5.56875)，值 = 100 × 5.56875 + 3.653125 = 560.528125；
    # 左上采样点是 (1.952232, 3.115179)，值 ≈ 100 × 3.115179 + 1.952232 ≈ 313.470089。
    grid = (torch.arange(10, dtype=torch.float32)[None, :]
            + 100 * torch.arange(10, dtype=torch.float32)[:, None]).unsqueeze(0)
    out7 = roi_align_single(grid, (34.7, 51.3, 98.2, 142.9), output_size=7)
    assert tuple(out7.shape) == (1, 7, 7)
    assert torch.allclose(out7[0, 3, 3], torch.tensor(560.528125), atol=1e-2)
    assert torch.allclose(out7[0, 0, 0], torch.tensor(313.470089), atol=1e-2)

if __name__ == "__main__":
    main()
~~~

~~~python
# 本块中文说明：补充 torchvision 对照、自定义头与冻结的核对入口（未执行，需实际运行核对）。
from torchvision.ops import roi_align
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

# 同一文件中先粘贴第 1 步的 roi_align_single，以及第 5、6 步的
# build_custom_maskrcnn 与 freeze_backbone_and_fpn。

def check_roi_align_shapes():
    feature = torch.randn(1, 16, 50, 50)
    boxes = torch.tensor([[0, 10, 20, 100, 90]], dtype=torch.float32)
    ours = roi_align_single(feature[0], boxes[0, 1:].tolist(), output_size=7, spatial_scale=1/4)
    theirs = roi_align(feature, boxes, output_size=(7, 7), spatial_scale=1/4,
                       sampling_ratio=1, aligned=True)[0]
    # 可手算预期：16 个通道、输出网格 7×7，两个结果的形状都应为 (16, 7, 7)。
    assert tuple(ours.shape) == (16, 7, 7)
    assert tuple(theirs.shape) == (16, 7, 7)
    # 需实际运行核对：原文称 sampling_ratio=1 且 aligned=True 时最大绝对差在 1e-5 以内。
    print(f"max|diff|: {(ours - theirs).abs().max().item():.3e}")

def check_custom_and_freeze():
    # 需实际运行核对（会联网下载 COCO 预训练权重）：原文打印的参数量 46M、类别数 91（原课参考）。
    custom = build_custom_maskrcnn(num_classes=5)
    # 可手算预期：num_classes=5 含 1 个背景类，分类输出维度应为 5。
    assert custom.roi_heads.box_predictor.cls_score.out_features == 5
    custom = freeze_backbone_and_fpn(custom)
    # 需实际运行核对：冻结后 backbone（含 FPN）所有权重 requires_grad 均为 False。
    assert all(not p.requires_grad for p in custom.backbone.parameters())
    # 需实际运行核对：可训练参数量由 print 输出，不能从本笔记推算。
    print(f"trainable after freeze: {sum(p.numel() for p in custom.parameters() if p.requires_grad):,}")
~~~

补充检查方法：先跑第一块的可手算断言，确认坐标换算、输出形状与双线性插值对齐了 0.3 的算例；再跑第二块打印 `max|diff|`，看自写实现与 torchvision 是否在原文所说的 `1e-5` 量级内一致（需实际运行核对）；替换头之后确认 `cls_score.out_features` 等于你传入的 `num_classes`，冻结之后确认 `backbone` 参数的 `requires_grad` 全为 False、可训练参数量明显小于总参数量（具体数值需实际运行核对）。预训练部分会联网下载权重，本次未运行、也未下载模型。

## 六、Use It：使用现成工具

torchvision 里 Mask R-CNN 的完整训练循环只有 40 行，而且在不同任务之间没有实质变化——换掉数据集就可以开跑。

~~~python
# 本块中文说明：torchvision Mask R-CNN 的单步训练函数（原文示例）。
def train_step(model, images, targets, optimizer):
    model.train()
    loss_dict = model(images, targets)
    losses = sum(loss for loss in loss_dict.values())
    optimizer.zero_grad()
    losses.backward()
    optimizer.step()
    return {k: v.item() for k, v in loss_dict.items()}
~~~

`targets` 列表里每张图对应一个字典，必须包含 `boxes`、`labels` 和 `masks`（`masks` 是形状为 `(num_instances, H, W)` 的二值张量）。训练时模型返回由五个损失组成的字典，评估时返回预测列表，具体返回哪种由 `model.training` 决定。

`pycocotools` 评估器同时给出框和掩码的 mAP@IoU=0.5:0.95；两个数字都需要看，才能知道瓶颈是在框头还是掩码头。

核对声明（补充）：此块只定义了 `train_step`，`model`、`images`、`targets`、`optimizer` 都是示例变量，原课没有在本块定义数据、 optimizer 或导入语句，运行前需自备（原文边界）；原文说完整训练循环“只有 40 行”，但本块只展示了单步函数，数据加载、优化器与评估循环并未展示。`pycocotools` 需要额外安装，评估还要求把预测与标注整理成 COCO 格式，原文未给这部分代码。

## 七、失败模式、原文边界与工程注意

1. 裁剪取整会系统性地伤害定位精度（原文）：RoIPool 把坐标四舍五入到整数的做法造成特征图与输入像素的错位，最多可达一个完整特征图像素，在 stride 32 时是灾难性的；原文给出的参考收益是 RoIAlign 在 COCO 上免费提高 3～4 个点 Mask AP。只要实现里出现取整（包括 `round`、`int` 或整除），就要警惕（补充）。
2. 自写 RoIAlign 的坐标约定容易写错（补充）：`spatial_scale`、减 `0.5` 的偏移、归一化到 [-1, 1] 的 `gx`／`gy` 与 `align_corners=False` 必须配套；原文第 2 步的对照只有在 `sampling_ratio=1` 且 `aligned=True` 时才在 `1e-5` 内一致（原课参考，本次未运行）。默认参数下 torchvision 会自适应采样，数值对不上不一定是你的实现错了。
3. 类别下标从 1 开始（原文）：`labels` 中 0 是背景，模型真正检测到的类别从 1 起；`num_classes` 必须包含背景，4 个物体类别对应 `num_classes=5`。把 COCO 的 91 类标签直接当成自定义类别、或忘了背景占一位，是最常见的形状不匹配来源（补充）。
4. 掩码输出已经是整图分辨率（原文）：`masks` 形状为 `(N, 1, H, W)`、取值在 [0, 1]，以 0.5 为阈值即可二值化；不要误以为它还是 28×28，也不要拿它当 logits 用（补充）。
5. 小数据集要冻结骨干与 FPN（原文）：只让 RPN 与两个头学习；原文说在 500 张图像的数据集上，这决定收敛还是过拟合（原课参考）。代码注释指出 torchvision 把 FPN 放在 `model.backbone.fpn` 里，所以遍历 `model.backbone.parameters()` 就能一起冻结；若你的 torchvision 版本结构不同，要按实际模块核对（补充）。
6. 训练与评估的返回结构不同（原文）：训练返回五个损失的字典，评估返回预测列表，由 `model.training` 决定。推理时必须先 `model.eval()` 并配合 `torch.no_grad()`；否则拿到的是损失而不是预测（补充）。
7. 同时报告框与掩码的 mAP（原文）：`pycocotools` 评估器为框和掩码都给出 mAP@IoU=0.5:0.95，缺一个就分不清瓶颈在框头还是掩码头。原文的 46M 参数、91 类、3～4 点 Mask AP、`1e-5` 一致性都是原课参考，本笔记未复现；此外原文 Train Step 示例依赖外部准备好的 `model`、`images`、`targets`、`optimizer`，不能单独运行（补充）。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单（两个文件）：

- `outputs/prompt-instance-vs-semantic-router.md`——一个提示词：问三个问题，在实例分割、语义分割、全景分割之间做出选择，并给出起步用的确切模型。
- `outputs/skill-mask-rcnn-head-swapper.md`——一个技能：给定新的 `num_classes`，生成替换任意 torchvision 检测模型检测头的 10 行代码。

本课可复用的中文检查模板（按本课要点整理，补充）：

~~~markdown
检查实例分割方案（Mask R-CNN）：
1. 任务判定：需要的是语义分割（每类一张掩码）、实例分割（每个物体一张掩码）还是全景分割？是否需要数个体、跨帧跟踪或逐物体测量？三个问题问清后再选模型。
2. 预训练起步：先用 torchvision 的 maskrcnn_resnet50_fpn_v2 默认权重跑通推理；确认输出是每图一个字典的列表，键为 boxes、labels、scores、masks；labels 从 1 起，masks 形状 (N, 1, H, W)、取值在 [0, 1]，以 0.5 为阈值二值化。
3. 采样正确性：自写 RoIAlign 与 torchvision.ops.roi_align 在随机框上对照并记录最大绝对差；确认 spatial_scale、−0.5 偏移、grid_sample 归一化坐标与 align_corners=False 配套；实现中不得退回 RoIPool 式的坐标取整。
4. 自定义类别：num_classes 含背景类；替换 box_predictor 与 mask_predictor 时保持输入特征通道数不变；小数据集上冻结 backbone（含 FPN），只训练 RPN 与两个头。
5. 数据与目标：targets 每张图一个字典，含 boxes、labels、masks（(num_instances, H, W) 二值张量）；检查标签从 1 起、背景没有被当成正类。
6. 训练与评估：训练前 model.train()，评估前 model.eval() 与 torch.no_grad()；训练返回 5 个损失组成的字典，评估返回预测列表；用 pycocotools 同时报告 box mAP 与 mask mAP@IoU=0.5:0.95，据此判断瓶颈在框头还是掩码头。
7. 记录与声明：所有参数量、AP、mAP、最大差值都要标明是原课参考还是实际运行结果；未运行的代码与断言不得写成实测结论。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 在 100 个随机框上，把你的 RoIAlign 与 `torchvision.ops.roi_align` 对照，报告最大绝对差。再运行 RoIPool（2017 年以前的行为），展示它在靠近边界的框上会产生约 1～2 个特征图像素的偏差。验收标准：给出 100 个随机框与所用随机种子；报告自写 RoIAlign 与 torchvision 的最大绝对差（原文第 2 步参考值为 `1e-5` 量级，需实际运行核对）；给出 RoIPool 在靠近边界框上的偏差数值与单位是特征图像素，并说明取整发生在哪一步（补充）。
2. **（Medium）** 在一个 50 张图像的自定义数据集上微调 `maskrcnn_resnet50_fpn_v2`（任意两个类别：气球、鱼、路面坑洞、标志等）。冻结骨干网络，训练 20 个 epoch，报告 mask AP@0.5。验收标准：写清数据集来源、两个类别的划分与训练／验证划分；确认冻结后 backbone 参数 `requires_grad` 全为 False；记录 `num_classes=3`（两个物体类＋背景）；报告训练结束时实际运行得到的 mask AP@0.5，并注明不是原课参考数（补充）。
3. **（Hard）** 把 Mask R-CNN 的掩码头换成一个在 56×56 而不是 28×28 上预测的版本。测量修改前后的 mAP@IoU=0.75，并解释收益（或没有收益）为什么符合预期的“边界精度／内存开销”权衡。验收标准：给出 56×56 掩码头的实现与上采样到原图尺寸的连贯流程；报告修改前后同数据划分、同评估设置下的 mAP@IoU=0.75，数值需实际运行核对；讨论掩码头计算量、显存占用与边界精度之间的权衡，并给出结论（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| Mask R-CNN | “检测加掩码” | Faster R-CNN ＋ 一个小 FCN 头，为每个候选框的每个类别预测一张 28×28 掩码 |
| FPN（特征金字塔网络） | “特征金字塔” | 自顶向下＋横向连接，让每个步长层级都得到 C 通道的语义丰富特征 |
| RPN（区域候选网络） | “区域提议器” | 一个小卷积头，每张图产生约 1000 个有物体／无物体候选框 |
| RoIAlign | “不取整的裁剪” | 从任意浮点坐标的框中双线性采样出固定大小的特征网格 |
| RoIPool | “2017 年以前的裁剪” | 用途与 RoIAlign 相同，但会把框坐标取整；已过时 |
| Mask AP（掩码 AP） | “实例 mAP” | 用掩码 IoU 而不是框 IoU 计算的 AP；COCO 实例分割指标 |
| Binary mask head（二值掩码头） | “逐类掩码” | 为每个候选框的每个类别预测一张二值掩码；只保留预测类别对应的通道 |
| Background class（背景类） | “类别 0” | 兜底的“无物体”类；真实类别的下标从 1 开始 |

完成检查：

- 能画出或复述 2.1 的架构图，并说出骨干、FPN、RPN、RoIAlign、框头、掩码头、NMS 各自做什么。
- 能手算 0.3 节的坐标换算与 7 个 bin 中心，并能说出输出的形状是 C×7×7。
- 能解释 RoIPool 的取整为什么在 stride 32 时代价很大，以及 RoIAlign 用双线性采样具体避免了什么。
- 能说出五个损失各训练哪个部件，解释掩码头为什么按类别出通道、推理时只保留预测类别的通道。
- 能正确读出 torchvision 输出的四个键、形状与取值，知道 `labels` 从 1 开始、`masks` 以 0.5 为阈值。
- 能写出替换两个检测头与冻结 backbone／FPN 的代码，并说清 `num_classes` 为什么要包含背景。
- 能说明训练与评估返回结构为何不同（由 `model.training` 决定），以及为什么框 mAP 与掩码 mAP 要一起看。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为新笔记，按新标准从头撰写。原文内容全译情况：Learning Objectives 4 条、The Problem 3 段、The Concept 6 个小节（2.1–2.6）、Build It 6 步（7 个 python 块）、Use It 3 段＋1 个代码块、Ship It 2 个产出、Exercises 3 题、Key Terms 8 个术语、Further Reading 4 条。译入并重画 mermaid 图 1 张（Mask R-CNN 整体架构，按本库规范改为三色 classDef）；原文 1 个 math 块（五项损失之和）转为 $$ 并配公式解读；原文没有行内公式；原文 2 个无语言围栏（RoIPool／RoIAlign ASCII 示意、输出字典示意）转为 ~~~text 并翻译英文标注；原文 1 处 figure 引用（cv3-roialign-sampling）按原位置保留提及、未收录原图。原文第 2 步块缺 `import torch`、各块依赖前序块定义的函数与变量，已在第三节说明缺口并在第五节补充单文件入口与导入。勘误说明：原文 2.2 节 ASCII 把取整写成“round -> (34, 51, 98, 142)”，按四舍五入应为 (35, 51, 98, 143)，这里的示例结果实际是向下取整；该处影响的是示意数字而非“取整造成错位”的结论，本笔记按原文译出并在 0.3 节与本记录注明。另有 4.3 节打印类别数的表达式 `len(...out_features * [0])` 写法绕圈但结果等价于读取 `out_features`，逐字转录、未改逻辑。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

静态检查结果（2026-12-29，临时脚本 p4check_08.py 与 p4check_08_math.py 存于 `C:\Users\FTS5S40\AppData\Local\Temp\opencode`）：

- 正文 python 代码块共 10 个（原文逐字转录 8 个＋第五节补充 2 个），全部通过 `ast.parse` 静态语法检查（10/10）。
- 原文 8 个 python 块与笔记中对应的 8 个块去掉首行中文说明后逐字一致（原块行数依次为 25、11、7、8、1、14、11、8）。
- 围栏外未发现半角直引号与直角引号。
- 标题结构：零～十一全部在位；0.1–0.5、2.1–2.6、4.1–4.6 编号连续；mermaid 图 1 张含三色 classDef、无虚线边；$$ 公式 1 处并配公式解读。
- 0.3 节与第五节的手算数字另用算术脚本复核一致（坐标换算、bin 宽高、7 个采样中心、两处线性插值值、2×2 双线性四点值）；本次未运行任何原文或补充 Python 代码，未下载模型。

原文 Further Reading 部分的中译：

- [Mask R-CNN (He et al., 2017)](https://arxiv.org/abs/1703.06870)——原论文；第 3 节讲 RoIAlign，是最关键的阅读内容。
- [FPN: Feature Pyramid Networks (Lin et al., 2017)](https://arxiv.org/abs/1612.03144)——FPN 论文；每个现代检测器都在用它。
- [torchvision Mask R-CNN tutorial](https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html)——微调循环的参考实现。
- [Detectron2 model zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md)——几乎每一种检测和分割变体都有训练好权重的生产级实现。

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
