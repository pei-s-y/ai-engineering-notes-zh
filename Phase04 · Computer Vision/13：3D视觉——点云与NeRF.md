# 13：3D视觉——点云与NeRF

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/13-3d-vision-nerf) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/13-3d-vision-nerf/docs/en.md)。原题：3D Vision — Point Clouds & NeRFs。原文一句话导语：“3D 视觉有两种口味：点云是传感器的原始输出，NeRF 是学出来的体渲染场；两者回答的都是‘空间里什么东西在哪里’。”原文元信息：类型 Learn + Build；语言 Python；前置本阶段第 03 课（CNN）、第一阶段第 12 课（张量运算）；时长约 45 分钟。

## 零、初学者先读：当输入不再是“网格”，网络怎么办

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要先有本阶段[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)的 CNN 基础（卷积、BatchNorm、池化）与第一阶段第 12 课（张量运算）的形状操作直觉。

### 0.1 先理解这一课在做什么

到目前为止，本阶段的网络吃的都是“网格数据”：图像是排得整整齐齐的像素阵列。本课转向两种不是网格的 3D 输入：点云（point cloud）是传感器白给的一堆 (x, y, z)，没有顺序、没有连通性、点数还不固定；NeRF 则反过来——不是从数据里提特征，而是让一个 MLP 本身“成为场景”，你问它空间某点、某视角下的密度和颜色，它直接回答。本课先讲清楚点云让神经网络为难的三个词（无序、无网格、N 可变），再拆 PointNet 的解法；然后把 NeRF 的一次前向完整走一遍：光线投射、位置编码、体渲染；Build It 用 PyTorch 实现 PointNet 分类器、位置编码、TinyNeRF 和单光线体渲染四段代码。

### 0.2 本课术语先翻成白话

- 点云（point cloud）＝一堆没有顺序的 3D 点，每个点可选地带颜色等附加特征
- 置换不变性（permutation invariance）＝把点打乱后，网络输出不变
- 对称函数（symmetric function）＝对输入顺序不敏感的聚合方式，比如取最大值
- 共享 MLP（shared MLP）＝同一个 MLP 独立地跑在每个点上，实现成 1×1 卷积
- 神经辐射场（NeRF，neural radiance field）＝“网络即场景”：输入位置＋视角，输出密度＋颜色
- 光线投射（ray casting）＝从相机经某个像素发一条线，沿线采样、逐点查询网络
- 位置编码（positional encoding）＝把坐标展开成多频率的 sin/cos，治 MLP 的“低频偏置”
- 体渲染（volumetric rendering）＝把沿光线采到的颜色按“透射率 × 不透明度”加权求和成一个像素
- 透射率（transmittance）＝光穿过前面那些点之后还剩多少
- 不透明度（opacity）＝ 1 − exp(−σ·δ)，一个点挡光的比例
- Instant-NGP＝用多分辨率哈希网格代替 NeRF 的坐标 MLP，训练从小时级变秒级
- 3D 高斯泼溅（3D Gaussian splatting）＝场景＝数百万个 3D 高斯的集合；当前生产默认
- 带符号距离场（SDF，signed distance field）＝返回到最近表面的带符号距离；另一种隐式表示
- 带位姿图像（posed images）＝附带相机位置与朝向的照片，NeRF 训练的原料

### 0.3 用小数字走一遍

~~~text
算例 A：max 是对称函数（置换不变的最小例子）。
  3 个点各带 1 维特征：0.2、0.7、0.4
  假设“共享 MLP”是最简单的线性层 f(x) ＝ 2x ＋ 1：
    f(0.2) ＝ 1.4    f(0.7) ＝ 2.4    f(0.4) ＝ 1.8
  max 池化 → 2.4
  把点序打成 (0.4, 0.7, 0.2) 再算一遍：f 值仍是 {1.8, 2.4, 1.4}，max 仍是 2.4
  ——顺序信息在 max 里消失；且无论点云有 3 个点还是 3 万个点，max 之后都是 1 个数，
  这也顺带解决“N 可变”：聚合结果是固定长度的向量

算例 B：位置编码 γ(p)，取 L＝2、p＝0.5。
  频率是 2⁰·π ＝ π 和 2¹·π ＝ 2π：
    sin(π × 0.5) ＝ sin(π/2) ＝ 1      cos(π × 0.5) ＝ 0
    sin(2π × 0.5) ＝ sin(π) ＝ 0        cos(2π × 0.5) ＝ −1
  γ(0.5) ＝ (1, 0, 0, −1) —— 一个数被拆成 2×L＝4 个数，不同频率给出不同的“指纹”
  每个坐标 2L 个数：L＝10 时每坐标 20 个，3 个坐标共 60 个（对应代码输出 (5, 60)）

算例 C：体渲染，一条光线只取 2 个采样点。
  t_vals ＝ [2, 4]，σ ＝ [1, 1]，rgb ＝ [(1,0,0), (0,1,0)]
  δ ＝ [2, 1e10]（最后一点之后没有下一点，取“无穷远”）
  α₁ ＝ 1 − e^(−2) ≈ 0.8647        α₂ ＝ 1 − e^(−1e10) ≈ 1
  T₁ ＝ 1（前面没有点挡光）        T₂ ＝ 1 − α₁ ≈ 0.1353
  权重 w ＝ [α₁T₁, α₂T₂] ≈ [0.8647, 0.1353]，加起来 ≈ 1
  渲染色 ＝ 0.8647×(1,0,0) ＋ 0.1353×(0,1,0) ≈ (0.865, 0.135, 0)
  深度 ＝ 0.8647×2 ＋ 0.1353×4 ≈ 2.27（更靠近不透明的第一个采样点）

算例 D：正文第 1 步 PointNet 的参数量（逐层手算，含偏置与 BN 仿射参数）。
  mlp1：Conv1d(3,64,1) 64×3×1＋64＝256；BN 128；Conv1d(64,64,1) 4096＋64＝4160；BN 128
  mlp2：Conv1d(64,128,1) 8192＋128＝8320；BN 256；Conv1d(128,1024,1) 131072＋1024＝132096；BN 2048
  head：Linear(1024,512) 524288＋512＝524800；BN 1024；
        Linear(512,256) 131072＋256＝131328；BN 512；Linear(256,10) 2560＋10＝2570
  合计 ＝ 807626 ≈ 80.8 万
  与原文“约 160 万参数”不一致（原文未说明口径），需实际运行核对（见 4.1 与十一节）
~~~

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按原课 Build It 顺序读四段：`PointNet` 类（第 1 步，输入形状 (N, 3, num_points)——通道在前、点数在最后，Conv1d 沿最后一维逐点处理）→ `positional_encoding` 函数（第 2 步，把 (…, D) 变成 (…, D·2·L)）→ `TinyNeRF` 类（第 3 步，把前两者拼起来：位置编码后过 4 层 trunk，分出密度头与颜色头）→ `volumetric_render` 函数（第 4 步，一条光线 64 个采样点合成一个 RGB 像素加一个深度）。核心数据结构：点云张量的维序 (N, 3, P)，与图像的 (N, C, H, W) 同理——把每个点当“一个像素”；`t_vals` 是沿光线的采样距离一维张量。原文缺口：第 2～4 步用到 `torch`、`nn` 与第 2 步的 `positional_encoding`，但 import 只出现在第 1 步；单独粘贴会 NameError，第五节给一个单文件入口统一补齐。

### 0.5 理解检查（含参考答案）

**问题1：** 点云让神经网络为难的三个词是什么？PointNet 用一个什么点子同时解决？

**参考答案：** 无序、无网格、N 可变。PointNet 的点子是：对每个点套同一个共享 MLP，再用对称函数（max 池化）聚合——顺序信息在 max 里消失，点数在聚合后变成固定长度向量（0.3 算例 A 的数字版）。

**问题2：** NeRF 的“真值”是什么？为什么说场景存在权重里？

**参考答案：** 只有带位姿的照片，没有 3D 真值、没有显式几何。损失比较的是“渲染像素 vs 照片像素”，反向传播穿过渲染步骤去更新 MLP——所以“场景”就是 MLP 的权重（原文）。

**问题3：** 沿一条光线有两个采样点，如果前面那个点完全不透明（α₁→1），最终像素由谁决定？

**参考答案：** 由第一个点决定：透射率 T₂＝1−α₁→0，第二点权重→0，渲染色≈c₁、深度≈t₁。0.3 算例 C 就是它的数值版（α₁≈0.86，第一点拿走约 86% 的话语权）。

能答上这三问，再看下面的公式与代码就顺了。

---

## 一、这一课解决什么问题？

相机产出的是 2D 图像。LIDAR 产出一组没有顺序的 3D 点。运动恢复结构（structure-from-motion）管线产出一小撮稀疏的 3D 关键点。NeRF 从少数几张带位姿的照片重建出整个 3D 场景。这些都是“视觉”，但没有一个长得像 CNN 想要的稠密张量。

3D 视觉重要，是因为几乎每一个高价值的机器人任务都在 3D 里运行：抓取、避障、导航、AR 遮挡、3D 内容采集。只懂 2D 图像的视觉工程师，会被锁在这个领域增长最快的那几块之外（AR/VR 内容、机器人、自动驾驶技术栈、面向房地产或施工的 NeRF 3D 重建）。

两种表示各自因不同原因占据主导。点云是传感器免费给你的东西。NeRF 及其后继者（3D Gaussian splatting、神经 SDF）是你让神经网络去学一个场景时得到的东西。

原课学习目标（Learning Objectives）的翻译：

- 区分显式（点云、网格、体素）与隐式（带符号距离场、NeRF）3D 表示，并知道各在什么时候使用。
- 理解 PointNet 的对称函数技巧——正是它让神经网络对一组无序的点置换不变。
- 走通 NeRF 的一次前向：光线投射、体渲染、位置编码、MLP 的密度＋颜色头。
- 用 `nerfstudio` 或 `instant-ngp` 从一小组带位姿的图像做 3D 重建。

## 二、核心概念与推导

### 2.1 点云

点云是 $\mathbb{R}^3$ 中 $N$ 个点组成的无序集合，每个点可选地带特征（颜色、强度、法向量）。

~~~text
cloud = [
  (x1, y1, z1, r1, g1, b1),
  (x2, y2, z2, r2, g2, b2),
  ...
  (xN, yN, zN, rN, gN, bN),
]
~~~

没有网格，没有连通性。两个性质让神经网络很难处理它：

- **置换不变性（Permutation invariance）**——输出不能依赖于点的顺序。
- **N 可变（Variable N）**——同一个模型必须能处理大小不同的点云。

PointNet（Qi et al., 2017）用一个想法同时解决了两者：对每个点套同一个共享 MLP，再用一个对称函数（最大池化）聚合。结果是一个不依赖于顺序的固定长度向量。

$$f(P) = \max_{p \in P} \mathop{\mathrm{MLP}}(p)$$

公式解读：$P$ 是整个点云（一个点的集合），右边对集合里每个点 $p$ 单独套同一个 MLP，再对所得向量逐维取最大。max 只关心“所有点里最大的那个”，不关心点以什么顺序排列——所以结果既与顺序无关，又与点数无关，是一个固定长度的向量。2.1 列出的两个难点（置换不变性、N 可变）就这样被一行公式同时解决（数字版见 0.3 算例 A）。

这就是 PointNet 的全部核心。更深的变体（PointNet++、Point Transformer）加入了层级采样与局部聚合，但对称函数这一招没有变。

### 2.2 PointNet 架构

原文用一张图把这条流水线画出来：

```mermaid
flowchart LR
    PTS["N 个点<br/>(x, y, z)"] --> MLP1["共享 MLP<br/>(64, 64)"]
    MLP1 --> MLP2["共享 MLP<br/>(64, 128, 1024)"]
    MLP2 --> MAX["最大池化<br/>（对称函数）"]
    MAX --> FEAT["全局特征<br/>(1024,)"]
    FEAT --> FC["MLP 分类器"]
    FC --> CLS["类别 logits"]

    classDef ioFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef layerFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class PTS,FEAT ioFill
    class MLP1,MLP2,FC layerFill
    class MAX,CLS outFill
```

（对应原文 mermaid 图翻译重画：蓝色＝输入点与聚合出的全局特征，黄色＝共享 MLP 与分类器层，绿色＝对称的最大池化与最终 logits；原文只对个别节点用 style 着色，本图按三色规范重新分配，节点与连线关系未变。）读图一句：N 个无序的点先逐个过同一个共享 MLP（升到 1024 维），再用对顺序不敏感的最大池化压成一个 1024 维全局特征——顺序与点数信息在这一步消失——最后由 MLP 分类器输出类别 logits。

“共享 MLP”的意思是同一个 MLP 在每个点上独立地运行。为了效率，它被实现为沿点维度上的 1×1 卷积。

### 2.3 神经辐射场（NeRF）

NeRF（Mildenhall et al., 2020）接下的问题是“我们能从 N 张照片重建一个 3D 场景吗”，给出的回答是一个“本身就是场景”的神经网络。网络把 `(x, y, z, viewing_direction)` 映射到 `(density, colour)`。渲染一个新视角，就是在这个网络上做一圈光线投射循环。

~~~text
NeRF MLP：(x, y, z, theta, phi) -> (sigma, r, g, b)

渲染新视图的一个像素 (u, v)：
  1. 从相机发出一条穿过像素 (u, v) 的光线
  2. 沿光线在距离 t_1, t_2, ..., t_N 处采样
  3. 在每个采样点查询 MLP
  4. 以 (1 - exp(-sigma * dt)) 为权重合成颜色
  5. 加起来就是该像素的渲染颜色
~~~

损失函数把渲染出的像素与训练照片里的真实像素作比较。对渲染步骤做反向传播来更新 MLP。没有 3D 真值、没有显式几何——场景就存在 MLP 的权重里。

### 2.4 NeRF 中的位置编码

直接吃 `(x, y, z)` 的普通 MLP 无法表达高频细节，因为 MLP 在频谱上偏向低频。NeRF 的修法是在进 MLP 之前，把每个坐标编码成一个傅里叶特征向量：

$$\gamma(p) = \left(\sin(2^0 \pi p), \cos(2^0 \pi p), \sin(2^1 \pi p), \cos(2^1 \pi p), \ldots\right)$$

公式解读：$p$ 是一个坐标分量（比如 x 的值）；对每个频率级别，用 2 的幂次乘 π 得到频率（2⁰·π、2¹·π、……），对每个频率取一对 sin 与 cos 拼进向量。频率逐级翻倍，最高到 $L=10$ 个级别（即到 2⁹·π）——低频项负责大尺度结构，高频项负责细节。一个标量坐标被展开成 2L 个数（L＝2 时 γ(0.5)＝(1, 0, 0, −1)，见 0.3 算例 B），MLP 因此能区分“相邻但不同”的位置，不再只能学出低频的糊。

最多到 $L=10$ 个频率级别。这与 transformer 用于位置的技巧相同，也再次出现在扩散模型的时间条件化（本阶段[第10课](<10：图像生成——扩散模型.md>)）里。没有它，NeRF 看起来是模糊的。

### 2.5 体渲染

$$\begin{aligned}
C(r) &= \sum_i T_i \left(1 - \exp(-\sigma_i \delta_i)\right) c_i \\[4pt]
T_i &= \exp\left(-\sum_{j<i} \sigma_j \delta_j\right) \\
\delta_i &= t_{i+1} - t_i
\end{aligned}$$

公式解读：$r$ 是一条从相机出发的光线，$i$ 是沿它采样的第 $i$ 个点。$\delta_i$ 是相邻采样点的间距；$\sigma_i$ 是该点的密度（越大越挡光）；$1-\exp(-\sigma_i\delta_i)$ 是该点的不透明度；$T_i$ 是透射率——光穿过前面所有点后剩下的比例，等于前面每点存活率 $\exp(-\sigma_j\delta_j)$ 的连乘。$C(r)$ 把每个采样点的颜色 $c_i$ 按“不透明度 × 透射率”加权求和，就是这一像素的渲染颜色：越靠前、越致密的点话语权越大（数字版见 0.3 算例 C）。

`T_i` 是透射率（transmittance）——有多少光能“存活”到第 $i$ 个点。`(1 - exp(-sigma_i * delta_i))` 是第 $i$ 个点处的不透明度。`c_i` 是颜色。最终像素是沿光线的一个加权和。

### 2.6 取代 NeRF 的是什么

纯 NeRF 训练慢（小时级）、渲染也慢（每张图数秒）。此后的谱系：

- **Instant-NGP**（2022）——哈希网格编码取代 MLP 的位置输入；数秒内完成训练。
- **Mip-NeRF 360**——处理无界场景与抗锯齿。
- **3D Gaussian Splatting**（2023）——用数百万个 3D 高斯取代体渲染场；分钟级训练、实时渲染。当前的生产默认选择。

到 2026 年，几乎所有真实的 NeRF 产品实际上都是 3D Gaussian splatting。心智模型仍然是 NeRF。

### 2.7 数据集与基准

- **ShapeNet**——把 3D CAD 模型当作点云做分类与分割。
- **ScanNet**——真实室内扫描，用于分割。
- **KITTI**——自动驾驶的室外 LIDAR 点云。
- **NeRF Synthetic** / **Blended MVS**——视角合成用的带位姿图像数据集。
- **Mip-NeRF 360** 数据集——无界真实场景。

原文此处配有名为 nerf-rays 的插图（本笔记未收录原图）。

## 三、操作前准备

前置知识：本阶段[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)（CNN：卷积、BatchNorm、池化、分类头）与第一阶段第 12 课（张量运算：形状变换、broadcast、逐元素函数——`unsqueeze`、`cumprod` 这类操作的基础）。

运行环境：Windows 或 WSL 均可；Python 3.10 及以上（补充建议，原文未指定版本），自备装有 PyTorch 的虚拟环境。原文 Build It 用到的第三方库由 import 可见：`torch` 与 `torch.nn`（第 1 步导入）。

~~~bash
python -m pip install torch
~~~

可选（第六节 Use It 提到，本课 Build It 不需要）：

~~~bash
python -m pip install nerfstudio pytorch3d open3d
~~~

下文安装命令只供你按需执行，本次没有替你安装或下载任何模型、权重或数据集。

原文缺的导入声明（供第五节呼应）：第 2～4 步代码块使用 `torch` 与 `nn`，却只在第 1 步导入；第 3 步还依赖第 2 步定义的 `positional_encoding`。把四段代码按原文顺序放进同一个文件时没有问题，单独粘贴第 2～4 步会报 NameError。第五节补充一个单文件入口统一导入。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 4 步：PointNet 分类器 → 位置编码 → Tiny NeRF MLP → 沿一条光线的体渲染。以下代码逐字转录（每块首行仅加中文说明）。

### 4.1 第 1 步：PointNet 分类器

~~~python
# 本块中文说明：PointNet 分类器：共享 MLP 逐点处理，max 池化后接分类头。
import torch
import torch.nn as nn

class PointNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1),    nn.BatchNorm1d(64),   nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, 1),   nn.BatchNorm1d(64),   nn.ReLU(inplace=True),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 128, 1),  nn.BatchNorm1d(128),  nn.ReLU(inplace=True),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512),   nn.BatchNorm1d(512),  nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256),  nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: (N, 3, num_points) — transposed for Conv1d
        x = self.mlp1(x)
        x = self.mlp2(x)
        x = torch.max(x, dim=-1)[0]       # (N, 1024)
        return self.head(x)

pts = torch.randn(4, 3, 1024)
net = PointNet(num_classes=10)
print(f"output: {net(pts).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
~~~

原文收尾：“约 160 万参数。每个点云 1,024 个点。”

补充核对：输入按 `(N, 3, num_points)` 转置摆放，Conv1d 的核长为 1，等价于对每个点独立做线性变换（2.2 说的“1×1 卷积”）；`torch.max(x, dim=-1)[0]` 沿点维取最大，把 `(N, 1024, P)` 压成 `(N, 1024)`——置换不变性就藏在这一行。参数量按层手算为 807,626（约 80.8 万，含偏置与 BN 仿射参数，逐层清单见 0.3 算例 D），与原文“约 160 万”不一致（原文未说明口径），原文数值按原课参考标注，需实际运行核对；示例输出形状应为 `(4, 10)`（可手算预期，见第五节断言），打印的具体数值需实际运行核对。

### 4.2 第 2 步：位置编码

~~~python
# 本块中文说明：NeRF 位置编码：把每个坐标展开成多频率 sin/cos 特征。
def positional_encoding(x, L=10):
    """
    x: (..., D) -> (..., D * 2 * L)
    """
    freqs = 2.0 ** torch.arange(L, dtype=x.dtype, device=x.device)
    args = x.unsqueeze(-1) * freqs * 3.141592653589793
    sinc = torch.cat([args.sin(), args.cos()], dim=-1)
    return sinc.reshape(*x.shape[:-1], -1)

x = torch.randn(5, 3)
y = positional_encoding(x, L=10)
print(f"input:  {x.shape}")
print(f"encoded: {y.shape}     # (5, 60)")
~~~

原文收尾：“乘以 `2^l * pi` 就得到逐级升高的频率。”

补充核对：`freqs` 是 2⁰ 到 2⁹ 共 L＝10 个频率；每个坐标产出 2L＝20 个数（每频率一对 sin/cos），3 个坐标共 60 个，所以 `(5, 3)` 进、`(5, 60)` 出——与代码注释一致（可手算预期，见第五节断言）。每个坐标内部的排列是“先全部 sin、再全部 cos”（`cat` 沿最后一维），L＝2、p＝0.5 时 γ(p)＝(1, 0, 0, −1)（0.3 算例 B 的手算版）。

### 4.3 第 3 步：Tiny NeRF MLP

~~~python
# 本块中文说明：TinyNeRF：位置编码后过 trunk，分出密度头与颜色头。
class TinyNeRF(nn.Module):
    def __init__(self, L_pos=10, L_dir=4, hidden=128):
        super().__init__()
        self.L_pos = L_pos
        self.L_dir = L_dir
        pos_dim = 3 * 2 * L_pos
        dir_dim = 3 * 2 * L_dir
        self.trunk = nn.Sequential(
            nn.Linear(pos_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
        )
        self.sigma = nn.Linear(hidden, 1)
        self.color = nn.Sequential(
            nn.Linear(hidden + dir_dim, hidden // 2), nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 3), nn.Sigmoid(),
        )

    def forward(self, x, d):
        x_enc = positional_encoding(x, self.L_pos)
        d_enc = positional_encoding(d, self.L_dir)
        h = self.trunk(x_enc)
        sigma = torch.relu(self.sigma(h)).squeeze(-1)
        rgb = self.color(torch.cat([h, d_enc], dim=-1))
        return sigma, rgb

nerf = TinyNeRF()
x = torch.randn(128, 3)
d = torch.randn(128, 3)
s, c = nerf(x, d)
print(f"sigma: {s.shape}   rgb: {c.shape}")
~~~

原文收尾：“与原版 NeRF（两条深度 8 的 MLP 主干）相比很小。足以演示这套架构。”

补充核对：位置用 L_pos＝10（每坐标 20 维、共 60 维），方向用 L_dir＝4（每坐标 8 维、共 24 维）；密度头是 `Linear(128, 1)` 加 ReLU（密度非负），颜色头吃 `cat([h, d_enc])`（128＋24＝152 维）过 `Linear(152, 64)` 与 `Linear(64, 3)` 加 Sigmoid（颜色落在 0～1）——密度只看位置、颜色再看视角，对应 2.3 的输入约定。示例输入 `(128, 3)` 时输出形状应为 sigma `(128,)`、rgb `(128, 3)`（可手算预期，见第五节断言），具体数值需实际运行核对。本块依赖第 2 步的 `positional_encoding` 与第 1 步的导入（原文缺口，见第三节）。

### 4.4 第 4 步：沿一条光线做体渲染

~~~python
# 本块中文说明：体渲染：把沿光线采样的密度与颜色合成一个像素与深度。
def volumetric_render(sigma, rgb, t_vals):
    """
    sigma: (..., N_samples)
    rgb:   (..., N_samples, 3)
    t_vals: (N_samples,) distances along the ray
    """
    delta = torch.cat([t_vals[1:] - t_vals[:-1], torch.full_like(t_vals[:1], 1e10)])
    alpha = 1.0 - torch.exp(-sigma * delta)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], dim=-1), dim=-1)[..., :-1]
    weights = alpha * trans
    rendered = (weights.unsqueeze(-1) * rgb).sum(dim=-2)
    depth = (weights * t_vals).sum(dim=-1)
    return rendered, depth, weights


N = 64
t_vals = torch.linspace(2.0, 6.0, N)
sigma = torch.rand(N) * 0.5
rgb = torch.rand(N, 3)
rendered, depth, weights = volumetric_render(sigma, rgb, t_vals)
print(f"rendered colour: {rendered.tolist()}")
print(f"depth:           {depth.item():.2f}")
~~~

原文收尾：“一条光线、64 个采样点，合成一个单独的 RGB 像素和一个深度。”

补充核对：这一函数就是 2.5 公式的直译——`alpha` 是不透明度，`trans` 是透射率（前面各点存活率的连乘，开头拼一个 1 让 cumprod 从 T₁＝1 起步），`weights`＝α·T，加权和给出像素色与深度。两个数值细节（补充解读）：最后一段 δ 取 1e10，表示最后一格之后“无穷远”、α≈1；`1.0 - alpha + 1e-10` 里的 1e-10 防止 cumprod 数值下溢。示例用随机 σ 与颜色，打印的渲染色与深度是随机数，需实际运行核对；确定性手算版见 0.3 算例 C 与第五节断言。

## 五、把代码运行起来：补充入口与检查

原文四段代码放在同一文件里按顺序执行即可跑通；单独粘贴第 2～4 步时缺 `import torch` 与 `import torch.nn as nn`（第 1 步已有），第 3 步还依赖第 2 步的 `positional_encoding`。下面给出补充的最小单文件入口：第 1～4 步的原文定义原样集中在这里（只去掉各步尾部的随机演示行，演示行已在第四节逐字保留），再在 `if __name__ == "__main__":` 里加断言。本篇不运行任何代码，所有断言均未执行，数值以实际运行为准。

~~~python
# 本块中文说明：补充的最小单文件入口：把第 1～4 步串起来并给出可手算断言（未执行）。
import torch
import torch.nn as nn


# ── 第 1 步：PointNet 分类器（原文代码）──
class PointNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1),    nn.BatchNorm1d(64),   nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, 1),   nn.BatchNorm1d(64),   nn.ReLU(inplace=True),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 128, 1),  nn.BatchNorm1d(128),  nn.ReLU(inplace=True),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512),   nn.BatchNorm1d(512),  nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256),  nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: (N, 3, num_points) — transposed for Conv1d
        x = self.mlp1(x)
        x = self.mlp2(x)
        x = torch.max(x, dim=-1)[0]       # (N, 1024)
        return self.head(x)


# ── 第 2 步：位置编码（原文代码）──
def positional_encoding(x, L=10):
    """
    x: (..., D) -> (..., D * 2 * L)
    """
    freqs = 2.0 ** torch.arange(L, dtype=x.dtype, device=x.device)
    args = x.unsqueeze(-1) * freqs * 3.141592653589793
    sinc = torch.cat([args.sin(), args.cos()], dim=-1)
    return sinc.reshape(*x.shape[:-1], -1)


# ── 第 3 步：Tiny NeRF MLP（原文代码）──
class TinyNeRF(nn.Module):
    def __init__(self, L_pos=10, L_dir=4, hidden=128):
        super().__init__()
        self.L_pos = L_pos
        self.L_dir = L_dir
        pos_dim = 3 * 2 * L_pos
        dir_dim = 3 * 2 * L_dir
        self.trunk = nn.Sequential(
            nn.Linear(pos_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),  nn.ReLU(inplace=True),
        )
        self.sigma = nn.Linear(hidden, 1)
        self.color = nn.Sequential(
            nn.Linear(hidden + dir_dim, hidden // 2), nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 3), nn.Sigmoid(),
        )

    def forward(self, x, d):
        x_enc = positional_encoding(x, self.L_pos)
        d_enc = positional_encoding(d, self.L_dir)
        h = self.trunk(x_enc)
        sigma = torch.relu(self.sigma(h)).squeeze(-1)
        rgb = self.color(torch.cat([h, d_enc], dim=-1))
        return sigma, rgb


# ── 第 4 步：沿一条光线做体渲染（原文代码）──
def volumetric_render(sigma, rgb, t_vals):
    """
    sigma: (..., N_samples)
    rgb:   (..., N_samples, 3)
    t_vals: (N_samples,) distances along the ray
    """
    delta = torch.cat([t_vals[1:] - t_vals[:-1], torch.full_like(t_vals[:1], 1e10)])
    alpha = 1.0 - torch.exp(-sigma * delta)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], dim=-1), dim=-1)[..., :-1]
    weights = alpha * trans
    rendered = (weights.unsqueeze(-1) * rgb).sum(dim=-2)
    depth = (weights * t_vals).sum(dim=-1)
    return rendered, depth, weights


if __name__ == "__main__":
    # 可手算预期：输入 (4, 3, 1024)、num_classes=10 → 输出 logits 形状 (4, 10)。
    pts = torch.randn(4, 3, 1024)
    net = PointNet(num_classes=10)
    net.eval()
    with torch.no_grad():
        out1 = net(pts)
        # 可手算预期（结构性论证，对照 0.3 算例 A）：eval 模式下共享 MLP 逐点独立、
        # max 对顺序不敏感，打乱点序后输出应逐元素一致（浮点噪声范围内）。
        perm = torch.randperm(1024)
        out2 = net(pts[:, :, perm])
    assert tuple(out1.shape) == (4, 10)
    assert torch.allclose(out1, out2, atol=1e-5)

    # 可手算预期（对照 0.3 算例 D）：参数量逐层合计 807,626（约 80.8 万）；
    # 与原文“约 160 万”不一致，以实际运行结果为准（见 4.1）。
    assert sum(p.numel() for p in net.parameters()) == 807626

    # 可手算预期：(5, 3) 输入、L=10 → 每坐标 2×10=20 维、3 坐标共 60 维 → (5, 60)。
    x = torch.randn(5, 3)
    y = positional_encoding(x, L=10)
    assert tuple(y.shape) == (5, 60)
    # 可手算预期（对照 0.3 算例 B）：p=0.5、L=2 → γ(p) = (1, 0, 0, −1)。
    z = positional_encoding(torch.tensor([[0.5]]), L=2)
    assert torch.allclose(z, torch.tensor([[1.0, 0.0, 0.0, -1.0]]), atol=1e-5)

    # 可手算预期（对照 0.3 算例 C）：t=[2,4]、σ=[1,1] → 权重 [0.8647, 0.1353]、
    # 渲染色 ≈ (0.865, 0.135, 0)、深度 ≈ 2.27（0.8647×2 ＋ 0.1353×4 ≈ 2.2707）。
    t_vals = torch.tensor([2.0, 4.0])
    sigma = torch.tensor([1.0, 1.0])
    rgb = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rendered, depth, weights = volumetric_render(sigma, rgb, t_vals)
    assert abs(weights.sum().item() - 1.0) < 1e-8
    assert torch.allclose(weights, torch.tensor([0.8647, 0.1353]), atol=1e-4)
    assert torch.allclose(rendered, torch.tensor([0.8647, 0.1353, 0.0]), atol=1e-4)
    assert abs(depth.item() - 2.2707) < 1e-3

    # 可手算预期：pos_dim=3×2×10=60、dir_dim=3×2×4=24；(128, 3) 的位置与方向
    # → sigma 形状 (128,)、rgb 形状 (128, 3)。
    nerf = TinyNeRF()
    xs = torch.randn(128, 3)
    ds = torch.randn(128, 3)
    s, c = nerf(xs, ds)
    assert tuple(s.shape) == (128,)
    assert tuple(c.shape) == (128, 3)
~~~

补充检查方法：把上述脚本保存为单个 `.py` 文件、在装好 `torch` 的环境里运行；所有断言按顺序应通过（本篇未执行）。逐条对应：`(4, 10)` 输出形状由代码结构手推；置换不变性是结构性论证（eval 模式下逐点独立＋max 对顺序不敏感，浮点上应几乎逐位一致）；807,626 参数量由 0.3 算例 D 逐层手算；`(5, 60)` 与 γ(0.5)＝(1, 0, 0, −1) 由 0.3 算例 B 手算；体渲染的权重、渲染色与深度由 0.3 算例 C 手算（e⁻²≈0.1353）；TinyNeRF 的两个输出形状由维数手推。第四节各步尾部演示行的打印数值（随机输入）需实际运行核对。

## 六、Use It：使用现成工具

原文正文（Use It 部分没有代码块）：

实际工作中：

- `nerfstudio`（Tancik et al.）——当前 NeRF / Instant-NGP / Gaussian Splatting 的参考库。命令行＋网页查看器。
- `pytorch3d`（Meta）——可微渲染、点云工具、网格操作。
- `open3d`——点云处理、配准、可视化。

部署方面，3D Gaussian splatting 已在很大程度上取代纯 NeRF，因为它渲染快约 100 倍，重建质量相当。

核对声明：原文 Use It 未给出任何代码块；下面这段是补充示例（不是原文内容，未执行），只用于说明 `open3d` 读取点云的最小用法。

~~~python
# 本块中文说明：补充示例：用 open3d 读取并下采样一个点云文件（原文 Use It 未给出代码，本块未执行）。
import open3d as o3d

pcd = o3d.io.read_point_cloud("scan.ply")      # 支持 .ply / .pcd / .xyz
pcd = pcd.voxel_down_sample(voxel_size=0.05)    # 体素下采样，把点数压到可控范围
print(pcd)                                      # 打印点数与包围盒信息
~~~

（补充）`nerfstudio` 走命令行加网页查看器的工作流，本课不展开具体命令；用一个带位姿照片的小数据集训练重建模型前，先核对位姿质量与许可证。

## 七、失败模式、原文边界与工程注意

1. 把点云当有序数据喂网络：点云没有顺序，任何依赖输入顺序的结构都会学到伪模式；聚合必须用对称函数——原文把置换不变性列为硬要求（原文）。
2. N 可变不能靠 padding 硬扛：一个模型要能处理点数不同的云，PointNet 用“逐点处理＋聚合到固定长度”解决；直接补零到最大点数既浪费又偷偷引入了顺序假设（前半句原文性质，补法为补充）。
3. NeRF 缺位置编码就模糊：普通 MLP 在频谱上偏向低频，(x, y, z) 直接进网络学不出高频细节——位置编码是必需品，不是可选项（原文）。
4. 纯 NeRF 又慢又重：小时级训练、每张图秒级渲染（原文）；生产部署用 3D Gaussian splatting——渲染快约 100 倍、重建质量相当（原文 Use It）。“2026 年几乎所有真实 NeRF 产品实际上都是 3DGS”是原课的判断（原课参考）。
5. 教学体渲染有数值细节：最后一段 δ 取 1e10 表示“最后一格之后无穷远”，cumprod 里加 1e-10 防数值下溢——这两个魔数是工程妥协；真实实现还会做分层采样与重要性采样（代码事实为原文，后半句解读为补充）。
6. 参数量口径要核对：原文说第 1 步模型“约 160 万参数”，按结构逐层手算是 807,626（约 80.8 万）；两者不一致，报告参数量时应以实际运行的 `sum(p.numel())` 为准（补充核对）。
7. 点云数据管线三个坑：归一化、中心化、固定点数采样——原课 Ship It 的 point-cloud loader 技能就是用来检查这些的（原文）；漏掉归一化时，个别离群点会主导 max 池化（补充）。
8. NeRF 的数据前提：需要带位姿的照片；位姿（通常由 COLMAP 一类工具估计）的质量直接决定重建上限（补充；原文只列了 posed-image 数据集）。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单：

- `outputs/prompt-3d-task-router.md`——一个提示词：依据任务与输入数据，路由到合适的 3D 表示（点云、网格、体素、NeRF、高斯泼溅）。
- `outputs/skill-point-cloud-loader.md`——一个技能：为 .ply / .pcd / .xyz 文件写一个 PyTorch `Dataset`，带正确的归一化、中心化与点采样。

以上两个文件是原课列出的产出物，本笔记未生成或收录其内容；下面给出可直接复用的中文检查模板（补充）：

~~~markdown
3D 视觉任务检查模板（补充，不是原课产出原文）：

- 表示选型：显式（点云 / 网格 / 体素）还是隐式（SDF / NeRF / 高斯泼溅）？
  依据：输入是什么（LIDAR、深度图、带位姿照片）、要不要可微渲染、要不要编辑网格。
- 点云管线：是否中心化、按尺度归一化、采样到固定点数？置换不变性靠什么保证（max？）。
- NeRF 管线：位置编码的 L 取多少（原文示例：位置 10、方向 4）；每条光线采样数；
  体渲染的数值稳定项（最后一段 δ、cumprod 的 1e-10）是否在位。
- 训练与评估：损失对照片像素；报告哪些视角的渲染质量；是否与 3DGS 基线比较。
- 部署：纯 NeRF 还是 3DGS（渲染快约 100 倍，原文）；nerfstudio / pytorch3d / open3d 各用在哪一步。
- 数值标注：未实际运行的数字标“原课参考”或“需实际运行核对”。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 证明 PointNet 是置换不变的：把同一个点云通过网络两次，其中一次把点打乱。验证输出在浮点噪声范围内一致。验收标准：打乱用固定随机种子、可复现；给出两次前向 logits 的最大绝对差并说明其量级（如小于 1e-5）；能指出不变性来自“逐点共享 MLP＋max 池化”两处结构（对照 2.1 公式），并说明为何 eval 模式下 BatchNorm 不破坏该性质（补充）。
2. **（Medium）** 实现一个最小的光线生成函数：给定相机内参与位姿，为 H×W 图像的每个像素生成光线原点与方向。验收标准：像素 (u, v) 在相机坐标系的方向按 ((u−cx)/fx, (v−cy)/fy, 1) 构造、经位姿旋转变换到世界系，原点取相机中心；图像角点与中心像素的方向可手算核对；输出形状为 (H, W, 3) 的方向张量与形状兼容的原点；生成的光线能直接接进第 4 步的 `volumetric_render`（补充）。
3. **（Hard）** 在一个合成数据集（彩色立方体的渲染视角，用可微渲染或简单光线追踪生成）上训练一个 TinyNeRF。报告第 1、10、100 个 epoch 的渲染损失。模型在第几个 epoch 产出可辨认的视角？验收标准：合成数据固定随机种子、相机位姿与立方体几何可复现；损失总体随 epoch 下降（具体数值需实际运行核对，不预设）；“可辨认”给出可核查的标准（如与真值视角逐像素误差或肉眼对照）；报告训练配置（学习率、每光线采样数、L 取值）（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 点云（Point cloud） | “LIDAR 给的 3D 点” | (x, y, z) 的无序集合＋每点可选特征 |
| PointNet | “第一个点云神经网络” | 每点共享 MLP＋对称（最大）池化；构造上即置换不变 |
| NeRF | “网络即场景的 MLP” | 把 (x, y, z, 方向) 映射到 (密度, 颜色) 的网络；靠光线投射渲染 |
| 位置编码（Positional encoding） | “傅里叶特征” | 把每个坐标编码成多频率 sin/cos，克服 MLP 的低频偏置 |
| 体渲染（Volumetric rendering） | “沿光线积分” | 用透射率与 alpha 把沿光线的采样合成单个像素 |
| Instant-NGP | “哈希网格 NeRF” | 用多分辨率哈希网格取代 NeRF 的坐标 MLP；快 100～1000 倍 |
| 3D 高斯泼溅（3D Gaussian splatting） | “数百万个高斯” | 场景＝3D 高斯的集合；实时渲染、分钟级训练 |
| SDF（带符号距离场） | “带符号距离场” | 返回到最近表面的带符号距离的函数；另一种隐式表示 |

完成检查：

- 能说出点云让神经网络为难的三个词（无序、无网格、N 可变）与 PointNet 的一个点子（共享 MLP＋max 池化）。
- 能手算 γ(0.5)（L＝2）＝ (1, 0, 0, −1)，并解释为什么没有位置编码 NeRF 会模糊。
- 能说出体渲染公式里 $T_i$、$1-\exp(-\sigma_i\delta_i)$、$c_i$ 各是什么，以及为什么权重和约为 1。
- 能按 0.3 算例 C 手算两采样点光线的权重、渲染色与深度。
- 能说出 Instant-NGP 与 3D Gaussian Splatting 各自取代了 NeRF 的哪一部分、分别快多少。
- 能列出至少三个本课数据集（ShapeNet、ScanNet、KITTI、NeRF Synthetic、Blended MVS、Mip-NeRF 360）及各自用途。
- 能解释“网络即场景”为何不需要 3D 真值也能训练。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇按 Phase04 新笔记标准从头撰写（新笔记），未改动原文事实。原文内容全译情况：Learning Objectives 4 条、The Problem 3 段、The Concept 7 个小节（2.1～2.7：点云、PointNet 架构、NeRF、位置编码、体渲染、取代 NeRF 的后续、数据集与基准）、Build It 4 步（含各步收尾句）、Use It（原文无代码块，第六节补充示例已标注为补充）、Ship It 2 项产出、Exercises 3 题（Easy / Medium / Hard 标签按原文保留并直译）、Key Terms 8 个术语、Further Reading 4 条，全部译入。mermaid 图 1 张已翻译重画（三色 classDef；原文只对个别节点 style 着色，本图按三色规范重新分配颜色，节点与连线关系未变）；math 公式块 3 个（PointNet 对称函数、位置编码 γ(p)、体渲染 C(r)）转为 $$ 显示公式并各配一段公式解读，LaTeX 逐字保留；行内公式（$N$、$\mathbb{R}^3$、$L=10$ 等）原样保留；figure 1 处（nerf-rays，仅保留提及，未收录原图）；原文 2 个无语言围栏的 ASCII 块转为 ~~~text 并翻译英文标注；原文 4 个 python 代码块逐字转录（各块首行加中文说明）。原文缺依赖：第 2～4 步单独粘贴时缺 torch / nn 导入（第 1 步已有）、第 3 步依赖第 2 步的 positional_encoding，第五节以单文件入口补齐。勘误：原文第 1 步收尾说“约 160 万参数”，按网络结构逐层手算为 807,626（约 80.8 万，含偏置与 BN 仿射参数），两者不一致，原文数值按原课参考标注、需实际运行核对；除此之外未发现需要改动的原文事实错误。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）：正文共 6 个 python 代码块（Build It 4 个、第五节补充入口 1 个、第六节补充示例 1 个），全部通过 ast.parse 静态语法检查；原课 4 个 python 代码块均在笔记中逐字存在（仅在各块首行加中文说明）。

原文 Further Reading 部分的中译：

- [PointNet（Qi et al., 2017）](https://arxiv.org/abs/1612.00593)——置换不变的点云分类器。
- [NeRF（Mildenhall et al., 2020）](https://arxiv.org/abs/2003.08934)——把“从照片做 3D 重建”变成神经网络问题的那篇论文。
- [Instant-NGP（Müller et al., 2022）](https://arxiv.org/abs/2201.05989)——哈希网格，1000 倍加速。
- [3D Gaussian Splatting（Kerbl et al., 2023）](https://arxiv.org/abs/2308.04079)——在生产中取代了 NeRF 的架构。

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
