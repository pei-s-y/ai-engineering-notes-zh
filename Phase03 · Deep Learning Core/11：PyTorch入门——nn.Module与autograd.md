# 11：PyTorch入门——nn.Module与autograd

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/03-deep-learning-core/11-intro-to-pytorch) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/03-deep-learning-core/11-intro-to-pytorch/docs/en.md)。原题：Introduction to PyTorch。原文一句话导语：“你已经用活塞和曲轴亲手造出了发动机。现在，来学大家真正在开的那一台。”原文元信息：类型 Build；语言 Python；前置第三阶段第 10 课（自制迷你框架，Lesson 03.10）；时长约 75 分钟。

## 零、初学者先读：从自制引擎换到量产引擎

> 2026-11-06 整理的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。[第10课](<10：自制迷你框架——拼装前九课的零件.md>)你已经亲手拼出了迷你框架；本课把同一套心智模型搬进工业级引擎，为[第12课](<12：JAX入门——纯函数、jit与vmap.md>)的另一种设计哲学和[第13课](<13：调试神经网络——没有报错的排错法.md>)的排错做地基。

### 0.1 先理解这一课在做什么

上一课你造了一台“能跑的发动机”：自己写 Linear、ReLU、Adam、DataLoader。它的问题不是不对，而是慢——原课说在同样问题上比 PyTorch 慢约 500 倍（原课参考），因为它用嵌套 Python 循环逐样本计算，而 PyTorch 把同样的运算派发给优化过的 C++/CUDA 核在 GPU 上执行。本课要传达的核心事实是：**接口几乎没变，引擎彻底换了**。Module、forward()、backward()、optimizer.step() 这些你造过的零件，PyTorch 里一一对应，只是底下包了十年的系统工程。所以这课不难在概念，难在戒掉“我什么都手写”的惯性，学会信任框架。

### 0.2 本课术语先翻成白话

- 张量（tensor）=多维数组，但带三样“身份证”：形状、数据类型、在哪个设备上算
- 形状（shape）=每个维度多长：标量 ()、向量 (n,)、矩阵 (m,n)、图片批 (批,通道,高,宽)
- 数据类型（dtype）=每个数用多少位存：float32 训练默认、float16/bfloat16 省内存、int8 量化推理
- 设备（device）=数住在哪：cpu 还是 cuda（NVIDIA 显卡）
- 自动微分（autograd）=前向计算时顺带记账，反向时自动算梯度，不用手写 backward()
- 计算图（computational graph）=autograd 记下的“谁经过什么运算变成了谁”的流水账
- 磁带式微分（tape-based autodiff）=像磁带一样记录前向操作，`.backward()` 倒着回放求梯度
- nn.Module=PyTorch 所有网络零件的基类，赋值即自动注册参数
- logits=最后一层输出的“未归一化分数”，softmax 之前的原始值
- 交叉熵损失（CrossEntropyLoss）=分类损失，内部自带 LogSoftmax，**只喂 logits**
- 梯度累加=PyTorch 默认把梯度往 `.grad` 上累加而不是覆盖，所以每步前要 `zero_grad()`
- `torch.no_grad()`=临时关掉梯度记账，评估时省内存提速
- state_dict=参数名到张量的字典，模型的“可携带存档”
- DataLoader=负责分批、打乱、多进程取数的传送带
- 混合精度（mixed precision）=前向/反向用 float16 提速，主权重仍保 float32 保稳定
- 即时执行（eager execution）=写下 `y=model(x)` 立刻算出 y，而不是先攒图再编译

### 0.3 用小数字走一遍

**算例一：autograd 到底替你算了什么。** 设 x=2，y=3·x²=12。手算导数 dy/dx=6x=12。autograd 的“记账—回放”过程是这样的：前向时它记两笔账——t₁=x·x，y=3·t₁；`.backward()` 时倒着走：∂y/∂t₁=3，∂t₁/∂x=2x=4，链式相乘 3×4=12，存进 `x.grad`。你对一个张量做 `x = torch.tensor([2.0, 3.0], requires_grad=True); y = 3 * x**2; y.sum().backward()`，则 `x.grad` 应为 [12.0, 18.0]（6x 在 x=2、3 两点的值）。第[03课](<03：从零实现反向传播——链式法则与计算图.md>)你手推的链式法则，这里全部自动。

**算例二：为什么必须 zero_grad。** 还是 x=2、梯度 12，学习率 0.01。正确流程：更新 x ← 2 − 0.01×12 = 1.88。如果忘了清零，第二次 backward 后 `x.grad` = 12+12 = 24（梯度是**累加**的），更新变成 x ← 2 − 0.01×24 = 1.76——凭空走了一倍步长。这就是[第13课](<13：调试神经网络——没有报错的排错法.md>)“损失振荡”最常见根源之一。

**算例三：参数量自己会算。** 784→256 的 Linear 层有权重 784×256=200,704 个加偏置 256 个，共 200,960；再加 256×128+128=32,896 和 128×10+10=1,290，总参数 235,146——和原课正文给出的数字一致（原课参考的核对）。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按依赖顺序读：第二节先过概念（张量→autograd→nn.Module→训练循环→DataLoader→GPU），其中每个小代码块都值得亲手敲一遍；第四节是原课 Build It，用**纯 PyTorch**（不用 torchvision）从原始二进制文件加载 MNIST、定义 3 层 MLP、跑标准训练循环，四个步骤层层递进；第六节是“生产姿势”（保存/加载、学习率调度）。核心对象只有五个：tensor、nn.Module、loss、optimizer、DataLoader。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么 CrossEntropyLoss 要喂 logits 而不是 softmax 之后的概率？

**参考答案：** 它内部已经组合了 LogSoftmax+NLLLoss，你若先做 softmax 再喂进去，等于 log 又套一层 softmax，梯度在数值上和数学上都是错的，而且**不报错**——损失在降，只是降得不对。这是原课点名的“静默错误”典型。

**问题2：** `model.eval()` 和 `torch.no_grad()` 是一回事吗？

**参考答案：** 不是。`eval()` 切换模块行为（Dropout 关闭、BatchNorm 用统计量而非批统计量）；`no_grad()` 关闭梯度记账省内存。评估时两个都要，各管一摊。

**问题3：** `optimizer.zero_grad()` 放循环开头和放 `optimizer.step()` 之后，效果一样吗？

**参考答案：** 等价，只要每个 batch 恰好清一次。原课概念节的标准写法放在每批开头，时序图里画在 step 之后（核对：两种顺序都正确，本篇统一采用开头写法）。

能讲清这三个问题后，进入正文。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

你现在已经有一套能跑的迷你框架：线性层、ReLU、Dropout、批归一化（batch norm）、Adam、一个 DataLoader、一个训练循环。它用纯 Python 在圆形分类问题上训练了一个 4 层网络。

但它在同一个问题上也比 PyTorch 慢 500 倍（原课参考）。

你的迷你框架用嵌套的 Python 循环一次处理一个样本。PyTorch 则把同样的运算派发给在 GPU 上运行的优化 C++/CUDA 内核。在单张 NVIDIA A100 上，PyTorch 在 ImageNet（128 万张图像）上训练 ResNet-50（2560 万参数）大约需要 6 小时；而你的框架在同样任务上大概需要 3000 小时——前提是它没有先耗尽内存（原课参考）。

速度并不是唯一的差距。你的框架没有 GPU 支持，没有自动微分——你得为每个模块手写 `backward()`；没有序列化，没有分布式训练，没有混合精度，也没有不靠 `print` 语句就能调试梯度流的方法。

PyTorch 补齐了这每一个缺口，而且它在做到这一切的同时，完整保留了你已经建立的心智模型：`Module`、`forward()`、`parameters()`、`backward()`、`optimizer.step()`。概念一一对应，语法几乎相同。区别只在于，PyTorch 在你亲手从零设计的同一套接口背后，封装了十年的系统工程。

（补充，既有概括保留）

你的迷你框架能训练 4 层网络，但纯 Python 逐样本循环让它在同样任务上慢约 500 倍（原课参考），而且没有 GPU、没有自动微分（每个模块手写 backward）、没有序列化、没有分布式、没有混合精度。原课给了一个量级感受：单张 A100 上 PyTorch 训 ResNet-50（2560 万参数、128 万张图）约 6 小时，你的框架同样任务约 3000 小时——如果没先爆内存（原课参考）。PyTorch 一次性补齐所有缺口，而且**不要求你换脑子**：Module、forward()、parameters()、backward()、optimizer.step() 与你第10课自己设计的接口一一对应。

原课学习目标（Learning Objectives）的翻译：

- 使用 PyTorch 的 `nn.Module`、`nn.Sequential` 和 `autograd` 构建并训练神经网络。
- 使用 PyTorch 张量、GPU 加速以及标准训练循环（`zero_grad`、前向、损失、`backward`、`step`）。
- 将你从零编写的迷你框架组件转换为对应的 PyTorch 等价物。
- 在同一任务上对你的纯 Python 框架与 PyTorch 做性能剖析并比较训练速度。

## 二、核心概念与推导

### 2.1 为什么 PyTorch 赢了

原文导语：2015 年，TensorFlow 要求你在运行任何东西之前先定义一个静态计算图。你先搭建图、编译它，再把数据喂进去。调试意味着盯着图的可视化看；改动架构意味着从头重建整张图。

原文：PyTorch 在 2017 年带着另一种哲学上线：即时执行（eager execution）。你写 Python，它立刻运行。`y = model(x)` 真的会在此刻就把 `y` 算出来，而不是“往图里添加一个将来再去算 `y` 的节点”。这意味着标准的 Python 调试工具都能用，`print()` 能用，`pdb` 能用，在 `forward` 前向过程里写 `if/else` 也能用。

原文：到 2020 年，市场已经用脚投票。PyTorch 在机器学习研究论文中的占比从 2017 年的 7% 涨到了 2022 年的 75% 以上。Meta、Google DeepMind、OpenAI、Anthropic 和 Hugging Face 全都将 PyTorch 作为主力框架。TensorFlow 2.x 随后采纳了即时执行作为回应——这等于默认了 PyTorch 的设计是正确的（上述占比与行业现状均为原课参考）。

原文：教训很简单：开发体验会产生复利。一个慢 10% 但调试快 50% 的框架，每一次都会赢。

（补充，既有概括保留）

2015 年的 TensorFlow 要求先定义静态计算图再喂数据，调试像看电路图，改结构等于重建。2017 年 PyTorch 上线，主打即时执行（eager execution）：写 Python、立刻执行、print() 和 pdb 都能用、forward 里能写 if/else。到 2020 年市场投票结束：ML 研究论文中 PyTorch 份额从 2017 年的 7% 涨到 2022 年的 75% 以上，Meta、Google DeepMind、OpenAI、Anthropic、Hugging Face 都以它为主力框架（原课参考）；TensorFlow 2.x 反过来采纳即时执行，等于承认这条路线。教训：开发体验会复利——慢 10% 但调试快 50% 的框架每次都赢。

### 2.2 张量：形状、dtype、device

原文导语：张量（tensor）是一个多维数组，带有三个关键属性：形状（shape）、数据类型（dtype）和设备（device）。

原课张量创建示例（逐字转录自 `docs/en.md`）：

```python
import torch

x = torch.zeros(3, 4)           # shape: (3, 4), dtype: float32, device: cpu
x = torch.randn(2, 3, 224, 224) # batch of 2 RGB images, 224x224
x = torch.tensor([1, 2, 3])     # from a Python list
```

原文：**形状（Shape）** 是维度结构。标量的形状是 `()`，向量是 `(n,)`，矩阵是 `(m, n)`，一批图像是 `(batch, channels, height, width)`。

原文：**数据类型（Dtype）** 控制精度与内存占用：

| dtype | 位数（Bits） | 表示范围／精度（Range） | 典型用途（Use case） |
|---|---|---|---|
| `float32` | 32 | 约 7 位有效十进制数字 | 默认训练 |
| `float16` | 16 | 约 3.3 位有效十进制数字 | 混合精度 |
| `bfloat16` | 16 | 与 `float32` 相同范围，精度更低 | 大语言模型（LLM）训练 |
| `int8` | 8 | −128 到 127 | 量化推理 |

原文：**设备（Device）** 决定计算在哪里发生：

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(3, 4, device=device)
x = x.to("cuda")
x = x.cpu()
```

原文：每一次运算都要求所有参与运算的张量处于同一个设备上。这是新手在 PyTorch 里踩到的头号报错：`RuntimeError: Expected all tensors to be on the same device`。修复办法是在运算之前把所有张量搬到同一设备上。

原文：**重塑（Reshaping）** 是常数时间操作——它改的是元数据，而不是底层数据：

```python
x = torch.randn(2, 3, 4)
x.view(2, 12)      # reshape to (2, 12) -- must be contiguous
x.reshape(6, 4)    # reshape to (6, 4) -- works always
x.permute(2, 0, 1) # reorder dimensions
x.unsqueeze(0)     # add dimension: (1, 2, 3, 4)
x.squeeze()        # remove size-1 dimensions
```

（补充：所谓“内存连续（contiguous）”，指张量元素在底层一维内存里按当前形状顺序紧挨着存放；`permute()` 或转置只改步幅不搬数据，会让张量变成非连续，此时 `view()` 会报错，而 `reshape()` 在必要时自动复制一份，因此总能用。）

（补充，既有内容保留）

| 属性 | 管什么 | 常见值 |
|---|---|---|
| shape | 维度结构 | ()、(n,)、(m,n)、(batch,channels,H,W) |
| dtype | 精度与内存 | float32（默认训练）、float16（混合精度）、bfloat16（LLM 训练，范围同 float32 精度更低）、int8（量化推理） |
| device | 在哪算 | cpu / cuda |

新手第一大报错就是设备不匹配：`RuntimeError: Expected all tensors to be on the same device`——所有参与运算的张量必须在同一设备上，先统一搬再算。重塑是常数时间操作（只改元数据不改数据）：`view()` 要求内存连续，`reshape()` 总能用，另有 `permute`、`unsqueeze`、`squeeze`。

### 2.3 autograd：记账与回放

原文导语：你的迷你框架要求你为每个模块实现 `backward()`。PyTorch 不需要。它会把张量上的每一次运算记录成一张有向无环图（directed acyclic graph，即计算图），然后反向遍历这张图来自动计算梯度。（补充：有向无环图指节点间只有单向依赖、没有环路，这保证了反向传播按拓扑逆序一定能在有限步内算完，不会死循环。）

```mermaid
flowchart LR
    x["x（叶子节点）"] --> mul["乘法 *"]
    w["w（叶子，requires_grad）"] --> mul
    mul --> add["加法 +"]
    b["b（叶子，requires_grad）"] --> add
    add --> loss["loss（损失）"]
    loss -->|".backward()"| add
    add -->|"grad"| b
    add -->|"grad"| mul
    mul -->|"grad"| w
    classDef leafFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef opFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class x,w,b leafFill
    class mul,add opFill
    class loss outFill
```

（对应原文 mermaid 图翻译重画：黄色＝叶子张量输入，蓝色＝前向运算节点，绿色＝最终损失标量。）读图两句：前向从左往右把 `x`、`w` 相乘再加 `b` 得到 `loss`；调用 `.backward()` 后，梯度沿着蓝色运算节点自右向左倒流，只回传并累加到标了 `requires_grad` 的叶子 `b` 和 `w`（`x` 没开 `requires_grad`，所以没有梯度箭指向 `x`）。

原文：与你的框架的关键区别在于：PyTorch 使用磁带式自动微分（tape-based autodiff）。前向传播中的每一次运算都会追加到一条“磁带”上；调用 `.backward()` 会把这条磁带倒着回放一遍。

原课最小示例（以下为既有笔记逐字保留块，较 `docs/en.md` 仅在块首补了 `import torch` 与中文说明行，主体代码完全一致）：

~~~python
# 本块中文说明：原课的 autograd 最小示例——梯度 dz/dx = 2x + 3。
import torch

x = torch.randn(3, requires_grad=True)
y = x ** 2 + 3 * x
z = y.sum()
z.backward()
print(x.grad)  # dz/dx = 2x + 3
~~~

对应上述代码的求导关系写成数学式：

$$y = x^2 + 3x,\qquad z = \sum_i y_i,\qquad \frac{\partial z}{\partial x_i} = 2x_i + 3$$

公式解读：输入 `x` 是长度为 3 的向量，先逐元素算 $y_i = x_i^2 + 3x_i$，再用 `.sum()` 压成标量 $z$（`.backward()` 默认要求输出为标量）；对每个分量 $x_i$ 求偏导，$x_i^2$ 导得 $2x_i$、$3x_i$ 导得 $3$，求和只把各自梯度原样传递，因此 `x.grad` 的第 $i$ 个分量就是 $2x_i + 3$，与 0.3 算例一的链式法则完全同源。

原文：autograd 的三条法则：

1. 只有 `requires_grad=True` 的叶子张量会累积梯度。
2. 梯度默认累加——在每次反向传播之前调用 `optimizer.zero_grad()`。
3. `torch.no_grad()` 会关闭梯度追踪（用于评估阶段）。

（补充，既有内容保留）

你手写过每个模块的 backward()；PyTorch 不需要。它把前向中对张量做的每个操作记成一张有向无环图（计算图），`.backward()` 时反向遍历自动求梯度：

三条规则（原课“autograd 三法则”）：1）只有 `requires_grad=True` 的叶子张量会积累梯度；2）梯度默认累加，每次 backward 前要 `optimizer.zero_grad()`；3）`torch.no_grad()` 关闭记账，评估时用。

### 2.4 nn.Module：赋值即注册

原文导语：`nn.Module` 是 PyTorch 中所有神经网络组件的基类。你在第 10 课已经亲手造过这层抽象；PyTorch 的版本在此基础上增加了自动参数注册、递归模块发现、设备管理以及 `state_dict` 序列化。

~~~python
# 本块中文说明：原课的 nn.Module 示例——与第10课自制 Module 同构。
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x
~~~

原文：当你在 `__init__` 中把一个 `nn.Module` 或 `nn.Parameter` 赋值为实例属性时，PyTorch 会自动注册它。`model.parameters()` 会递归收集每一个已注册的参数。这就是你再也不用像在迷你框架里那样手动收集权重的原因。

原文：核心积木模块表（完整 8 行，含原笔记遗漏的 `nn.GELU()`）：

| 模块（Module） | 作用（What it does） | 参数量（Parameters） |
|---|---|---|
| `nn.Linear(in, out)` | $Wx + b$ | $\text{in} \times \text{out} + \text{out}$ |
| `nn.Conv2d(in_ch, out_ch, k)` | 二维卷积 | $\text{in\_ch} \times \text{out\_ch} \times k \times k + \text{out\_ch}$ |
| `nn.BatchNorm1d(features)` | 归一化激活 | $2 \times \text{features}$ |
| `nn.Dropout(p)` | 随机置零 | $0$ |
| `nn.ReLU()` | $\max(0, x)$ | $0$ |
| `nn.GELU()` | 高斯误差线性单元（Gaussian error linear） | $0$ |
| `nn.Embedding(vocab, dim)` | 查表 | $\text{vocab} \times \text{dim}$ |
| `nn.LayerNorm(dim)` | 逐样本归一化 | $2 \times \text{dim}$ |

（补充，既有内容保留）

在 `__init__` 里把 nn.Module 或 nn.Parameter 赋值为属性，PyTorch 自动注册，`model.parameters()` 递归收齐所有参数——不用再像迷你框架那样手工收集。常用积木（参数量公式）：

| 模块 | 作用 | 参数量 |
|---|---|---|
| nn.Linear(in,out) | Wx+b | in×out+out |
| nn.Conv2d(in_ch,out_ch,k) | 二维卷积 | in_ch×out_ch×k²+out_ch |
| nn.BatchNorm1d(f) | 归一化激活 | 2f |
| nn.Dropout(p) | 随机置零 | 0 |
| nn.ReLU() | max(0,x) | 0 |
| nn.Embedding(v,d) | 查表 | v×d |
| nn.LayerNorm(d) | 逐样本归一化 | 2d |

### 2.5 损失与优化器：现成的积木

原文导语：你从零造过的每一个组件，PyTorch 都自带生产级版本。

原文：**损失函数**（来自 `torch.nn`，完整 5 行，含原笔记遗漏的 `nn.CTCLoss()`）：

| 损失函数（Loss） | 任务（Task） | 输入要求（Input） |
|---|---|---|
| `nn.MSELoss()` | 回归 | 任意形状 |
| `nn.CrossEntropyLoss()` | 多分类 | 原始 logits（不是 softmax 概率） |
| `nn.BCEWithLogitsLoss()` | 二分类 | 原始 logits（不是 sigmoid 概率） |
| `nn.L1Loss()` | 稳健回归 | 任意形状 |
| `nn.CTCLoss()` | 序列对齐 | 对数概率（Log probabilities） |

原文：注意：`CrossEntropyLoss` 在内部组合了 `LogSoftmax` + `NLLLoss`。请传入原始 logits，而不是 softmax 的输出。这是一个常见错误，会静默产生错误的梯度。（补充：将 `LogSoftmax` 与负对数似然 `NLLLoss` 融合在同一个算子里，可用 log-sum-exp 技巧避免直接算指数时发生数值上溢或下溢。）

原文：**优化器**（来自 `torch.optim`，典型学习率为原课参考）：

| 优化器（Optimizer） | 适用场景（When to use） | 典型学习率（Typical LR） |
|---|---|---|
| `SGD(params, lr, momentum)` | CNN、精调过的训练管线 | 0.01—0.1 |
| `Adam(params, lr)` | 默认起点 | 1e-3 |
| `AdamW(params, lr, weight_decay)` | Transformer、微调 | 1e-4—1e-3 |
| `LBFGS(params)` | 小规模、二阶优化 | 1.0 |

（补充，既有概括保留）

损失（torch.nn）：MSELoss（回归）、CrossEntropyLoss（多分类，**喂 logits 不喂 softmax**）、BCEWithLogitsLoss（二分类，同理喂 logits）、L1Loss（稳健回归）。优化器（torch.optim）：SGD+momentum（CNN、精调管线，典型 lr 0.01—0.1）、Adam（默认起点，1e-3）、AdamW（Transformer/微调，1e-4—1e-3）、LBFGS（小规模二阶，1.0）——括号内典型值为原课参考。

### 2.6 训练循环：五行走天下

原文导语：每一个 PyTorch 训练循环都遵循同一套 5 步模式。你在第 10 课已经学过这个模式了。

```mermaid
flowchart LR
    D["DataLoader（数据加载器）"] -->|"batch = next(dataloader)"| M["Model（模型前向）"]
    M -->|"predictions = model(batch)"| L["Loss fn（计算损失）<br/>loss = criterion(predictions, targets)"]
    L -->|"loss.backward()"| B["Model（反向求梯度）"]
    B -->|"梯度就绪"| O["Optimizer（更新参数）<br/>optimizer.step()"]
    O -->|"optimizer.zero_grad()<br/>进入下一批"| D
    classDef inFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef procFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class D inFill
    class M,L,B procFill
    class O outFill
```

（对应原文 mermaid 时序图 `sequenceDiagram` 翻译重画为循环流程图，以统一本库三色规范：黄色＝数据加载入口，蓝色＝前向预测／算损失／反向求梯度主过程，绿色＝优化器更新参数与清零梯度。）读图两句：每个 epoch 内，四个角色按“取批 → 前向 → 算损失 → 反向 → 更新 → 清零”首尾相接循环运转；原文时序图把 `optimizer.zero_grad()` 画在 `step()` 之后，而下方标准代码放在批首，两者只要保证每批恰好清一次就完全等价（见 0.5 问题 3）。

原文：标准写法：

~~~python
# 本块中文说明：原课的“标准五步”训练循环。
for epoch in range(num_epochs):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
~~~

原文：批循环里就这五行。训练出 GPT-4、Stable Diffusion 和 LLaMA 的就是这五行。架构会变，数据会变，这五行不变（原课陈述）。

（补充，既有概括保留）

批内五步：zero_grad → 前向 → 算损失 → backward → step。原课的话：训练 GPT-4、Stable Diffusion、LLaMA 的就是这五行，变的是架构和数据，不变的是这五行（原课陈述）。

### 2.7 Dataset 与 DataLoader

原文导语：PyTorch 的 `Dataset` 是一个抽象类，只有两个方法：`__len__` 和 `__getitem__`。`DataLoader` 在它外面包一层，提供分批（batching）、打乱（shuffling）和多进程数据加载。

原课 `Dataset` 与 `DataLoader` 示例（逐字转录自 `docs/en.md`）：

```python
from torch.utils.data import Dataset, DataLoader

class MNISTDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4)
```

原文：`num_workers=4` 会启动 4 个进程，在 GPU 训练当前批次的同时并行加载数据。在磁盘受限的工作负载（大图、音频）上，仅此一项就能让训练速度翻倍（原课参考）。

（补充，既有概括保留）

`Dataset` 只要实现 `__len__` 和 `__getitem__`；`DataLoader` 包一层就有分批、打乱、多进程取数（`num_workers=4` 起 4 个进程并行备料，磁盘密集任务仅此一项可让训练速度翻倍——原课参考）。

### 2.8 GPU 与混合精度

原文导语：把模型搬上 GPU：

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
```

原文：这会递归地把每一个参数和缓冲区（buffer）都搬到 GPU 上。接着在训练时搬运每一个批次：

```python
inputs, targets = inputs.to(device), targets.to(device)
```

原文：**混合精度（Mixed precision）** 在现代 GPU（A100、H100、RTX 4090）上能把内存占用减半、吞吐翻倍（原课参考），做法是用 `float16` 跑前向和反向，同时用 `float32` 保存主权重（master weights）：

```python
from torch.amp import autocast, GradScaler

scaler = GradScaler()
for inputs, targets in loader:
    with autocast(device_type="cuda"):
        outputs = model(inputs)
        loss = criterion(outputs, targets)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
```

（补充，既有概括保留）

`model.to(device)` 递归把所有参数和缓冲搬上 GPU，训练时每个 batch 再 `.to(device)`。混合精度用 float16 跑前向/反向、float32 留主权重，在现代 GPU（A100/H100/RTX 4090）上内存减半、吞吐翻倍（原课参考），配套 `torch.amp` 的 autocast 与 GradScaler（见第六节与练习3）。

### 2.9 三框架对照

原文对照表完整中译（共 9 行，补齐原简表遗漏的“生态”与“学习曲线”两行；速度与生态列数字为原课参考）：

| 特性（Feature） | 迷你框架（L10） | PyTorch | JAX |
|---|---|---|---|
| 自动微分（Autodiff） | 手写 `backward()` | 磁带式 autograd | 函数式变换 |
| 执行方式（Execution） | 即时（Python 循环） | 即时（C++ 内核） | 追踪＋JIT 编译 |
| GPU 支持（GPU support） | 无 | 有（CUDA、ROCm、MPS） | 有（CUDA、TPU） |
| 速度（MNIST MLP） | ~300s/epoch | ~0.5s/epoch | ~0.3s/epoch |
| 模块系统（Module system） | 自定义 Module 类 | `nn.Module` | 无状态函数（Flax/Equinox） |
| 调试（Debugging） | `print()` | `print()`、`pdb`、`breakpoint()` | 较难（JIT 追踪会破坏 `print`） |
| 生态（Ecosystem） | 无 | Hugging Face、Lightning、timm | Flax、Optax、Orbax |
| 学习曲线（Learning curve） | 你亲手造的 | 中等 | 陡峭（函数式范式） |
| 生产使用（Production use） | 玩具问题 | Meta、OpenAI、Anthropic、HF | Google DeepMind、Midjourney |

（补充：ROCm 是 AMD GPU 的计算后端，MPS 是 Apple Silicon GPU 的计算后端。）

原文此处有 `dropout-mask` 插图，演示训练时 Dropout 按设定概率随机将部分神经元激活置零的掩码效果（本笔记未收录原图）。

（补充，既有简表保留）

| 维度 | 迷你框架(L10) | PyTorch | JAX |
|---|---|---|---|
| 自动微分 | 手写 backward() | 磁带式 autograd | 函数式变换 |
| 执行 | 即时（Python 循环） | 即时（C++ 核） | 追踪+JIT 编译 |
| GPU | 无 | CUDA/ROCm/MPS | CUDA/TPU |
| MNIST MLP 速度 | ~300s/epoch | ~0.5s/epoch | ~0.3s/epoch（均为原课参考） |
| 模块系统 | 自制 Module | nn.Module | 无状态函数（Flax/Equinox） |
| 调试 | print() | print、pdb | 较难（追踪破坏 print） |
| 生产用户 | 玩具 | Meta、OpenAI 等 | DeepMind 等 |

## 三、操作前准备

Build It 需要 PyTorch；Use It 另需网络（下载 MNIST 原始文件）：

~~~bash
python -m pip install torch
~~~

先激活你已有的 Python 虚拟环境；以上命令只供按需执行，本次没有替你安装或下载数据。原课 Build It 会从 `storage.googleapis.com/cvdf-datasets/mnist/` 下载 4 个 gzip 文件到 `./mnist_data`，首次运行需联网。

## 四、Build It：原课分步代码与中文讲解

原文导语：只用 PyTorch 原语在 MNIST 上训练一个 3 层 MLP。不用高层封装，不用 `torchvision.datasets`。我们自己下载并解析原始数据。

（补充，既有导语保留）

任务：3 层 MLP 训练 MNIST，只用 PyTorch 原语，不用 torchvision.datasets，自己下载并解析原始二进制数据。

### 4.1 第 1 步：从原始文件加载 MNIST

原文说明：MNIST 以 4 个 gzip 压缩文件发布：训练图像（60,000 × 28 × 28）、训练标签、测试图像（10,000 × 28 × 28）、测试标签。我们下载它们并解析二进制格式。

（核对与版本并存说明：当前仓库正本 `docs/en.md` 的两个 load 函数已包含 `data = f.read()`；而 2026-11-06 从课程网页抓取并记入本笔记的旧版本缺少这两行。按规范，以下先逐字转录当前仓库正本 `docs/en.md` 版本，再完整保留旧版本代码块及原有核对注记。）

仓库正本 `docs/en.md` 版本（含 `data = f.read()`）：

```python
import torch
import torch.nn as nn
import struct
import gzip
import urllib.request
import os

def download_mnist(path="./mnist_data"):
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    os.makedirs(path, exist_ok=True)
    for f in files:
        filepath = os.path.join(path, f)
        if not os.path.exists(filepath):
            urllib.request.urlretrieve(base_url + f, filepath)

def load_images(filepath):
    with gzip.open(filepath, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = f.read()
        images = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        images = images.reshape(num, rows * cols).float() / 255.0
    return images

def load_labels(filepath):
    with gzip.open(filepath, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        data = f.read()
        labels = torch.frombuffer(bytearray(data), dtype=torch.uint8).long()
    return labels
```

（补充，既有内容与旧抓取版本保留）

MNIST 是 4 个 gzip 文件：训练图 60000×28×28、训练标签、测试图 10000×28×28、测试标签。解析时读文件头（magic、数量、行、列）再读数据体，像素除以 255 归一到 0—1。

~~~python
# 本块中文说明：下载并解析 MNIST 原始 IDX 二进制格式。
import torch
import torch.nn as nn
import struct
import gzip
import urllib.request
import os

def download_mnist(path="./mnist_data"):
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    os.makedirs(path, exist_ok=True)
    for f in files:
        filepath = os.path.join(path, f)
        if not os.path.exists(filepath):
            urllib.request.urlretrieve(base_url + f, filepath)

def load_images(filepath):
    with gzip.open(filepath, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        images = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        images = images.reshape(num, rows * cols).float() / 255.0
    return images

def load_labels(filepath):
    with gzip.open(filepath, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        labels = torch.frombuffer(bytearray(data), dtype=torch.uint8).long()
    return labels
~~~

（核对：两个 load 函数里 `data = f.read()` 这一行在原课代码中缺失，`torch.frombuffer(bytearray(data), ...)` 引用了未定义的 `data`。补上 `data = f.read()` 后语义才完整——即读取文件头之后的全部数据体。此处按原样转录正文并在本行说明，未改动上方代码块本体。）另注意 `magic` 读出后未校验值是否为 2051/2049，属教学实现的省略，不是错误。

### 4.2 第 2 步：定义模型

原文说明：一个 3 层 MLP：784 → 256 → 128 → 10。使用 ReLU 激活，用 Dropout 做正则化。为了保持简单，不加 batch norm。

~~~python
# 本块中文说明：3 层 MLP，nn.Sequential 串积木。
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)
~~~

原文：输出层产生 10 个原始 logits（每个数字对应一个）。不做 softmax——`CrossEntropyLoss` 会在内部处理。

原文：参数量计算：

$$\text{参数量} = 784 \times 256 + 256 + 256 \times 128 + 128 + 128 \times 10 + 10 = 235{,}146$$

公式解读：三层 `nn.Linear(in, out)` 各自贡献 $\text{in} \times \text{out}$ 个权重加上 $\text{out}$ 个偏置，而 `ReLU` 与 `Dropout` 都不含可学参数（见 2.4 积木表）；三层相加恰好得到 235,146，与 0.3 算例三逐项吻合。

原文：按现代标准来看这小得微不足道。GPT-2 small 有 1.24 亿参数。这个模型几秒钟就能训完（原课参考）。

（补充，既有内容保留）

784→256→128→10 的三层 MLP，ReLU 激活，Dropout(0.2) 正则，不用 batch norm 保持简单。输出层给 10 个原始 logits，**不做 softmax**——CrossEntropyLoss 内部处理。

参数量 784·256+256 + 256·128+128 + 128·10+10 = 235,146（原课参考；与 0.3 算例三一致）。对比 GPT-2 small 的 1.24 亿，这是极小网络，秒级可训（原课参考）。

### 4.3 第 3 步：训练与评估函数

原文说明：标准的前向—损失—反向—更新（forward-loss-backward-step）模式。

~~~python
# 本块中文说明：原课的 train_one_epoch 与 evaluate。
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total
~~~

原文：注意评估阶段的 `torch.no_grad()`。这会关闭 autograd，降低内存占用并加快推理速度。没有它的话，PyTorch 会白白建出一张你根本不会用到的计算图。

（补充，既有概括保留）

标准五步的函数化；评估用 `model.eval()` + `torch.no_grad()`——不关记账的话，PyTorch 会为一次你根本不反向传播的前向白白建计算图，费内存又慢。

### 4.4 第 4 步：串起来

~~~python
# 本块中文说明：主流程——数据、模型、损失、优化器、10 轮训练、存档。
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    download_mnist()
    train_images = load_images("./mnist_data/train-images-idx3-ubyte.gz")
    train_labels = load_labels("./mnist_data/train-labels-idx1-ubyte.gz")
    test_images = load_images("./mnist_data/t10k-images-idx3-ubyte.gz")
    test_labels = load_labels("./mnist_data/t10k-labels-idx1-ubyte.gz")

    train_dataset = torch.utils.data.TensorDataset(train_images, train_labels)
    test_dataset = torch.utils.data.TensorDataset(test_images, test_labels)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=64, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=256, shuffle=False
    )

    model = MNISTModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device}")
    print(f"Parameters: {num_params:,}")
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Test samples: {len(test_dataset):,}")
    print()

    for epoch in range(10):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )
        print(
            f"Epoch {epoch+1:2d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
        )

    torch.save(model.state_dict(), "mnist_mlp.pt")
    print(f"\nModel saved to mnist_mlp.pt")
    print(f"Final test accuracy: {test_acc:.4f}")
~~~

原文：10 轮之后的预期输出：约 97.8% 的测试准确率。CPU 上训练时间：约 30 秒。GPU 上：约 5 秒。用同样架构在你的迷你框架上：约 45 分钟（均为原课参考）。

（补充，既有概括保留）

原课预期：10 轮后测试准确率约 97.8%，CPU 训练约 30 秒、GPU 约 5 秒；同架构在迷你框架上约 45 分钟（均为原课参考）。

## 五、把代码运行起来：补充入口与检查

（补充）原课各步按顺序执行即可，Build It 依赖联网下载。以下是**不需要下载数据**的最小检查，数值全部可手算（与 0.3 节算例对应）：

~~~python
# 本块中文说明：补充的最小 autograd/参数量检查入口。
import torch

# 检查1：0.3 算例一——y=3x²，dy/dx=6x。
x = torch.tensor([2.0, 3.0], requires_grad=True)
y = 3 * x ** 2
y.sum().backward()
# 可手算预期：x.grad == [12.0, 18.0]。

# 检查2：0.3 算例二——梯度累加行为。
x2 = torch.tensor([2.0], requires_grad=True)
for _ in range(2):
    (3 * x2 ** 2).sum().backward()
# 可手算预期：x2.grad == [24.0]（两次 12 累加），演示为何要 zero_grad()。
x2.grad.zero_()

# 检查3：no_grad 下不记账。
with torch.no_grad():
    z = (x ** 2).sum()
# 可手算预期：z.requires_grad == False。

# 检查4：参数量。模型构造不依赖数据下载。
model = MNISTModel()
assert sum(p.numel() for p in model.parameters()) == 235146
~~~

## 六、Use It：使用现成工具

原文小节一：快速对照——迷你框架 vs PyTorch（完整 7 行，补齐原简表遗漏的后两行）：

| 迷你框架（第 10 课） | PyTorch |
|---|---|
| `model = Sequential(Linear(784, 256), ReLU(), ...)` | `model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), ...)` |
| `pred = model.forward(x)` | `pred = model(x)` |
| `optimizer.zero_grad()` | `optimizer.zero_grad()` |
| `grad = criterion.backward()` 然后 `model.backward(grad)` | `loss.backward()` |
| `optimizer.step()` | `optimizer.step()` |
| 无 GPU | `model.to("cuda")` |
| 每个模块手写反向传播 | Autograd 自动处理一切 |

原文：接口几乎一模一样。区别全在引擎盖底下。

（补充，既有简表保留）

**迷你框架 → PyTorch 迁移对照（原课表）：**

| 迷你框架(L10) | PyTorch |
|---|---|
| `Sequential(Linear(784,256), ReLU(), ...)` | `nn.Sequential(nn.Linear(784,256), nn.ReLU(), ...)` |
| `pred = model.forward(x)` | `pred = model(x)` |
| `optimizer.zero_grad()` | `optimizer.zero_grad()` |
| `criterion.backward()` 再 `model.backward(grad)` | `loss.backward()` |
| `optimizer.step()` | `optimizer.step()` |

接口几乎一致，差异全在引擎盖下面。

原文小节二：保存与加载模型

~~~python
# 本块中文说明：state_dict 存档与读档。
torch.save(model.state_dict(), "model.pt")

model = MNISTModel()
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()
~~~

原文：永远只保存 `state_dict()`（参数字典），不要保存整个模型对象。保存模型对象用的是 `pickle`，一旦你重构代码它就会失效。`state_dict` 才是可移植的。

（补充，既有概括保留）

**保存与加载**——永远存 state_dict 而不是整个模型对象（后者走 pickle，代码一重构就失效）：

原文小节三：学习率调度

~~~python
# 本块中文说明：余弦退火调度示例。
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=10
)
for epoch in range(10):
    train_one_epoch(model, train_loader, criterion, optimizer, device)
    scheduler.step()
~~~

原文：PyTorch 内置了 15 种以上的调度器：`StepLR`、`ExponentialLR`、`CosineAnnealingLR`、`OneCycleLR`、`ReduceLROnPlateau`。它们全都插在同一个优化器接口上。

（补充，既有概括与核对保留）

**学习率调度**——PyTorch 自带 15+ 种（StepLR、CosineAnnealingLR、OneCycleLR、ReduceLROnPlateau 等），都插在同一个 optimizer 接口上：

（核对：这两段 Use It 代码假设 `model`、`optimizer`、`train_loader` 等已在内存中，不能单独运行。）

## 七、失败模式、原文边界与工程注意

1. **设备不匹配是新手第一大报错**：模型在 GPU、数据在 CPU（或反过来）直接 RuntimeError。规则：模型搬一次，每个 batch 搬一次，全对齐后再算。
2. **给 CrossEntropyLoss 喂 softmax 输出**：静默产生错误梯度，不报错。同理 BCEWithLogitsLoss 喂 logits。
3. **忘 zero_grad**：梯度累加让有效学习率逐 batch 越来越大，损失振荡（0.3 算例二）。
4. **评估忘 model.eval()/no_grad**：Dropout、BatchNorm 行为不对，测试准确率每次不同；且白白建图费内存。
5. **view 与 contiguous**：`view()` 对非连续内存报错，改用 `reshape()`。
6. **混合精度的 API 版本**：原课用 `from torch.amp import autocast, GradScaler`，这是较新版本的推荐写法（旧版为 `torch.cuda.amp`）；`autocast(device_type="cuda")` 只对 CUDA 有意义，CPU 上收益有限（补充）。
7. **DataLoader 多进程在 Windows 的坑**（补充，原课未提）：`num_workers>0` 在 Windows 上要求入口有 `if __name__ == "__main__":` 保护，否则子进程递归启动报错；本课 Build It 未用多进程，不受影响。
8. **速度数字的边界**：500 倍、6 小时 ResNet-50、97.8% 等均为原课参考，随硬件与版本浮动。
9. **torch.save 只存权重**：结构变化后 `load_state_dict` 会因键名对不上而失败，这是特性不是缺陷——它逼你显式管理结构。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节说明：本课产出两份产物：

- `outputs/prompt-pytorch-debugger.md`——一份用于诊断常见 PyTorch 训练失败的提示词。
- `outputs/skill-pytorch-patterns.md`——一份关于 PyTorch 训练模式的技能参考文档。

（补充，改写自原课 Ship It 的两个产物——调试提示词与训练模式速查）

~~~markdown
检查 PyTorch 训练脚本：模型、数据、损失是否都在同一 device；损失函数输入是否为 logits（CrossEntropyLoss/BCEWithLogitsLoss 不吃概率）；每批是否恰好一次 zero_grad；评估是否 model.eval()+torch.no_grad()；保存的是否为 state_dict；若用 GPU，是否报告了吞吐（样本/秒）而不只是准确率；引用的任何速度与准确率数字注明来源与硬件。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 完整题面翻译（原文未标难度，以下难度为自评难度）：

1. （自评难度：Easy）**加入批归一化（batch normalization）。** 在每一个线性层之后（激活函数之前）插入 `nn.BatchNorm1d`。比较它与纯 Dropout 版本的测试准确率和训练速度。批归一化应当在更少的 epoch 内达到 98%+（原课参考）。
2. （自评难度：Medium）**实现一个学习率探查器（learning rate finder）。** 用从 `1e-7` 指数增长到 `1.0` 的学习率训练一个 epoch。画出损失随学习率变化的曲线。最优学习率位于损失开始爬升之前。用它为 MNIST 模型挑一个更好的学习率。
3. （自评难度：Medium）**移植到 GPU 并使用混合精度。** 在训练循环中加入 `torch.amp.autocast` 和 `GradScaler`。测量 GPU 上开启与关闭混合精度时的吞吐量（样本/秒）。在 A100 上预期约 2 倍加速（原课参考）。
4. （自评难度：Easy-Medium）**构建自定义 `Dataset`。** 下载 Fashion-MNIST（格式与 MNIST 相同，但内容是衣物图像）。实现一个带 `__getitem__` 和 `__len__` 的 `FashionMNISTDataset(Dataset)` 类。训练同一个 MLP 并比较准确率。Fashion-MNIST 更难——预期约 88% 对约 98%（原课参考）。
5. （自评难度：Easy-Medium）**将 Adam 替换为 SGD＋动量。** 使用 `SGD(params, lr=0.01, momentum=0.9)` 训练，比较收敛曲线。再加入 `CosineAnnealingLR` 调度器，观察到第 10 个 epoch 时 SGD 能否追上 Adam。

（补充，既有简版与验收标准保留）

1. 原课：加 batch normalization——每个 Linear 后（激活前）插 `nn.BatchNorm1d`，对比 dropout 版的测试准确率与训练速度；预期更少轮数达 98%+（原课参考）。验收：能给出两版的学习曲线并指出 BN 版第几轮追平 dropout 版最终精度。
2. 原课：实现学习率探查器——一个 epoch 内学习率从 1e-7 指数升到 1.0，画 loss-LR 曲线，取“损失开始爬升前”的值为最优 LR。验收：曲线能标出最陡下降段，并解释为何选在其前一档（与[第09课](<09：学习率调度——warmup与衰减策略.md>)呼应）。
3. 原课：GPU 混合精度移植——加 `torch.amp.autocast` 与 `GradScaler`，测吞吐；A100 上预期约 2 倍加速（原课参考）。验收：报告有/无混合精度的样本/秒，并说明 GradScaler 为何必要（float16 梯度可能下溢）。
4. 原课：自制 Dataset——下载 Fashion-MNIST（与 MNIST 同格式），实现 `FashionMNISTDataset(Dataset)`，训同一 MLP；Fashion-MNIST 更难，预期约 88% 对 98%（原课参考）。验收：`__len__`、`__getitem__` 齐备，能说明二者准确率差异来自任务难度。
5. 原课：把 Adam 换成 `SGD(lr=0.01, momentum=0.9)`，比较收敛曲线，再加 `CosineAnnealingLR` 看 SGD 到第 10 轮能否追上 Adam。验收：两条曲线同一张图，能解释动量+调度如何弥补自适应优化器的起步优势。

## 十、术语与完成标准

原课 Key Terms 表（共 10 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 张量（Tensor） | “多维数组” | 带类型、感知设备的数组，且每次运算都内置自动微分支持 |
| 自动微分（Autograd） | “自动反向传播” | 一种磁带式系统：前向传播时记录运算，随后倒着回放以计算精确梯度 |
| `nn.Module` | “一个层” | 任意可微计算块的基类——自动注册参数、支持嵌套、管理 train/eval 模式 |
| `state_dict` | “模型权重” | 将参数名映射到张量的有序字典（OrderedDict）——已训练模型的可移植、可序列化表示 |
| `.backward()` | “算梯度” | 反向遍历计算图，为每一个 `requires_grad=True` 的叶子张量计算并累加梯度 |
| `.to(device)` | “搬到 GPU” | 递归地把所有参数和缓冲区搬运到指定设备（CPU、CUDA、MPS） |
| `DataLoader` | “数据管线” | 从 `Dataset` 取数并负责分批、打乱以及可选并行加载的迭代器 |
| 混合精度（Mixed precision） | “用 float16” | 前向/反向用 float16 提速，同时保留 float32 主权重以维持数值稳定 |
| 即时执行（Eager execution） | “立刻运行” | 调用运算时立即执行，而非推迟到后续编译步骤——PyTorch 区别于 TF 1.x 的核心设计选择 |
| `zero_grad` | “重置梯度” | 在下一次反向传播前将所有参数梯度清零，因为 PyTorch 默认累加梯度 |

（补充，既有精简汇总保留）

张量（tensor）：带形状/dtype/device 的多维数组，操作可被 autograd 记账；自动微分（autograd）：磁带式记录前向、`.backward()` 反向回放求精确梯度；nn.Module：可微计算块基类，自动注册参数、支持嵌套、区分 train/eval；state_dict：参数名到张量的有序字典，可序列化的模型存档；.backward()：反向遍历计算图为所有 require_grad 叶子累积梯度；.to(device)：递归搬运参数与缓冲；DataLoader：分批、打乱、并行取数的迭代器；混合精度：float16 前向/反向+float32 主权重；即时执行：调用即执行，PyTorch 对 TF1.x 静态图的根本区别；zero_grad：清零梯度（默认累加机制的配套动作）。

完成检查：

- 能手推 0.3 算例一（tape 如何算出 12）并说出 x.grad 为何是 [12, 18]。
- 能解释三条 autograd 法则各自防住什么坑。
- 能背写批内五步并说出每步对应迷你框架的哪个零件。
- 能算出 784→256→128→10 的参数量 235,146。
- 能说出 CrossEntropyLoss 喂 softmax 后果与原因。
- 能说出 eval() 与 no_grad() 的分工。

## 十一、验证范围与来源许可

原课 Build It 共 4 个分段，代码逐字转录嵌入本篇（仅添加块首中文说明行，未改代码本体）；4.1 缺失的 `data = f.read()` 以“（核对：…）”形式显式标注而非悄悄补入。概念节的 autograd、MLP、训练循环、调度器等短代码同样保留原样。原课页面未展示运行输出，本篇所有性能数字（500 倍、97.8%、30 秒等）均标为原课参考；“可手算预期”数值与 0.3 节算例一致可手工复核。本次未执行训练、未下载 MNIST；正文 python 代码块已抽出为临时文件做 `ast.parse` 静态语法检查，结果见下。

验证记录（2026-11-06）：
- 课程页抓取一次成功，内容以课程页为准整理。
- 正文 python 代码块全部通过 `ast.parse` 静态语法检查（4.1 的缺失变量属原课代码问题，语法本身合法，已标注）。
- 未做：实际训练 MNIST、GPU/混合精度实验、与迷你框架的速度对比。

2026-12-25 重写记录：按「原文完整翻译＋补充，只多不少」规范重写本篇。补齐的原文内容：篇首原文一句话导语与元信息（类型／语言／前置／时长）；一节 The Problem 五段逐句翻译与 Learning Objectives 四条；2.1 为什么 PyTorch 赢了四段逐句翻译；2.2 张量创建／设备搬运／重塑三个原文代码块与完整 4 行 dtype 表；2.3 磁带式微分说明、autograd 计算图与三条法则列表；2.4 完整 8 行积木模块表（补齐遗漏的 `nn.GELU()`）；2.5 完整 5 行损失表（补齐遗漏的 `nn.CTCLoss()`）与 4 行优化器表；2.6 训练循环图与五行走天下收尾句；2.7 `MNISTDataset`/`DataLoader` 原文代码块与 `num_workers=4` 说明；2.8 GPU 搬运与混合精度（`autocast`/`GradScaler`）三个原文代码块；2.9 完整 9 行三框架对照表（补齐“生态”与“学习曲线”）及 `dropout-mask` 插图文字提及；四节 Build It 各步原文导语与说明，并在 4.1 补入仓库正本 `docs/en.md` 含 `data = f.read()` 的版本与旧抓取版并存；六节 Use It 完整 7 行迁移对照表（补齐 GPU 与 autograd 两行）、保存与调度原文说明（补齐 `ExponentialLR`）；八节 Ship It 两个产出文件说明；九节 5 道练习完整题面（标“自评难度”）；十节完整 3 列 10 行 Key Terms 表；十一节 4 条 Further Reading 中译。图：译入并按本库三色 Mermaid 规范重画 2 张图（2.3 autograd 计算图、2.6 训练循环图，其中 2.6 原文为 `sequenceDiagram`，按三色规范重画为循环流程图并附说明），另文字提及 `dropout-mask` 插图 1 处。公式与解读：2 处（2.3 `y = x^2 + 3x` 求导式、4.2 三层 MLP 参数量式，各附“公式解读：”），另对有向无环图、内存连续、LogSoftmax+NLLLoss、ROCm/MPS、锁页内存等概念作简短“（补充）”说明。勘误 3 处：① 篇首来源行按规范补全原文导语与元信息；② 九节既有练习 4 笔误 `Fasion-MNIST` 改为 `Fashion-MNIST`；③ 十节完成检查第 3 条重复词“对应对应迷你框架”改为“对应迷你框架”。小节编号 2.1–2.9 与原文 Concept 顺序完全一致，未重排，交叉引用全部有效。既有代码块全部逐字零改动保留，既有补充内容零删减；本次未运行代码，历史验证记录（2026-11-06）原样保留。

原文 Further Reading 部分的中译：

- Paszke 等，《PyTorch: An Imperative Style, High-Performance Deep Learning Library》（2019）——阐述 PyTorch 设计权衡的原始论文。
- [PyTorch Tutorials: Learning PyTorch with Examples](https://pytorch.org/tutorials/beginner/pytorch_with_examples.html)——从张量到 `nn.Module` 的官方学习路径。
- [PyTorch Performance Tuning Guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)——混合精度、DataLoader 多进程、锁页内存（pinned memory，补充：操作系统不会换出到磁盘的固定主机内存，可加速 CPU 到 GPU 的异步拷贝）及其他生产级优化指南。
- [Horace He, Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html)——解析 GPU 训练为何快，附带面向 PyTorch 的优化策略。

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
