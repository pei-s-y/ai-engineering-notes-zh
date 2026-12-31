# 18：开放词汇视觉——CLIP

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/18-open-vocab-clip) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/18-open-vocab-clip/docs/en.md)。原题：Open-Vocabulary Vision — CLIP。原文一句话导语：“同时训练一个图像编码器和一个文本编码器，让配对的（图像，文字说明）落在共享空间里的同一个点。这就是全部技巧。”原文元信息：类型 Build＋Use；语言 Python；前置本阶段[第14课](<14：视觉Transformer（ViT）.md>)（ViT）与[第17课](<17：自监督视觉——SimCLR、DINO与MAE.md>)（自监督视觉）；时长约 45 分钟。

## 零、初学者先读：让图像和文字住进同一个坐标系

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要先有[第14课](<14：视觉Transformer（ViT）.md>)的 ViT 直觉；[第17课](<17：自监督视觉——SimCLR、DINO与MAE.md>)（自监督视觉）的“不靠人工标签学表示”思想有助于理解本课，但没有它也能读懂。

### 0.1 先理解这一课在做什么

普通分类器出厂时就定死了类别表：ImageNet 模型只认那 1000 个词，想加一类就得标注数据、重训分类头。CLIP 的做法完全不同：同时训练一个图像编码器和一个文本编码器，把配对的（图像，文字说明）拉到共享嵌入空间的同一个点、把不配对的推开。训练好后，一个“类别”就是一句话——把“一张狗的照片”编码成一个向量，跟图像向量比谁近就分给谁。加新类别不需要重训，只需要写一句新的话。这就是零样本分类，也是 2026 年几乎所有现代视觉系统的共同起点。

### 0.2 本课术语先翻成白话

- 开放词汇（open-vocabulary）＝类别表不限死，推理时用自然语言现场描述类别
- 封闭词汇（closed-vocabulary）＝分类头固定 N 类，加类要标注＋重训
- 双塔（two-tower）＝图像、文本各一个编码器，输出同一维度，俗称“双编码器”
- 共享嵌入空间（shared embedding space）＝图像和文字都被映射进来的同一个坐标系
- 余弦相似度（cosine similarity）＝向量都归一化后做点积，衡量方向多一致
- 对比损失（contrastive loss）＝拉近配对样本、推远错配样本的训练目标
- 温度（temperature，τ／logit_scale）＝softmax 之前乘在相似度上的缩放系数，可学习
- 零样本分类（zero-shot classification）＝不做任何任务专项训练，只用文字描述类别就分类
- 提示模板（prompt template）＝“a photo of a {}”这类把类名包起来的句子
- SigLIP＝把 CLIP 的 softmax 换成逐对 sigmoid 损失的改进版
- OpenCLIP＝社区在 LAION 数据上复现训练的 CLIP 家族，开源管线默认
- VLM（视觉语言模型）＝CLIP 家族视觉编码器＋LLM，能回答关于图像的问题
- 图像检索（image retrieval）＝把图库全部编码成向量，再用文字或图查询最近邻

### 0.3 用小数字走一遍

一个 batch 只有 N＝2 对样本，嵌入都已在二维单位圆上（此时余弦相似度就是点积）。先取教学用的缩放系数 logit_scale＝1（真实 CLIP 约 14.29，见 0.4）。

配对对齐的情形：图像嵌入 img₁＝(1, 0)、img₂＝(0, 1)，文本嵌入 txt₁＝(1, 0)、txt₂＝(0, 1)，第 j 张图与第 j 句话配对。

~~~text
相似度矩阵 sim ＝ [[1, 0],
              [0, 1]]
行 0 的 softmax：[e/(1+e), 1/(1+e)] ＝ [0.7311, 0.2689]
行 0 的交叉熵：−ln(0.7311) ＝ ln(1+e) − 1 ＝ 0.3133
行 1 与行 0 对称，同为 0.3133
sim 为对称阵，转置后损失不变 → 总损失 ＝ (0.3133 ＋ 0.3133)/2 ＝ 0.3133
~~~

完全错配的情形：把两句文字说明对调，txt₁＝(0, 1)、txt₂＝(1, 0)。

~~~text
sim ＝ [[0, 1],
    [1, 0]]
行 0 的 softmax：[1/(1+e), e/(1+e)] ＝ [0.2689, 0.7311]
行 0 的交叉熵：−ln(0.2689) ＝ ln(1+e) ＝ 1.3133
总损失 ＝ 1.3133
~~~

两个数字正好相差 1：把“该赢的 logit”从 0 换到 1，交叉熵恰好移动这个差值（ln e＝1）——可作手算自检。再看真实 CLIP 尺度的温度 τ＝0.07（即 logit_scale＝1/0.07≈14.2857）：对齐时行 logits 为 [14.29, 0]，交叉熵＝ln(1+e^−14.29)≈6×10⁻⁷≈0；错配时为 [0, 14.29]，交叉熵＝ln(1+e^14.29)≈14.29。温度小把 logits 拉开，softmax 变尖：配对几乎零损失、错匹配被罚到约 14.29——这正是“τ 小＝更自信”的数字版（原文警告：太尖有训练不稳定风险，见第七节第 2 条）。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按原课顺序读四个部分：第 1 步 `TwoTower` 类（两个小 MLP 投影塔＋可学习温度 logit_scale，初值 2.6592＝ln(1/0.07)）→ 第 2 步 `clip_loss`（N×N 相似度矩阵＋对称交叉熵）→ 第 3 步 `zero_shot_classify`（编码类别提示、算相似度、取 argmax）→ 第 4 步随机初始化的健全性检查（损失应接近 ln 8≈2.08）。核心数据结构：两塔输出都是 (N, 64) 的已归一化张量；类别侧是每类一个平均文本嵌入 (C, 64)。原文缺口：第 2～4 步依赖第 1 步的 import 与 `TwoTower` 定义，单独粘贴会 NameError，第五节补单文件入口；原文未给依赖安装命令。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么 CLIP 加一个新类别不需要重训？

**参考答案：** 类别只以文字形式存在。推理时把新类别的提示句编码成文本嵌入，与图像嵌入比余弦相似度取最大即可；模型参数一个都不动。传统分类器的类别表固化在分类头里，这是两者的本质区别。

**问题2：** 温度 τ 调小会发生什么？风险是什么？

**参考答案：** logits 被统一放大，softmax 变尖：配对损失趋近 0、错配惩罚大幅加重（0.3 节数字：0.313→≈0、1.313→≈14.29）。风险是训练不稳定——原文明确警告“更自信但有不稳定风险”；τ 通常做成可学习标量，初值 0.07。

**问题3：** CLIP 与 SigLIP 的损失差在哪一句？

**参考答案：** CLIP 对相似度矩阵每一行做 softmax（batch 内互斥竞争，依赖 batch 级归一化，实践上要大 batch）；SigLIP 对每个（图，文）对独立算 sigmoid 损失，去掉了 batch 级归一化，小 batch 训练更好、同等数据下追平或超过 CLIP。

能答上这三问，再看下面的公式与代码就顺了。

---

## 一、这一课解决什么问题？

传统分类器是封闭词汇的：一个 1000 类的 ImageNet 模型只能预测那 1000 个标签。每个新类别都需要标注数据和重训的分类头。

CLIP（Radford 等，OpenAI 2021）表明：在从网上抓取的 4 亿（图像，文字说明）对上训练，能产出一个推理时可分类进任意类别集合、且这些类别完全用自然语言描述的模型。你给它一个新类的方式就是写一句话。

这种能力——零样本迁移——正是如今每个现代视觉系统都从 CLIP 家族检查点起步的原因。检测（Grounding DINO、OWL-ViT）、分割（CLIPSeg、SAM）、检索、内容审核、VLM、文生图，全都建立在 CLIP 式联合嵌入之上。

原课学习目标（Learning Objectives）的翻译：

- 解释 CLIP 的双塔架构与对比训练目标。
- 用预训练 CLIP（或 SigLIP）做零样本分类，无需任何任务专项训练。
- 从零实现零样本分类：编码类别提示、计算余弦相似度、取 argmax。
- 区分 CLIP、SigLIP、OpenCLIP 与 LLaVA／LLaMA 视觉模型——2026 年各自是干什么的。

原文的概念总结句：“一旦你有了共享嵌入空间，每个视觉＋语言任务都变成一次距离计算。”（见 2.5 节）

## 二、核心概念与推导

### 2.1 双塔

原文用一张图给出双塔结构：

```mermaid
flowchart LR
    IMG["图像"] --> IENC["图像编码器<br/>（ViT-L/14）"] --> IEMB["图像嵌入<br/>（1024 维）"]
    TXT["文字说明"] --> TENC["文本编码器<br/>（transformer）"] --> TEMB["文本嵌入<br/>（1024 维）"]
    IEMB --> SIM["余弦相似度"]
    TEMB --> SIM

    classDef dataFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef encFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class IMG,TXT,IEMB,TEMB dataFill
    class IENC,TENC encFill
    class SIM outFill
```

（对应原文 mermaid 图翻译重画：蓝色＝输入与两路嵌入，黄色＝两个编码器（塔），绿色＝汇合处的余弦相似度。）读图说明：图像和文字各走一条独立的编码“塔”，输出落到同一维度（1024），最后在绿色节点汇合算余弦相似度——两塔之间没有交互，交互只发生在最后的相似度上。

两个编码器的末端都是一个线性投影，投到相同的嵌入维度（CLIP-B/32 是 512，CLIP-L/14 是 1024）。做 L2 归一化，然后计算余弦相似度。

### 2.2 训练目标

给定一个 batch 的 $N$ 个（图像，文字说明）对，构造一个 $N \times N$ 的相似度矩阵。训练两个编码器，让对角线（配对样本）相似度高、非对角线（错配样本）相似度低。

原文此处用一段伪代码给出损失（逐字转录）：

~~~text
sim_matrix = image_embeddings @ text_embeddings.T / tau

loss_i2t = cross_entropy(sim_matrix,       targets=arange(N))
loss_t2i = cross_entropy(sim_matrix.T,     targets=arange(N))
loss = (loss_i2t + loss_t2i) / 2
~~~

核对（补充）：`image_embeddings @ text_embeddings.T` 是 $N \times N$ 矩阵，第 i 行第 j 列＝第 i 张图与第 j 句话的相似度再除以 τ；对角线索引恰好是 arange(N)＝[0, 1, …, N−1]，所以交叉熵的“正确答案”就是各自配对的位置。

损失是对称的，因为图到文、文到图两个方向的检索都应该能用。`tau`（温度）通常作为标量参数学习得到，初始化为 0.07。

### 2.3 SigLIP：更好的损失

SigLIP（Zhai 等，2023）把 softmax 换成了逐对的 sigmoid：

$$\begin{aligned}
\text{loss} &= \mathop{\mathrm{mean}}\limits_{\text{所有样本对}} \log\left(1 + \exp(-y_{ij} \cdot \text{sim}_{ij})\right) \\
y_{ij} &= \begin{cases} +1 & \text{配对时} \\ -1 & \text{否则} \end{cases}
\end{aligned}$$

公式解读：mean 的下标是“所有样本对”——不只对角线上的 N 个配对，而是 batch 里全部 $N \times N$ 个（i, j）组合一视同仁地平均。$y_{ij}$ 是每个对的标签：配对为 ＋1、不配对为 −1。对单个对来说，$\log(1+\exp(-y_{ij}\cdot\text{sim}_{ij}))$ 正是逻辑回归式的对数损失：配对（y＝＋1）时 sim 越大损失越小，错配（y＝−1）时 sim 越小（越负）损失越小——把配对拉近、错配推开。关键差别在于每个对独立计算，没有任何“一行内部比大小”的结构。

逐对的损失去掉了 CLIP 所要求的 batch 级归一化。SigLIP 在小 batch 下训练更好，并且在同等数据量下追平或超过 CLIP。

### 2.4 零样本分类

给定一个训练好的 CLIP：

1. 对每个类别，组一个提示（prompt）：“a photo of a {class}”（“一张{类别}的照片”）。
2. 用文本编码器编码所有类别提示 → `T`，形状 (C, d)。
3. 编码测试图像 → `I`，形状 (1, d)。
4. 相似度 ＝ `I @ T.T`，形状 (1, C)。
5. 取 argmax → 预测的类别。

提示工程是有用的。OpenAI 为 ImageNet 发布了 80 个提示模板（“a photo of a {}”“a blurry photo of a {}”“a sketch of a {}”等）。把每个类在全部模板下的嵌入取平均，能带来额外 1–3% 的 top-1 准确率（原课参考）。

### 2.5 2026 年 CLIP 式模型用在哪里

- 零样本分类——直接使用。
- 图像检索——把所有图像编码一次，推理时嵌入查询。
- 文本条件检测——Grounding DINO、OWL-ViT 把一个 CLIP 文本塔包进检测器。
- 文本条件分割——CLIPSeg；SAM 通过 CLIP 接受文本提示输入。
- VLM——LLaVA、Qwen-VL、InternVL 把 CLIP 家族视觉编码器接进 LLM。
- 文生图——Stable Diffusion、DALL-E 3 以 CLIP 文本嵌入为条件（参见[第11课](<11：Stable Diffusion——架构与微调.md>)的交叉注意力条件机制，补充链接）。

一旦你有了共享嵌入空间，每个视觉＋语言任务都变成一次距离计算。

原文此处配有名为 clip-contrastive 的插图（本笔记未收录原图）。

## 三、操作前准备

前置：本阶段[第14课](<14：视觉Transformer（ViT）.md>)（ViT）的 Transformer 编码器结构、[第17课](<17：自监督视觉——SimCLR、DINO与MAE.md>)（自监督视觉）的“不靠标签学表示”思想。运行环境：Windows／WSL 均可，Python 3.10＋。

依赖（按原文 import 列）：Build It 全部代码只需要 torch（`torch`、`torch.nn`、`torch.nn.functional`）；Use It 另需 `open_clip` 与 `PIL.Image`（Pillow）。原文未给出安装命令；对应的 pip 包名为 torch、open-clip-torch、Pillow（补充，安装命令按 pip 官方文档执行）。

原文缺口（补充）：第 2～4 步的代码块依赖第 1 步块里的 import 与 `TwoTower` 定义，单独粘贴会 NameError——第五节给出按顺序合并的单文件入口。先激活你已有的 Python 虚拟环境；本次整理未安装任何依赖、未下载任何模型权重。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 4 步。以下代码逐字转录（首行为新增的中文说明，其余未改逻辑）。

### 4.1 第 1 步：一个极小的双塔模型

原文导语：“真实的 CLIP 是 ViT＋transformer。本课的塔是架在预提取特征上的小 MLP，这样训练信号在 CPU 上也看得见。”两个投影、共享维度输出、可学习温度——与真实 CLIP API 形状相同。温度初值 2.6592 即 ln(1/0.07)（代码内注释原文如此）。

~~~python
# 本块中文说明：架在预提取特征上的小型双塔模型（含可学习温度）。
import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTower(nn.Module):
    def __init__(self, img_in=128, txt_in=64, emb=64):
        super().__init__()
        self.image_proj = nn.Sequential(nn.Linear(img_in, 128), nn.ReLU(), nn.Linear(128, emb))
        self.text_proj = nn.Sequential(nn.Linear(txt_in, 128), nn.ReLU(), nn.Linear(128, emb))
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)  # ln(1/0.07)

    def forward(self, img_feats, txt_feats):
        i = F.normalize(self.image_proj(img_feats), dim=-1)
        t = F.normalize(self.text_proj(txt_feats), dim=-1)
        return i, t, self.logit_scale.exp()
~~~

### 4.2 第 2 步：对比损失

原文导语只有代码加一句：“对称。更高的 logit_scale＝更尖的 softmax＝更自信，但有不稳定的风险。”

~~~python
# 本块中文说明：对称的 CLIP 对比损失（双向交叉熵取平均）。
def clip_loss(image_emb, text_emb, logit_scale):
    N = image_emb.size(0)
    sim = logit_scale * image_emb @ text_emb.T
    targets = torch.arange(N, device=sim.device)
    l_i = F.cross_entropy(sim, targets)
    l_t = F.cross_entropy(sim.T, targets)
    return (l_i + l_t) / 2
~~~

### 4.3 第 3 步：零样本分类器

原文导语：“每步一行。这正是用生产级 CLIP 检查点时的零样本流程。”注意 docstring 里写明 `class_text_feats` 是“每类一个平均后的嵌入”（对应 2.4 的模板平均）。

~~~python
# 本块中文说明：零样本分类——图像嵌入与类别文本嵌入比相似度取 argmax。
@torch.no_grad()
def zero_shot_classify(model, image_feats, class_text_feats, class_names):
    """
    image_feats:      (N, img_in)
    class_text_feats: (C, txt_in)   one averaged embedding per class
    """
    i = F.normalize(model.image_proj(image_feats), dim=-1)
    t = F.normalize(model.text_proj(class_text_feats), dim=-1)
    sim = i @ t.T
    pred = sim.argmax(dim=-1)
    return [class_names[p] for p in pred.tolist()]
~~~

### 4.4 第 4 步：健全性检查

原文导语：“对随机初始化的模型，损失应接近 log(N)＝log(8)＝2.08——还没学到任何结构时对称交叉熵的目标值。”（原课参考数字；精确值需实际运行核对。）

~~~python
# 本块中文说明：随机初始化模型的健全性检查（损失应接近 ln 8）。
torch.manual_seed(0)
model = TwoTower()

img = torch.randn(8, 128)
txt = torch.randn(8, 64)
i, t, scale = model(img, txt)
loss = clip_loss(i, t, scale)
print(f"batch size: {i.size(0)}   loss: {loss.item():.3f}")
~~~

## 五、把代码运行起来：补充入口与检查

原文第 2～4 步依赖第 1 步的 import 与定义；把第四节四个块按顺序放进同一文件即可运行。下面是补充的最小入口与可手算断言（补充；本次未运行任何代码，数值以实际运行为准）：

~~~python
# 本块中文说明：补充的最小入口与可手算断言（接第四节四个块之后）。
torch.manual_seed(0)
model = TwoTower()
i, t, scale = model(torch.randn(8, 128), torch.randn(8, 64))

# 第 1 步断言：两塔输出同维（emb=64），且 F.normalize 后每行是单位向量（按定义成立）。
assert i.size() == (8, 64) and t.size() == (8, 64)
assert torch.allclose(i.norm(dim=-1), torch.ones(8), atol=1e-5)
assert torch.allclose(t.norm(dim=-1), torch.ones(8), atol=1e-5)
# 可手算预期：scale = exp(2.6592) ≈ 1/0.07 ≈ 14.2857（2.6592 是舍入值，误差约 0.0009）。
assert abs(scale.item() - 1 / 0.07) < 1e-2

# 第 2 步断言：手工构造正交嵌入，损失可手算（对照 0.3 节）。
img_e = torch.eye(2)
txt_e = torch.eye(2)
# 可手算预期：配对对齐时对角线 logits=14.2857、其余 0 → 每行交叉熵=ln(1+e^-14.29)≈6e-7。
assert clip_loss(img_e, txt_e, torch.tensor(14.2857)) < 1e-5
txt_swapped = txt_e.flip(0)
# 可手算预期：完全错配时每行交叉熵=ln(1+e^14.29)≈14.2857。
loss_swap = clip_loss(img_e, txt_swapped, torch.tensor(14.2857))
assert abs(loss_swap.item() - 14.2857) < 1e-3
# 可手算预期：scale=1 的教学值，配对损失=ln(1+e)-1≈0.3133、错配损失=ln(1+e)≈1.3133。
assert abs(clip_loss(img_e, txt_e, torch.tensor(1.0)).item() - 0.3133) < 1e-3
assert abs(clip_loss(img_e, txt_swapped, torch.tensor(1.0)).item() - 1.3133) < 1e-3
# 随机初始化 + N=8：损失应接近 ln 8≈2.079（原文第 4 步预期，原课参考）；精确值需实际运行核对。

# 第 3 步断言：用恒等投影的桩模型做零样本分类，结果可手算。
class StubTower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.image_proj = torch.nn.Identity()
        self.text_proj = torch.nn.Identity()

names = ["狗", "猫", "车"]
text_feats = torch.tensor([[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 2.0]])
# 可手算预期：三行文本归一化后均为单位向量；图像 (3,0,0) 归一化为 (1,0,0) 与“狗”同向 → 预测“狗”。
assert zero_shot_classify(StubTower(), torch.tensor([[3.0, 0.0, 0.0]]), text_feats, names) == ["狗"]
assert zero_shot_classify(StubTower(), torch.tensor([[0.0, 0.1, 0.0]]), text_feats, names) == ["猫"]
~~~

补充检查方法：对真实随机模型跑第 4 步，看损失是否落在 ln 8＝2.079 附近（原课参考 2.08）；若手头有预提取特征，可用第 1、2 步做几轮梯度下降，观察损失是否从 ≈ln N 单调下降——那是“对角线结构被学出来”的信号（补充）。

## 六、Use It：使用现成工具

原文：“OpenCLIP 是 2026 年社区的默认选择：”

~~~python
# 本块中文说明：OpenCLIP 预训练模型的零样本分类（原文示例）。
import open_clip
import torch
from PIL import Image

model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")

image = preprocess(Image.open("dog.jpg")).unsqueeze(0)
text = tokenizer(["a photo of a dog", "a photo of a cat", "a photo of a car"])

with torch.no_grad():
    image_features = model.encode_image(image)
    text_features = model.encode_text(text)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)

print(probs)
~~~

原文接着说：“SigLIP 更新、在更小规模上训练得更好，新项目优先选它：`google/siglip-base-patch16-224`。Hugging Face 两者都提供。”

核对声明（补充）：`"dog.jpg"` 是原文示例文件名，原课未提供该图片，运行前需自备；`pretrained="laion2b_s34b_b79k"` 首次运行会下载权重（本次未下载）；示例中固定的 `100.0` 缩放对应 CLIP 论文的做法（温度上限 100），与第 1 步可学习 logit_scale 思路一致。`probs` 的具体数值原文未给出，需实际运行核对。

## 七、失败模式、原文边界与工程注意

1. 封闭词汇头的改类成本是本课的出发点：每加一类都要标注数据＋重训分类头（原文 Problem）。
2. logit_scale／τ 不是越大越好：更高的 logit_scale＝更尖的 softmax＝更自信，但有训练不稳定的风险（原文第 2 步明示）。
3. CLIP 的 softmax 损失带 batch 级归一化：实践上要大 batch 才训得好；小 batch 场景应改用逐对 sigmoid 的 SigLIP（原文 2.3 节）。
4. 提示模板真实影响精度：80 模板平均比单模板多 1–3% top-1（原文 2.4 节，原课参考）；模板应与目标领域匹配——通用照片模板用在医学影像上未必合适（补充）。
5. 零样本不等于高精度：OpenCLIP ViT-B/32 在 CIFAR-10 上零样本约 85–90%（原文练习 1，原课参考），低于在该数据集上训练过的分类器；它换来的自由是“不用任何标注”。
6. 本课 TwoTower 是教学玩具：真实 CLIP 是 ViT＋transformer，本课用预提取特征上的小 MLP 只是为了让训练信号在 CPU 上可见（原文第 1 步明示），不要把玩具的训练数值当成 CLIP 的行为。
7. 预训练数据来自网络抓取：4 亿（图像，文字说明）对里的偏见、错配与噪声都会进嵌入，下游零样本行为可能带同样偏差（补充）。
8. `zero_shot_classify` 的 `class_text_feats` 必须是“每类一个（模板平均后的）嵌入”：喂成原始单模板嵌入虽也能跑，但白白丢掉 1–3% 精度（原文 docstring 与 2.4 节，此处合并提醒）。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 产出两个文件：

- `outputs/prompt-zero-shot-class-picker.md`——一个提示词（prompt）：给定类别列表与领域，为零样本 CLIP 设计类别模板。
- `outputs/skill-image-text-retriever.md`——一个技能（skill）：用任意 CLIP 检查点建图像嵌入索引，支持以文搜图与以图搜图。

对应的中文检查模板（补充）：

~~~markdown
检查 CLIP 零样本系统：写明用的检查点（CLIP／SigLIP／OpenCLIP，权重来源）与预处理是否与该检查点配套；写明提示模板集合（单模板还是多模板平均）与嵌入是否做了 L2 归一化；报告温度／logit_scale 的来源（可学习终值还是硬编码）；检索场景写明索引规模、相似度度量与 recall@k 的测量方法；所有未实际运行的精度数字标为参考。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 用预训练 OpenCLIP ViT-B/32 在 CIFAR-10 上配合 80 模板提示集做零样本分类。报告 top-1 准确率；应在 85–90% 左右（原课参考）。验收标准：分类只经过文本编码＋相似度＋argmax，全程无任何参数更新；top-1 落在 85–90% 区间，若明显偏离需检查预处理与归一化（补充）。
2. **（Medium）** 在同一 CIFAR-10 任务上比较单模板（“a photo of a {}”）与 80 模板平均嵌入。量化差距并解释模板为什么有帮助。验收标准：给出两种设置的 top-1 数字与差值（原课参考量级 1–3%），并用至少一句机理说明（多模板平均抹平了措辞噪声、覆盖多种成像条件）支撑结论（补充）。
3. **（Hard）** 搭一个零样本图像检索索引：用 CLIP 编码 1000 张图，建 FAISS 索引，用自然语言描述查询。对你手写的 20 条查询报告 recall@5。验收标准：索引与查询使用同一检查点与同一归一化方式；recall@5 按“前 5 个返回中含目标图”逐条统计；能举出至少一个失败查询并分析原因（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 双塔（Two-tower） | “双编码器（dual encoder）” | 图像与文本各一个编码器，末端接共享维度的投影头 |
| 零样本（Zero-shot） | “无需任务专项训练” | 推理时只靠文字描述类别即可分类；全程不碰任何标签 |
| 温度／logit_scale | “tau” | softmax 之前缩放相似度矩阵的可学习标量 |
| 提示模板（Prompt template） | “A photo of a {}” | 包住类名的自然语言外壳；平均多个模板能提升零样本准确率 |
| CLIP | “图文模型” | 2021 年的 OpenAI 模型；2026 年已是整个领域的通用词汇 |
| SigLIP | “sigmoid CLIP” | 把 softmax 换成逐对 sigmoid；小 batch 下训练更好 |
| OpenCLIP | “开源复现” | 社区在 LAION 上训练的 CLIP 变体；开源管线的生产默认 |
| VLM（视觉语言模型） | “vision-language model” | CLIP 家族编码器＋LLM，训练来回答关于图像的问题 |

完成检查：

- 能画出双塔结构并说出两塔在哪里才发生交互（只在相似度处）。
- 能手算 0.3 节的 2×2 相似度矩阵、softmax 与两种交叉熵。
- 能写出对称损失的形式并解释为什么对称（两个方向的检索都要能用）。
- 能复述零样本分类五步：提示→文本编码→图像编码→相似度→argmax。
- 能说出 CLIP 与 SigLIP 损失的一句差别，以及各自适合的 batch 规模。
- 能区分 CLIP、SigLIP、OpenCLIP、VLM 四个词各指什么。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为新笔记，按新标准从头撰写。原文内容全译情况：Learning Objectives 4 条、The Problem 3 段、The Concept 5 个小节（2.1 双塔、2.2 训练目标、2.3 SigLIP、2.4 零样本分类、2.5 2026 年用途）、Build It 4 步（4 个 python 块）、Use It（导语＋1 个 python 块＋SigLIP 收尾段）、Ship It 2 个产出、Exercises 3 题、Key Terms 8 个术语、Further Reading 4 条。译入并重画 mermaid 图 1 张（双塔结构，按本库规范改为三色 classDef；原图三个 style 语句分别给图像编码器、文本编码器、余弦相似度着色，本图将蓝黄绿对应到输入与嵌入、编码器、相似度节点）；公式粘贴与解读 1 处（2.3 SigLIP 的 math 块转为 $$ 显示公式，LaTeX 逐字保留、仅翻译其中英文注释文字，后附公式解读）；原文 1 个无语言围栏的伪代码块（2.2 损失伪代码）转为 ~~~text 逐字转录；原文行内公式 $N$、$N \times N$ 原样保留；原文 1 处 figure 引用（clip-contrastive）按原位置提及、未收录原图。原文代码块跨块依赖（第 2～4 步依赖第 1 步的 import 与 TwoTower），已在第三节声明并在第五节补单文件入口；无与原文对不上的勘误。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

静态检查结果（2026-12-29，临时脚本 p4check_18_extract.py、p4check_18_ast.py、p4check_18_quotes.py、p4check_18_headings.py 存于 `C:\Users\FTS5S40\AppData\Local\Temp\opencode`）：

- 正文 python 代码块共 6 个（原文逐字转录 5 个＋第五节补充 1 个），全部通过 `ast.parse` 静态语法检查（6/6）。
- 原文 5 个 python 块与笔记中对应块去掉首行中文说明后逐字一致（原块行数依次为 16、7、11、8、18）；原文无语言围栏的伪代码块亦逐字转录于 2.2 节 ~~~text 块。
- 围栏外（行内代码除外）未发现半角直引号与直角引号。
- 标题结构：零～十一全部在位；0.1–0.5、2.1–2.5、4.1–4.4 编号连续；mermaid 图 1 张含三色 classDef、无虚线边；$$ 公式 1 处（与原文 math 块数一致）。
- 0.3 节与第五节的手算数字（ln(1+e)＝1.3133、0.3133＝1.3133−1、e^−14.29≈6×10⁻⁷、exp(2.6592)≈14.2857）另用对数恒等式人工复核一致；本次未运行任何原文或补充 Python 代码，未下载模型。

原文 Further Reading 部分的中译：

- [CLIP: Learning Transferable Visual Models from Natural Language Supervision (Radford et al., 2021)](https://arxiv.org/abs/2103.00020)——CLIP 原始论文。
- [SigLIP: Sigmoid Loss for Language-Image Pre-Training (Zhai et al., 2023)](https://arxiv.org/abs/2303.15343)——SigLIP 原始论文。
- [OpenCLIP](https://github.com/mlfoundations/open_clip)——社区代码库。
- [Oquab et al. (2023). DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)——这篇论文，附有与 CLIP 式和 MAE 式模型的特征基准对比。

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
