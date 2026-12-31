# 19：OCR与文档理解

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/19-ocr-document-understanding) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/19-ocr-document-understanding/docs/en.md)。原题：OCR & Document Understanding。原文一句话导语：“OCR 是一条三段式流水线——检测文本框、识别字符、再排布局。每个现代 OCR 系统都在重排或合并这些阶段。”原文元信息：类型 Learn ＋ Use；语言 Python；前置本阶段第 06 课（检测）、第七阶段第 02 课（Self-Attention，自注意力）；时长约 45 分钟。

## 零、初学者先读：从图里的文字到小票上的总金额

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的原课代码与检查。需要先有[第06课](<06：目标检测——从零实现YOLO.md>)的检测框直觉与[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)的 CNN 概念；第七阶段第 02 课（Self-Attention）可以后补，读到 Donut 的解码器时再回看。

### 0.1 先理解这一课在做什么

一张小票的照片，人眼一扫就知道“总计 42.50”；计算机要拆成三步：先找到文字在哪（检测），再认出每个框里是什么字（识别），最后按人读的顺序排好、再进一步抽成字段（布局与理解）。本课把这三步各讲一遍：经典流水线怎么用 CNN＋BiLSTM＋CTC 做行识别，端到端模型怎么一步从图出 JSON，以及按任务该选哪层工具。核心动手部分是 CTC——一个让“变长输出对上变长文本”而不必逐字符标注的损失——从损失函数、贪心解码到微型 CRNN 与合成数据完整走一遍。

### 0.2 本课术语先翻成白话

- OCR（光学字符识别）＝把图片区域变成字符序列
- 文本检测（text detection）＝在图里找出逐行、逐词的四边形框（DB、EAST、CRAFT）
- 识别（recognition）＝把每个框裁出来、缩到固定高度，跑 CNN＋BiLSTM＋CTC 得到字符
- CTC（Connectionist Temporal Classification）＝不需要逐字符对齐就能训练序列模型的损失
- 空白符（blank）＝CTC 专用的“这一步不输出字符”类别，兼用来隔开重复字符
- CRNN＝CNN 特征提取＋BiLSTM＋CTC 的 2015 经典结构，今天仍在生产用
- 阅读顺序（reading order）＝把识别出的区域排成句子的顺序；拉丁语系简单，混排不简单
- 布局解析（layout parsing）＝给每个区域贴标签：标题／段落／图／表／脚注
- 键值抽取（key-value extraction）＝从表单里预测“字段名→值”的结构化对
- 端到端模型（Donut、TrOCR、VLM-OCR）＝跳过检测与布局模块，直接从图输出文本或 JSON
- CER（字符错误率）＝编辑距离÷参考文本长度，越低越好；WER 是词级版本
- 贪心解码（greedy decoding）＝每个时间步取概率最大的字符，再去掉空白、合并重复
- 束搜索（beam search）＝同时保留多条候选路径再挑最优，比贪心略准也更贵

### 0.3 用小数字走一遍

~~~text
贪心解码走一遍（原文示例）：
模型原始输出  "h h h _ _ e e l l _ l l o _ _"（15 步，_ 是空白符）
规则：连续相同只留一个；空白符一律删除。
  h h h → h；_ _ 删除；e e → e；l l → l；_ 删除；l l → l；o → o；_ _ 删除
得到 "hello"——两个 l 之间的空白符不能省，否则四个连续的 l 会合并成一个。

CTC 概率小账（数字为手算）：
T＝2 步，每步 blank 与 a 各 0.5，目标文本 "a"：
  能折叠成 "a" 的路径有 (a,a)、(a,_)、(_,a)，各 0.25 → 总概率 0.75
  损失 ＝ −ln(0.75) ≈ 0.2877

字形编码小账（第 3 步合成数据用）：
'a' 的词表下标 ＝ GLYPHS.find('a')＋1 ＝ 10＋1 ＝ 11 ＝ 0b001011
  bit 0、1、3 置位 → 3 根黑条，每根 3 行高 × 12 列宽
  一张 32×16 的白底图共 512 像素，黑条盖住 3×3×12＝108 个 → 像素总和 512−108＝404
~~~

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按原课顺序读五个部分：`ctc_loss`（一行把 PyTorch 内置 CTC 暴露出来，blank 固定下标 0）→ `greedy_ctc_decode`（先逐时间步 argmax，再去空白、合并重复）→ `TinyCRNN`（CNN 把高度压掉、把宽度当时间步，BiLSTM 建模序列）→ `GLYPHS`／`synthetic_line`／`build_batch`（合成训练数据：每个字符用六根二进制条形码把词表下标写进图里）→ 训练循环。核心数据结构：`log_probs` 是 (T, N, C) 的 log-softmax 张量；`targets` 是拼平的下标列表，配 `target_lengths` 逐样本给长度；`vocab` 是 `["_"]`＋36 个字符共 37 类。原文第 1～4 步按顺序放同一文件即可衔接（torch 导入在第 1 步、numpy 在第 3 步），单独粘贴某一块会 NameError；原文还提到仓库 `code/main.py` 跑同一循环并解码三条测试串，课程页面未展示该文件内容。

### 0.5 理解检查（含参考答案）

**问题1：** CTC 为什么要专门设一个空白符？

**参考答案：** 两个作用。一是表示“这一步不输出字符”，让模型可以在字符之间停顿；二是隔开重复字符——没有它，hello 里的两个 l 连续输出后会被合并成一个，就再也表达不出双写了。

**问题2：** 经典流水线与端到端模型各自的代价是什么？

**参考答案：** 经典流水线把任务拆成检测、识别、布局三段，每段的错误往下传、逐步累积；端到端模型（Donut、VLM-OCR）跳过了误差累积，但需要更多的数据与算力。

**问题3：** “我要一张图里的文字”和“我要这张小票的总金额”差在哪？

**参考答案：** 差两层。前者只要 OCR 本体（像素→字符）；后者还要布局解析（字符→区域）与文档理解（区域→结构化字段 invoice_total＝42.50）。工具选在第一层，后两层就得手工补规则——原文说这个差距比多数团队意识到的更大。

能答上这三问，再看下面的流水线图就顺了。

---

## 一、这一课解决什么问题？

满是文字的图像无处不在：收据、发票、证件、扫描的书籍、表单、白板、招牌、截图。从里面抽取结构化数据——不只是字符，而是“这是总金额”——是价值最高的应用视觉问题之一。

这个领域分成三层技能：

1. **OCR 本体**：把像素变成文本。
2. **布局解析**：把 OCR 输出分组成区域（标题、正文、表格、页眉）。
3. **文档理解**：从布局中抽取结构化字段（`invoice_total = $42.50`）。

每一层都有经典与现代两套做法，而“我要一张图里的文字”与“我要这张小票的总金额”之间的差距，比多数团队意识到的更大。

原课学习目标（Learning Objectives）的翻译：

- 追踪经典 OCR 流水线（检测 → 识别 → 布局）与现代端到端替代方案（Donut、Qwen-VL-OCR）。
- 为序列到序列的 OCR 训练实现 CTC（Connectionist Temporal Classification，连接时序分类）损失。
- 用 PaddleOCR 或 EasyOCR 做免训练的生产级文档解析。
- 区分 OCR、布局解析与文档理解——并按任务挑对工具。

## 二、核心概念与推导

### 2.1 经典流水线

原文用一张流程图画出经典 OCR 的完整链路（检测模型 DB、EAST、CRAFT 与第06课的通用检测器同属一族）：

```mermaid
flowchart LR
    IMG["图像"] --> DET["文本检测<br/>（DB、EAST、CRAFT）"]
    DET --> BOX["词／行<br/>边界框"]
    BOX --> CROP["逐区域裁剪"]
    CROP --> REC["识别<br/>（CRNN＋CTC）"]
    REC --> TXT["文本字符串"]
    TXT --> LAY["布局<br/>排序"]
    LAY --> OUT["按阅读顺序的文本"]
    classDef dataFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef modelFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class IMG,DET,BOX dataFill
    class CROP,REC,TXT modelFill
    class LAY,OUT outFill
```

（对应原文 mermaid 图翻译重画：蓝色＝图像输入与检测产物（图像、文本检测、边界框），黄色＝识别一段（裁剪、CRNN＋CTC 识别、文本字符串），绿色＝布局与最终输出（布局排序、按阅读顺序的文本）；原图只用 style 语句给 DET 着蓝、REC 着黄、OUT 着绿，本图按本库规范改为三色 classDef，并给其余节点补了归属，颜色语义与原图一致。）读图说明：一张图从左到右走完“检测→裁剪→识别→排序”四件事；两个黄色节点里的 CRNN＋CTC 是本课 Build It 的动手对象，最右的绿色输出才是人真正想要的阅读顺序文本。

原文随后用三条要点概括各阶段：

- **文本检测** 产出逐行或逐词的四边形。
- **识别** 把每个区域裁剪到固定高度，跑一个 CNN＋BiLSTM＋CTC 产出字符序列。
- **布局** 重建阅读顺序（拉丁语系自上而下、从左到右；阿拉伯语、日语不同）。

### 2.2 一段话讲清 CTC

OCR 识别要从固定长度的特征图产出变长的序列。CTC（Graves 等，2006）让你不需要字符级对齐就能训练这样的模型。模型在每个时间步输出一个（词表＋空白符）上的分布；CTC 损失对所有“合并重复并去掉空白符后恰好归约为目标文本”的对齐方式做边缘化。

~~~text
原始输出："h h h _ _ e e l l _ l l o _ _"
合并重复并去掉空白符后："hello"
~~~

CTC 是 CRNN 在 2015 年能跑通的原因，到 2026 年仍在训练大多数生产级 OCR 模型（原课参考）。

### 2.3 现代端到端模型

- **Donut**（Kim 等，2022）——[第14课](<14：视觉Transformer（ViT）.md>)那类 ViT 编码器＋一个文本解码器；读一张图直接输出 JSON。没有文本检测器，没有布局模块。
- **TrOCR**——ViT＋transformer 解码器，做行级 OCR。
- **Qwen-VL-OCR／InternVL**——为 OCR 任务微调的完整视觉-语言模型；2026 年在复杂文档上准确率最好（原课参考）。
- **PaddleOCR**——成熟生产包里的经典 DB＋CRNN 流水线；仍是开源主力。

端到端模型需要更多数据与算力，但跳过了多阶段流水线的误差累积。

### 2.4 布局解析

对结构化文档，跑一个布局模型（LayoutLMv3，或在 DocLayNet 数据集上训练出来的检测器）给每个区域贴标签：标题（Title）、段落（Paragraph）、图（Figure）、表（Table）、脚注（Footnote）。阅读顺序于是变成“按布局顺序遍历区域，逐个拼接”。

对表单，用**键值抽取**模型（视觉丰富的文档用 Donut，普通扫描件用 LayoutLMv3）。它们吃进图像＋检测出的文本＋位置，预测结构化的键值对。

### 2.5 评测指标

- **字符错误率（CER）**——编辑距离÷参考文本长度。越低越好。生产目标：干净扫描件上低于 2%（原课参考）。
- **词错误率（WER）**——同样的东西算在词一级。
- **结构化字段上的 F1**——键值任务用；衡量 `{invoice_total: 42.50}` 是否正确出现。
- **JSON 上的编辑距离**——端到端文档解析用；Donut 论文引入了归一化的树编辑距离。

原文此处配有名为 cv3-ctc-collapse 的插图（本笔记未收录原图）。

## 三、操作前准备

前置知识：原文要求本阶段第 06 课（检测）与第七阶段第 02 课（Self-Attention，自注意力，跨阶段课程，读到这里再回看即可）；CNN 部分可回看[第03课](<03：卷积神经网络——从LeNet到ResNet.md>)，ViT 编码器见[第14课](<14：视觉Transformer（ViT）.md>)。

运行环境：Windows 与 WSL 均可；Python 建议 3.9 以上（补充）。依赖按原文 import 列：`torch`（第 1 步）、`numpy`（第 3 步）；Use It 还需要 `transformers`；原文提到的 PaddleOCR／EasyOCR／Tesseract 未给安装命令，按需补充：

~~~bash
# 本块中文说明：补充安装本课依赖（原文未给安装命令，未执行）。
python -m pip install torch numpy transformers
# 如需复现 Use It 的三条生产路径，另行按需安装：
# python -m pip install paddleocr easyocr pytesseract
~~~

先激活你已有的 Python 虚拟环境；Use It 的 Donut 权重与 PaddleOCR 模型都需联网下载，离线环境需预先缓存。下文安装命令只供你按需执行，本次没有替你安装、下载模型或运行任何代码。

原文缺的导入声明（供第五节呼应）：第 1～4 步按顺序放同一文件可以衔接——`torch`、`torch.nn`、`torch.nn.functional` 在第 1 步导入，`numpy` 在第 3 步导入，第 4 步用到的 `TinyCRNN`（第 2 步）、`build_batch`／`vocab`（第 3 步）、`ctc_loss`（第 1 步）都在前面的块里；各块单独粘贴会 NameError。Use It 的 transformers 导入在块内自带。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 4 个步骤、4 个 python 代码块。以下代码逐字转录（块之间的导入与顺序依赖见第三节，补齐方式见第五节）。

### 4.1 第 1 步：CTC 损失＋贪心解码

原文此步的说明在代码块之后。`ctc_loss` 只是给 PyTorch 内置的 `F.ctc_loss` 包了一层，把空白符固定在下标 0、对批取平均、把无穷损失归零；`greedy_ctc_decode` 先对每个时间步取 argmax，再按 2.2 节的规则去掉空白、合并重复。

~~~python
# 本块中文说明：CTC 损失包装与贪心解码器。
import torch
import torch.nn as nn
import torch.nn.functional as F


def ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0):
    """
    log_probs:      (T, N, C) log-softmax over vocab including blank at index 0
    targets:        (N, S) int targets (no blanks)
    input_lengths:  (N,) per-sample time steps used
    target_lengths: (N,) per-sample target length
    """
    return F.ctc_loss(log_probs, targets, input_lengths, target_lengths,
                      blank=blank, reduction="mean", zero_infinity=True)


def greedy_ctc_decode(log_probs, blank=0):
    """
    log_probs: (T, N, C) log-softmax
    returns: list of index sequences (blanks removed, repeats merged)
    """
    preds = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()
    out = []
    for seq in preds:
        decoded = []
        prev = None
        for idx in seq:
            if idx != prev and idx != blank:
                decoded.append(idx)
            prev = idx
        out.append(decoded)
    return out
~~~

原文块后说明：`F.ctc_loss` 在可用时使用高效的 CuDNN 实现。贪心解码比束搜索简单，CER 通常只差 1% 以内（原课参考）。

### 4.2 第 2 步：微型 CRNN 识别器

原文导语：“用于行 OCR 的最小 CNN＋BiLSTM。”四段“卷积＋池化”把高度逐级压小、宽度先减半两次再保持，BiLSTM 沿宽度方向建模序列，头部对每个时间步输出词表上的 log-softmax。

~~~python
# 本块中文说明：最小 CNN＋BiLSTM 的行级 OCR 识别器 TinyCRNN。
class TinyCRNN(nn.Module):
    def __init__(self, vocab_size=40, hidden=128, feat=32):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, feat, 3, 1, 1), nn.BatchNorm2d(feat), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(feat, feat * 2, 3, 1, 1), nn.BatchNorm2d(feat * 2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(feat * 2, feat * 4, 3, 1, 1), nn.BatchNorm2d(feat * 4), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(feat * 4, feat * 4, 3, 1, 1), nn.BatchNorm2d(feat * 4), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
        )
        self.rnn = nn.LSTM(feat * 4, hidden, bidirectional=True, batch_first=True)
        self.head = nn.Linear(hidden * 2, vocab_size)

    def forward(self, x):
        # x: (N, 1, H, W)
        f = self.cnn(x)                # (N, C, H', W')
        f = f.mean(dim=2).transpose(1, 2)  # (N, W', C)
        h, _ = self.rnn(f)
        return F.log_softmax(self.head(h).transpose(0, 1), dim=-1)  # (W', N, vocab)
~~~

原文块后说明：固定高度输入（CNN 把高度最大池化到 1）。宽度是 CTC 的时间维度。核对（补充勘误）：按代码逐层数，高度经四次池化是 32→16→8→4→2，再由 forward 里的 `f.mean(dim=2)` 把剩下的 2 行平均成 1——“最大池化到 1”与代码不符，应理解为“高度最终被压到 1”；宽度经两次 2×池化变 W/2、两次 (2, 1) 池化保持，所以时间步数 T＝W/4（80 像素宽的图得 20 步，见第五节断言）。

### 4.3 第 3 步：合成 OCR

原文导语：“生成白底黑字的字符串，做端到端冒烟测试。每个字符变成一列六根条，用二进制拼出它的词表下标。图像必须携带字符的身份：如果每个字符都是同一个空白框，模型分不出 `a` 和 `x`，损失会停滞。”也就是说，合成图不是真写字母，而是把每个字符的词表下标用二进制条形码画进图里——模型要学的是“读条形码”，机制与真实 OCR 相同。

~~~python
# 本块中文说明：用二进制条形码合成行级 OCR 训练数据并构建一个批次。
import numpy as np

GLYPHS = "0123456789abcdefghijklmnopqrstuvwxyz"

def synthetic_line(text, height=32, char_width=16):
    W = char_width * len(text)
    img = np.ones((height, W), dtype=np.float32)
    for i, c in enumerate(text):
        x = i * char_width
        code = GLYPHS.find(c) + 1
        for bit in range(6):
            if code >> bit & 1:
                y = 4 + 4 * bit
                img[y:y + 3, x + 2:x + char_width - 2] = 0.0
    return img


def build_batch(strings, vocab):
    H = 32
    W = 16 * max(len(s) for s in strings)
    imgs = np.ones((len(strings), 1, H, W), dtype=np.float32)
    target_lengths = []
    targets = []
    for i, s in enumerate(strings):
        imgs[i, 0, :, :16 * len(s)] = synthetic_line(s)
        ids = [vocab.index(c) for c in s]
        targets.extend(ids)
        target_lengths.append(len(ids))
    return torch.from_numpy(imgs), torch.tensor(targets), torch.tensor(target_lengths)


vocab = ["_"] + list("0123456789abcdefghijklmnopqrstuvwxyz")
imgs, targets, lengths = build_batch(["hello", "world"], vocab)
print(f"images: {imgs.shape}   targets: {targets.shape}   lengths: {lengths.tolist()}")
~~~

块尾的 `print` 打印出的形状与下标（对照 0.3 节：`hello` 是 [18, 15, 22, 22, 25]）需实际运行核对。原文块后说明：“真实 OCR 数据集会加字体、噪声、旋转、模糊与颜色。上面的流水线一模一样。”

### 4.4 第 4 步：训练草稿

原文无块前导语，块后说明见本节末尾。每步造 8 条字符串（两条模式各 4 份），拼批、前向、算 CTC、更新；输入长度直接取前向输出的时间步数。

~~~python
# 本块中文说明：合成数据上的 400 步 CTC 训练循环。
model = TinyCRNN(vocab_size=len(vocab))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(400):
    strings = ["abc" + str(step % 10)] * 4 + ["xyz" + str((step + 1) % 10)] * 4
    imgs, targets, target_lens = build_batch(strings, vocab)
    log_probs = model(imgs)  # (W', 8, vocab)
    input_lens = torch.full((8,), log_probs.size(0), dtype=torch.long)
    loss = ctc_loss(log_probs, targets, input_lens, target_lens, blank=0)
    opt.zero_grad(); loss.backward(); opt.step()
~~~

原文块后说明：在这个极简的合成数据上，损失应在 400 步内从两位数降到约 0.3（原课参考）。`code/main.py` 用它自己的一组字符串跑同一个循环，然后解码三条测试字符串（该文件内容课程页面未展示，本笔记不转述）。

## 五、把代码运行起来：补充入口与检查

原文第 1～4 步按顺序放在同一文件即可衔接（导入依赖见第三节）。**本篇不运行任何代码，以下数值以实际运行为准。** 下面三个补充块：第一个是串起第 1～4 步的 main 入口；第二个是不依赖任何第三方库的纯 Python 手算断言；第三个是 torch／numpy 上的可手算断言。

~~~python
# 本块中文说明：补充的单文件 main 入口：串起第 1～4 步（未执行）。
# 同一文件中先按顺序粘贴第 1～4 步代码
# （ctc_loss、greedy_ctc_decode、TinyCRNN、GLYPHS、synthetic_line、build_batch、vocab）。


def main():
    imgs, targets, lengths = build_batch(["hello", "world"], vocab)
    model = TinyCRNN(vocab_size=len(vocab))
    log_probs = model(imgs)
    # 可手算预期（架构推算，对照 4.2）：W=80 经池化后 W'=20，输出形状 (20, 2, 37)。
    assert log_probs.shape == (20, 2, 37)
    input_lens = torch.full((2,), log_probs.size(0), dtype=torch.long)
    loss = ctc_loss(log_probs, targets, input_lens, lengths, blank=0)
    # 随机初始化的损失值需实际运行核对；训练后的解码应回到
    # [18, 15, 22, 22, 25]（hello）与 [33, 25, 28, 22, 14]（world），也需实际运行核对。
    print(f"loss: {loss.item():.4f}")
    decoded = greedy_ctc_decode(log_probs)
    print(decoded)

if __name__ == "__main__":
    main()
~~~

~~~python
# 本块中文说明：补充的纯 Python 手算断言：贪心折叠规则与字形二进制编码（未执行）。
GLYPHS = "0123456789abcdefghijklmnopqrstuvwxyz"

def greedy_collapse(indices, blank=0):
    # 与第 1 步 greedy_ctc_decode 相同的合并规则（逐字符版）。
    decoded, prev = [], None
    for idx in indices:
        if idx != prev and idx != blank:
            decoded.append(idx)
        prev = idx
    return decoded

# 原文示例 "h h h _ _ e e l l _ l l o _ _" 的下标流（h=18、e=15、l=22、o=25、blank=0）。
raw = [18, 18, 18, 0, 0, 15, 15, 22, 22, 0, 22, 22, 25, 0, 0]
# 可手算预期：合并重复、去掉空白后是 [18, 15, 22, 22, 25]，即 "hello" 的下标。
assert greedy_collapse(raw) == [18, 15, 22, 22, 25]
# 空白隔开两个相同字符时不合并：[1, 0, 1] → [1, 1]。
assert greedy_collapse([1, 0, 1]) == [1, 1]

# 字形编码：'a' 的词表下标 = GLYPHS.find('a') + 1 = 11 = 0b001011，bit 0、1、3 置位。
assert GLYPHS.find("a") + 1 == 11
assert [b for b in range(6) if 11 >> b & 1] == [0, 1, 3]
# '0' 的 code=1（仅 bit 0）→ 一根条；'z' 的 code=36=0b100100 → bit 2、5 两根条。
assert [b for b in range(6) if (GLYPHS.find("0") + 1) >> b & 1] == [0]
assert [b for b in range(6) if (GLYPHS.find("z") + 1) >> b & 1] == [2, 5]
# 黑条像素：'a' 3 根 × 3 行 × 12 列 = 108；32×16=512 个白底像素 → 总和 512−108=404。
assert 32 * 16 - 3 * 3 * 12 == 404
~~~

~~~python
# 本块中文说明：torch／numpy 上的可手算断言（未执行，需先粘贴第 1～4 步代码）。
import math
import torch

# 手算情形一：每个时间步都以概率 1 输出下标 1（'a'），唯一非零路径全为 'a'，
# 折叠后正是目标 → 损失 = -ln(1) = 0。
log_probs = torch.full((4, 1, 3), -1e9)
log_probs[:, 0, 1] = 0.0
loss = ctc_loss(log_probs, torch.tensor([[1]]),
                torch.tensor([4]), torch.tensor([1]), blank=0)
# 可手算预期：0。
assert abs(loss.item()) < 1e-6

# 手算情形二：T=2，每步 blank 与 'a' 各 0.5。折叠成 "a" 的路径有
# (a,a)、(a,blank)、(blank,a)，概率 0.25×3 = 0.75 → 损失 = -ln(0.75) ≈ 0.287682。
half = math.log(0.5)
log_probs = torch.full((2, 1, 2), -1e9)
log_probs[:, 0, 0] = half
log_probs[:, 0, 1] = half
loss = ctc_loss(log_probs, torch.tensor([[1]]),
                torch.tensor([2]), torch.tensor([1]), blank=0)
assert abs(loss.item() - (-math.log(0.75))) < 1e-5

# 贪心解码：与纯 Python 版同一套规则（对照 0.3 的手算走法）。
log_probs = torch.full((8, 1, 4), -1e9)
seq = [1, 1, 0, 0, 2, 2, 0, 3]
for t, idx in enumerate(seq):
    log_probs[t, 0, idx] = 0.0
assert greedy_ctc_decode(log_probs) == [[1, 2, 3]]

# 合成数据核对（需 numpy）：["hello", "world"] → 图像 (2, 1, 32, 80)、目标长度 [5, 5]。
imgs, targets, lengths = build_batch(["hello", "world"], vocab)
assert imgs.shape == (2, 1, 32, 80)
assert lengths.tolist() == [5, 5]
# 可手算预期：'h' 下标 18、'e' 15、'l' 22、'o' 25；'w' 33、'r' 28、'd' 14。
assert targets.tolist() == [18, 15, 22, 22, 25, 33, 25, 28, 22, 14]
# 'a' 的字形：3 根条 × 3 行 × 12 列 = 108 个黑像素，白底 512 → 像素总和 404。
img = synthetic_line("a")
assert img.shape == (32, 16) and abs(img.sum() - 404.0) < 1e-4

# 架构形状推算（对照 4.2）：输入宽 80 → W'=20 → 输出 (20, 2, 37)。
model = TinyCRNN(vocab_size=len(vocab))
out = model(imgs)
assert out.shape == (20, 2, 37)
~~~

补充检查方法：先跑第二块（不需要任何第三方库），核对折叠规则与字形编码的手算；再装好 numpy／torch 跑第三块与第一块；最后按第 4 步训练 400 步，看损失是否从两位数降到约 0.3（原课参考），并用仓库的 `code/main.py` 解码三条测试串。训练损失与解码结果均需实际运行核对。

## 六、Use It：使用现成工具

三条生产路径：

- **PaddleOCR**——成熟、快、多语言。一行用法：`paddleocr.PaddleOCR(lang="en").ocr(image_path)`。
- **EasyOCR**——Python 原生、多语言、PyTorch 主干。
- **Tesseract**——经典；模型吃力的老扫描件上仍然有用。

对端到端文档解析，用 Donut 或一个 VLM：

~~~python
# 本块中文说明：加载微调好的 Donut 处理器与模型（原文示例）。
from transformers import DonutProcessor, VisionEncoderDecoderModel

processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
~~~

对结构可复现的小票、发票与表单，微调 Donut。对任意文档或带推理的 OCR，Qwen-VL-OCR 这样的 VLM 是当前默认选择。

核对声明（补充）：本块只加载处理器与模型，原文未在本块给出待识别的图片或后续调用，运行前需自备；`naver-clova-ix/donut-base-finetuned-cord-v2` 需联网下载权重。PaddleOCR 一行用法中的 `image_path` 也是示例变量（原文边界）。

## 七、失败模式、原文边界与工程注意

1. 先分层再选工具（原文）：“我要图里的文字”与“我要小票总金额”之间的差距比多数团队意识到的更大；把工具选在 OCR 第一层，布局与结构化两层就得手工补规则。
2. 多阶段流水线误差累积（原文）：检测漏掉的框，识别与布局再好也救不回来；端到端模型跳过累积，代价是更多数据与算力。
3. 阅读顺序不平凡（原文）：拉丁语系自上而下、从左到右即可；阿拉伯语、日语方向不同；混排布局需要专门处理。
4. CER 生产目标有前提（原文）：低于 2% 是干净扫描件上的目标；手机照片、倾斜、模糊会显著拉高错误率。
5. 合成数据的身份陷阱（原文）：所有字符都是同一个空白框时，模型分不出 `a` 和 `x`，损失停滞；真实数据集还要加字体、噪声、旋转、模糊、颜色，但流水线本身一模一样。
6. 原文“CNN 把高度最大池化到 1”与代码不符（补充勘误，见 4.2）：逐层数是 32→16→8→4→2，再由 mean(dim=2) 平均成 1；引用时以代码为准。
7. CTC 对长度有要求（补充）：时间步数必须不少于目标长度（重复字符还需插入空白隔开），否则损失为无穷并被 zero_infinity=True 归零；`build_batch` 把整批 pad 到最长串，短串的输入长度随之拉长，属正常。
8. 别忽视经典工具（原文）：模型吃力的老扫描件上 Tesseract 仍然有用；PaddleOCR 仍是开源生产主力（原课参考）。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单（两个文件）：

- `outputs/prompt-ocr-stack-picker.md`——一个提示词：给定文档类型、语言与结构，在 Tesseract／PaddleOCR／Donut／VLM-OCR 之间选型。
- `outputs/skill-ctc-decoder.md`——一个技能：从零写出贪心与束搜索两种 CTC 解码器，含长度归一化。

本课可复用的中文检查模板（按本课要点整理，补充）：

~~~markdown
检查 OCR／文档理解任务：
1. 分层定位：只要文本（OCR 本体）？要区域标签（布局解析）？要结构化字段（文档理解）？
2. 数据画像：干净扫描件还是手机照片？语言与阅读方向（拉丁／阿拉伯／日语）？版式是否可复现？
3. 工具选型：Tesseract／PaddleOCR／EasyOCR（经典流水线）还是 Donut／VLM-OCR（端到端）？
   给出理由与代价（数据、算力、误差累积）。
4. 指标：干净扫描件 CER 是否低于 2%（原课参考）？键值任务报结构化字段 F1？
   端到端解析报 JSON 编辑距离（Donut 的归一化树编辑距离）？
5. 解码：贪心还是束搜索？报告两者的 CER 差（原课参考：通常 1% 以内）。
6. 数值来源：所有数字注明来源（原课参考还是实测）；未实际运行的数值不得当作实测。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 在 5 位随机数字串上训练 TinyCRNN 500 步。报告留出集上的 CER。验收标准：给出训练集与留出集的构造方式（字符集、长度、条数）；CER 按编辑距离÷参考长度计算且结果可复现；说明用的是贪心还是束搜索解码（补充）。
2. **（Medium）** 用束搜索（beam_width＝5）替换贪心解码。报告 CER 的差值。束搜索在哪些输入上赢？验收标准：两种解码在同一组留出样本上逐条对比；指出束搜索占优的输入类型（如重复字符多、候选概率接近）并给出解释（补充）。
3. **（Hard）** 用 PaddleOCR 处理 20 张收据，抽取行项，对 {item_name, price} 对与人工标注的真值计算 F1。验收标准：给出 20 张收据的来源与标注规范；报告精确率、召回率与 F1；把错误归到层（检测漏行、识别错字符、配对错位）并各举一例（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| OCR | “从像素得到文本” | 把图像区域变成字符序列 |
| CTC | “免对齐损失” | 不需要逐时间步标签就能训练序列模型的损失；对所有对齐方式做边缘化 |
| CRNN | “经典 OCR 模型” | 卷积特征提取器＋BiLSTM＋CTC；2015 年的基线，今天仍在生产中使用 |
| Donut | “端到端 OCR” | ViT 编码器＋文本解码器；从图像直接输出 JSON |
| 布局解析（Layout parsing） | “找区域” | 检测并标注文档里的标题／表格／图／段落区域 |
| 阅读顺序（Reading order） | “文本序列” | 把识别出的区域排成句子的顺序；拉丁语系平凡，混排不平凡 |
| CER／WER | “错误率” | 字符或词粒度上的编辑距离÷参考长度 |
| VLM-OCR | “会读图的 LLM” | 为 OCR 任务训练或提示的视觉-语言模型；复杂文档上的当前 SOTA |

完成检查：

- 能复述三层技能分层，并给每层各举一个工具。
- 能手算 0.3 节的贪心折叠（hello 例）与 CTC 概率（0.75 例）。
- 能说出空白符在 CTC 里的两个作用。
- 能讲清经典流水线与端到端各自的代价（误差累积 vs 数据与算力）。
- 能按任务选指标：CER／WER／结构化字段 F1／JSON 编辑距离。
- 能说明 TinyCRNN 里宽度为什么当时间维度、高度怎么被压到 1（含 4.2 勘误后的准确说法）。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为新笔记，按新标准从头撰写。原文内容全译情况：Learning Objectives 4 条、The Problem 3 段正文＋1 个 3 项技能分层列表、The Concept 5 个小节（2.1–2.5）、Build It 4 步（4 个 python 块）、Use It（导语＋3 条生产路径＋1 段＋1 个 python 块）、Ship It 2 个产出、Exercises 3 题、Key Terms 8 个术语、Further Reading 4 条。译入并重画 mermaid 图 1 张（经典流水线，原图用 style 语句给 DET／REC／OUT 三个节点着色，本图按本库规范改为三色 classDef 并给其余节点补了归属，颜色语义与原图一致）。原文没有 math 公式块、也没有行内公式，CTC 的概率讨论以纯文本与代码给出，本篇照原文翻译、未新增任何公式块。原文 1 个无语言围栏（CTC 原始输出示例）转为 ~~~text 并翻译其中英文标注；原文 1 处 figure 引用（cv3-ctc-collapse）按原位置保留提及、未收录原图。原文代码无缺失导入：第 1～4 步按顺序放同一文件即可衔接（torch／nn／F 在第 1 步、numpy 在第 3 步导入），Use It 的 transformers 导入在块内自带；第五节另给补充入口与可手算断言。一处与原文对不上的勘误：原文称 TinyCRNN 的 CNN“把高度最大池化到 1”，按代码逐层数高度为 32→16→8→4→2，再由 forward 里的 mean(dim=2) 平均成 1（见 4.2 与第七节第 6 条）。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

静态检查结果（2026-12-29，临时脚本 p4check_19_extract.py、p4check_19_ast.py、p4check_19_arith.py、p4check_19_final.py 存于 `C:\Users\FTS5S40\AppData\Local\Temp\opencode`）：

- 正文 python 代码块共 8 个（原文逐字转录 5 个＋第五节补充 3 个），全部通过 `ast.parse` 静态语法检查（8/8）。
- 原文 5 个 python 块与笔记中对应的 5 个块去掉首行中文说明后逐字一致（原块行数依次为 32、22、34、10、4）。
- 围栏外未发现半角直引号与直角引号。
- 标题结构：零～十一全部在位；0.1–0.5、2.1–2.5、4.1–4.4 编号连续；mermaid 图 1 张含三色 classDef、无虚线边；无 `$$` 显示公式（与原文一致，原文 math 块数为 0）。
- 0.3 节与第五节的手算数字（贪心折叠、CTC 概率 0.75 与 −ln(0.75)、字形黑条 108／总和 404、词表下标换算、池化后 W′＝20）另用纯 Python 算术脚本复核一致；本次未运行任何原文或补充 Python 代码，未下载模型。

原文 Further Reading 部分的中译：

- [CRNN（Shi 等，2015）](https://arxiv.org/abs/1507.05717)——最初的 CNN＋RNN＋CTC 架构。
- [CTC（Graves 等，2006）](https://www.cs.toronto.edu/~graves/icml_2006.pdf)——CTC 的原始论文；算法思想密度极高。
- [Donut（Kim 等，2022）](https://arxiv.org/abs/2111.15664)——免 OCR 的文档理解 transformer。
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)——开源的生产级 OCR 技术栈。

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
