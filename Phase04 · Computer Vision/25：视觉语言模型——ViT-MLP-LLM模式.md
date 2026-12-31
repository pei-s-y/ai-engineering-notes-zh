# 25：视觉语言模型——ViT-MLP-LLM模式

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/25-vision-language-models) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/25-vision-language-models/docs/en.md)。原题：Vision-Language Models — The ViT-MLP-LLM Pattern。原文一句话导语：“视觉编码器把图像转成 token；MLP 投影器把这些 token 映射进 LLM 的嵌入空间；剩下的交给语言模型。这个模式——ViT-MLP-LLM——就是 2026 年每一个生产级 VLM 的样子。”原文元信息：类型 Learn ＋ Use；语言 Python；前置本阶段[第14课](<14：视觉Transformer（ViT）.md>)（ViT）、[第18课](<18：开放词汇视觉——CLIP.md>)（CLIP）、第七阶段第 02 课（自注意力）；时长约 75 分钟。

## 零、初学者先读：把图像翻译成语言模型读得懂的 token

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要先有[第14课](<14：视觉Transformer（ViT）.md>)的 patch 化思路与[第18课](<18：开放词汇视觉——CLIP.md>)的图文共享嵌入空间概念。

### 0.1 先理解这一课在做什么

[第18课](<18：开放词汇视觉——CLIP.md>)的 CLIP 会把图和文都投影进同一个嵌入空间，但它只会“打分”——判断一段文字和一张图像有多匹配，不会说话。要回答“这张图里有几辆红车”，得有一个能生成文本的语言模型。视觉语言模型（VLM）就是把“眼睛”（视觉编码器）和“嘴”（LLM）接到一起，中间加一个小小的投影器做翻译。本课讲清楚这三件套怎么接线、训练分哪三步、2026 年主流开源模型长什么样，以及生产环境怎么用 CMER 这个指标监控幻觉。好消息是：模式只有一种，学会一次，看任何 VLM 都眼熟。

### 0.2 本课术语先翻成白话

- 视觉语言模型（Vision-Language Model, VLM）＝会看图、能聊天的模型：图＋问题进，文字答案出
- 视觉编码器（vision encoder）＝通常是预训练 ViT，把图像切成 patch、编码成一串 token
- 投影器（projector）＝小型 MLP（或 Q-former），把视觉 token 翻译成 LLM 的词向量维度
- 图像 token（image token）＝文本序列里的占位符，运行时被替换成真正的图像嵌入
- Q-former＝BLIP-2 式投影器，输出固定数量的视觉查询 token
- DeepStack＝Qwen3-VL 的技巧：多层 ViT 特征堆叠，不只取最后一层
- 对齐／预训练／指令微调（alignment / pre-training / instruction tuning）＝VLM 的三阶段训练流水线
- LoRA／QLoRA＝低秩适配／4 bit 底座，让单卡也能微调大模型
- 跨模态错误率（Cross-Modal Error Rate, CMER）＝“高置信＋低图文相似”输出的占比，幻觉的生产 KPI
- 视觉智能体（visual agent）＝会看屏幕、发操作（点击、输入、滚动）的 VLM
- MoE（混合专家）＝总参数很大、每次只激活一小部分的模型结构
- T-RoPE（时间旋转位置嵌入）＝给视频帧标时间的旧方案；Qwen3-VL 改用显式时间戳文本
- 零样本（zero-shot）＝不做针对性训练、直接推理

### 0.3 用小数字走一遍

一张 224×224 的图按 16×16 像素一块切 patch，得到 14×14＝196 个 patch；若视觉编码器输出维度 `d_vit`＝768，它吐出的是形状 (196, 768) 的 token 张量。投影器用默认参数（768→4096、隐藏层 4096）把它变成 (196, 4096)，LLM 就把这 196 行当作 196 个“普通词”读进上下文。

投影器参数量手算：第一层 Linear(768, 4096) 有 768×4096＋4096＝3,149,824 个参数；第二层 Linear(4096, 4096) 有 4096×4096＋4096＝16,781,312 个；合计 19,931,136，约 1990 万——三件套里被训练得最频繁的部件，其实是参数量最小的部件之一。

CMER 手算：设 10 条输出里有 1 条同时满足“文本置信度＞0.8 且图文余弦相似度＜0.25”，则 CMER＝1÷10＝0.1。余弦相似度本身也好手算：图像嵌入 [3, 4] 归一化得 [0.6, 0.8]，文本嵌入 [1, 0] 归一化后还是 [1, 0]，逐元素相乘再求和＝0.6。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

读代码顺序：4.1 的 `Projector`（本课主角）→ 4.2 的 `MinimalVLM`（核心是 `_merge` 把占位符换成图像嵌入）→ 4.3 的 `cross_modal_error_rate`（生产监控）→ 4.4 的 `ToyVLM`（证明投影器可训练）。核心数据结构：`vision_tokens` 形状 (B, N, d_vit)；`input_ids` 里用 `image_token_id` 标出占位符；`_merge` 要求每个样本的占位符个数恰好等于 patch 数 N。原文缺的东西（呼应第五节）：4.2、4.4 两个代码块没有自带 import（依赖 4.1 的 torch 导入）；4.2 需要的 vit、llm 两个现成模块原文未提供，第五节用桩模块补上。

### 0.5 理解检查（含参考答案）

**问题1：** CLIP 已经有图文共享嵌入空间，为什么还需要 VLM？

**参考答案：** CLIP 只会给相似度打分，不生成文本，答不了“图里有几辆红车”这类问题；VLM 在视觉编码器后面接一个 LLM，才具备生成答案的能力。

**问题2：** 三件套里哪个部件最常被训练？为什么？

**参考答案：** 投影器。视觉编码器与 LLM 大多冻结，只训投影器——花低廉代价换来几十亿参数量级的信号（原文表述），也是多数 LoRA 微调的落点。

**问题3：** CMER 偏高说明什么？工程上第一反应应该是什么？

**参考答案：** 模型在高置信地说不被图像支持的内容（幻觉变多）。第一反应不是硬改模型，而是把高 CMER 的输出路由到人工审核，并按端点／提示类型／客户分维度监控。

能答上这三问，再往下读就顺了。

---

## 一、这一课解决什么问题？

CLIP（[第18课](<18：开放词汇视觉——CLIP.md>)）给了你一个图像与文本共享的嵌入空间，做零样本分类与检索已经够用。但它回答不了“这张图里有几辆红车？”——因为 CLIP 不生成文本，它只给相似度打分。

视觉语言模型（Vision-Language Models, VLM）——Qwen3-VL、InternVL3.5、LLaVA-Next、GLM-4.6V——把一个 CLIP 家族的图像编码器拴到一个完整的语言模型上。模型看到一张图加一个问题，然后生成答案。2026 年，开源 VLM 在多模态基准（MMMU、MMBench、DocVQA、ChartQA、MathVista、OSWorld）上已经能与 GPT-5 和 Gemini-2.5-Pro 掰手腕甚至胜出（原课参考）。

三件套（ViT、投影器、LLM）就是标准配置。各家模型的差别只在于：用哪个 ViT、哪个投影器、哪个 LLM、什么训练数据、什么对齐配方。一旦理解了这个模式，换掉任何组件都是机械操作。

原课学习目标（Learning Objectives）的翻译：

- 说出 ViT-MLP-LLM 架构，并解释三个组件各自的贡献
- 在参数量、上下文长度、基准表现上比较 Qwen3-VL、InternVL3.5、LLaVA-Next 与 GLM-4.6V
- 解释 DeepStack：为什么多层 ViT 特征比单一最后一层特征更能收紧视觉—语言对齐
- 用跨模态错误率（CMER）度量生产环境中的 VLM 幻觉，并据信号采取行动

（原文本节的总结句即上面第三段：三件套是标准配置，理解了模式之后，换组件是机械操作。）

## 二、核心概念与推导

### 2.1 ViT-MLP-LLM 架构

原文用一张流程图给出整条链路：

```mermaid
flowchart LR
    IMG["图像<br/>（H × W × 3）"] --> ViT["视觉编码器<br/>（ViT、CLIP-L、<br/>SigLIP、DINOv3）"]
    ViT --> FEATS["图像 token<br/>（N, dᵥᵢₜ）"]
    FEATS --> PROJ["投影器<br/>（2～4 层 MLP<br/>或 Q-former）"]
    PROJ --> VTOK["LLM 空间里的<br/>图像 token<br/>（N, dₗₗₘ）"]
    TXT["文本提示"] --> TOK["LLM 分词器"]
    TOK --> TTOK["文本 token<br/>（M, dₗₗₘ）"]
    VTOK --> CONCAT["交错排列<br/>或拼接"]
    TTOK --> CONCAT
    CONCAT --> LLM["解码器 LLM<br/>（Qwen3、LLaMA 等）"]
    LLM --> OUT["文本回答"]

    classDef vitFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef projFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef llmFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class ViT vitFill
    class PROJ projFill
    class LLM llmFill
```

（对应原文 mermaid 图翻译重画：蓝色＝视觉编码器、黄色＝投影器、绿色＝解码器 LLM，三色对应三件套；其余节点不着色。）读图说明：上路是图像通路——图像经视觉编码器变成 N 个视觉 token，再经投影器变成 LLM 空间里的图像 token；下路是文本通路——文本提示经 LLM 分词器变成 M 个文本 token；两路在“交错排列或拼接”处汇合进解码器 LLM，最后输出文本回答。

三个部件逐条（原文）：

1. **视觉编码器（vision encoder）** —— 一个预训练 ViT（CLIP-L/14、SigLIP、DINOv3，或微调变体）。产出 patch token。
2. **投影器（projector）** —— 一个小模块（2～4 层 MLP，或 Q-former），把视觉 token 映射到 LLM 的嵌入维度。微调大多发生在这里。
3. **LLM** —— 一个解码器式（decoder-only）语言模型（Qwen3、Llama、Mistral、GLM、InternLM）。按顺序读视觉＋文本 token，生成文本。

三件套原则上都可训练。实践中，视觉编码器与 LLM 大多保持冻结、只训投影器——花低廉的代价换来几十亿参数量级的信号（原文表述直译）。

### 2.2 DeepStack：多层特征叠加

朴素投影只用 ViT 的最后一层。DeepStack（Qwen3-VL）从多个 ViT 深度采样特征并堆叠。深层携带高层语义；浅层携带细粒度的空间与纹理信息。把两者都喂给 LLM，可以弥合“图像里有什么”（语义）与“具体在哪里”（空间定位）之间的鸿沟。

### 2.3 三个训练阶段

现代 VLM 分阶段训练（原文）：

1. **对齐（alignment）** —— 冻结 ViT 与 LLM，只在“图像—描述”对上训练投影器。教投影器把视觉空间映射进语言空间。
2. **预训练（pre-training）** —— 全部解冻，在大规模交错图文数据（5 亿对以上）上训练。构建模型的视觉知识。
3. **指令微调（instruction tuning）** —— 在精选的（图像、问题、答案）三元组上微调。教对话行为与任务格式。正是这一步把“看得见图的 LM”变成可用的助手。

多数 LoRA 微调都是带着一个小型标注数据集瞄准第 3 阶段。

### 2.4 模型家族对比（2026 年初）

下表数值全部为原课参考（2026 年初口径；MoE＝混合专家，dense＝稠密）：

| 模型 | 参数量 | 视觉编码器 | LLM | 上下文 | 强项 |
|---|---|---|---|---|---|
| Qwen3-VL-235B-A22B（MoE） | 235B（激活 22B） | 定制 ViT ＋ DeepStack | Qwen3 | 256K | 通用 SOTA、GUI 智能体 |
| Qwen3-VL-30B-A3B（MoE） | 30B（激活 3B） | 定制 ViT ＋ DeepStack | Qwen3 | 256K | 更小的 MoE 替代 |
| Qwen3-VL-8B（dense） | 8B | 定制 ViT | Qwen3 | 128K | 生产环境稠密默认选择 |
| InternVL3.5-38B | 38B | InternViT-6B | Qwen3 ＋ GPT-OSS | 128K | MMBench／MMVet 表现强 |
| InternVL3.5-241B-A28B | 241B（激活 28B） | InternViT-6B | Qwen3 | 128K | 与 GPT-4o 同台竞技 |
| LLaVA-Next 72B | 72B | SigLIP | Llama-3 | 32K | 开放、易微调 |
| GLM-4.6V | 约 70B | 定制 | GLM | 64K | 开源、OCR 强 |
| MiniCPM-V-2.6 | 8B | SigLIP | MiniCPM | 32K | 边缘设备友好 |

### 2.5 视觉智能体

Qwen3-VL-235B 在 OSWorld 上达到全球顶尖表现——OSWorld 是**视觉智能体**（visual agent）的基准，考察操作 GUI（桌面、移动端、网页）的能力。模型看一张截图、理解 UI、发出操作（点击、输入、滚动）。配合工具，它能在常见桌面任务上闭环。这就是大多数 2026 年“AI PC”演示在幕后跑的东西。

### 2.6 智能体能力与 RoPE 变体

VLM 需要知道一帧处在视频里的**什么时间**。Qwen3-VL 从 T-RoPE（temporal rotary position embeddings，时间旋转位置嵌入）演进到**基于文本的时间对齐**——把显式的时间戳文本 token 与视频帧交错排列。模型看到“`<timestamp 00:32>` 帧、提示”，就能推理时间关系（对照[第12课](<12：视频理解——时序建模.md>)的时序建模话题）。

### 2.7 对齐问题与跨模态错误率

爬取数据集约 12% 的图文对包含未完全立足图像的描述（原课参考）。在这种数据上训练的 VLM 会默默学会幻觉——捏造物体、读错数字、编造关系。生产环境中这是主导失败模式。

Skywork.ai 为跟踪它引入了**跨模态错误率（Cross-Modal Error Rate, CMER）**：

~~~text
CMER ＝ “文本置信度高、但图文相似度（由 CLIP 家族检查器计算）低”的输出所占的比例
~~~

CMER 高意味着模型在自信地说不被图像支持的内容。监控 CMER 并把它当生产 KPI，在他们的部署中把幻觉率降低了约 35%（原课参考）。诀窍不是“修好模型”，而是“把高 CMER 输出路由到人工审核”。

### 2.8 用 LoRA / QLoRA 微调

对多数团队来说，70B VLM 的全量微调不可企及。在注意力＋投影器层上做 LoRA（rank 16～64），或用 4 bit 底座权重的 QLoRA，可以塞进单张 A100／H100。成本（原课参考）：5,000～50,000 条样本、100～5,000 美元算力、2～10 小时训练。

### 2.9 空间推理仍然是短板

当前 VLM 在空间推理基准（上下、左右、计数、距离）上得分 50～60%（原课参考）。如果你的用例取决于“哪个物体在哪个物体上面”，请大量验证——通用 VLM 的表现低于人类。纯空间任务的更好替代：专门的关键点／姿态估计器、深度模型，或带边界框几何后处理的检测模型。

原文此处配有名为 v4-vlm-projector 的插图（本笔记未收录原图）。

## 三、操作前准备

前置知识：[第14课](<14：视觉Transformer（ViT）.md>)（ViT 的 patch 切分与 token 输出）、[第18课](<18：开放词汇视觉——CLIP.md>)（图文共享嵌入空间与余弦相似度）、第七阶段第 02 课（自注意力，跨阶段仅文字引用）。

运行环境：Windows／WSL 均可；原文只注明语言为 Python、未指定版本（建议 3.10＋，补充）。

依赖（按原文 import 列）：Build It 只需要 torch；Use It 还需要 transformers 与 Pillow，且需联网下载模型权重（Qwen3-VL-8B，bf16 下约 16 GB 显存：8B×2 字节，可手算）。原文未附安装命令，可参考（补充）：

~~~bash
python -m pip install torch transformers pillow
~~~

下文安装命令只供你按需执行，本次没有替你安装或下载模型。代码按定义顺序运行：Build It 的 4.2、4.4 块不带 import，需先执行 4.1；Use It 含外部模型下载与 GPU 调用，plot.png 需自备。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 共 4 步，代码逐字转录（仅加首行中文说明，不改逻辑、不改原有注释）。

### 4.1 第 1 步：投影器

原文导语：“你会最常训练的那个部件。2～4 层 MLP 加 GELU。”输入是 (N_patches, d_vit) 的 token 张量，输出是 (N_patches, d_llm)；LLM 把输出的每一行都当作又一个普通 token。核对（补充）：示例代码是两个 Linear 夹一个 GELU——一层隐藏层，位于“2～4 层”区间的下端；4.4 的玩具模型会复用这个类。

~~~python
# 本块中文说明：把视觉 token 映射到 LLM 嵌入维度的 2 层 MLP 投影器。
import torch
import torch.nn as nn


class Projector(nn.Module):
    def __init__(self, vit_dim=768, llm_dim=4096, hidden=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vit_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, llm_dim),
        )

    def forward(self, x):
        return self.net(x)
~~~

### 4.2 第 2 步：端到端组装 ViT-MLP-LLM

原文导语：“一个最小 VLM 前向过程的骨架。真实代码用 transformers；这里是概念布局。”文本提示里的 <image> 占位 token 被替换成真实图像嵌入——LLaVA、Qwen-VL、InternVL 用的同一模式。`_merge` 逐样本检查占位符个数是否恰好等于 patch 数，不等就抛 ValueError。

~~~python
# 本块中文说明：最小 VLM 的前向骨架——视觉特征、文本嵌入、占位符替换、跑 LLM。
class MinimalVLM(nn.Module):
    def __init__(self, vit, projector, llm, image_token_id):
        super().__init__()
        self.vit = vit
        self.projector = projector
        self.llm = llm
        self.image_token_id = image_token_id  # placeholder token in text prompt

    def forward(self, image, input_ids, attention_mask):
        # 1. vision features
        vision_tokens = self.vit(image)                     # (B, N_patches, d_vit)
        vision_embeds = self.projector(vision_tokens)       # (B, N_patches, d_llm)

        # 2. text embeddings
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # (B, M, d_llm)

        # 3. replace image placeholder tokens with vision embeds
        merged = self._merge(text_embeds, vision_embeds, input_ids)

        # 4. run LLM
        return self.llm(inputs_embeds=merged, attention_mask=attention_mask)

    def _merge(self, text_embeds, vision_embeds, input_ids):
        out = text_embeds.clone()
        expected = vision_embeds.size(1)
        for b in range(input_ids.size(0)):
            positions = (input_ids[b] == self.image_token_id).nonzero(as_tuple=True)[0]
            if len(positions) != expected:
                raise ValueError(
                    f"batch item {b} has {len(positions)} image tokens but vision_embeds has {expected} patches."
                    " Every sample in the batch must be pre-padded to the same number of image placeholder tokens.")
            out[b, positions] = vision_embeds[b]
        return out
~~~

### 4.3 第 3 步：CMER 计算

原文导语：“一个轻量的运行时检查。”代码先对两侧嵌入做 L2 归一化，再逐行算余弦相似度，然后统计“高置信＋低相似”的占比。把 CMER 当生产 KPI：按端点、按提示类型、按客户监控；CMER 上升说明模型开始在某种输入分布上幻觉。

~~~python
# 本块中文说明：跨模态错误率——高置信而低图文相似度的输出占比。
import torch.nn.functional as F


def cross_modal_error_rate(image_emb, text_emb, text_confidence, sim_threshold=0.25, conf_threshold=0.8):
    """
    image_emb, text_emb: embeddings of image and generated text (normalised internally)
    text_confidence:     mean per-token probability in [0, 1]
    Returns:             fraction of high-confidence outputs with low image-text alignment
    """
    image_emb = F.normalize(image_emb, dim=-1)
    text_emb = F.normalize(text_emb, dim=-1)
    sim = (image_emb * text_emb).sum(dim=-1)        # cosine similarity
    high_conf_low_sim = (text_confidence > conf_threshold) & (sim < sim_threshold)
    return high_conf_low_sim.float().mean().item()
~~~

### 4.4 第 4 步：玩具 VLM 分类器（可运行）

原文导语：“演示投影器可训练。伪造的 ViT 特征进去，一个微型 LLM 式 token 预测类别。”原文说可以在合成 (feature, class) 对上 200 步以内拟合——足以说明投影器模式有效（原课参考，需实际运行核对）。

~~~python
# 本块中文说明：用玩具分类器验证投影器模式的可训练性。
class ToyVLM(nn.Module):
    def __init__(self, vit_dim=32, llm_dim=64, num_classes=5):
        super().__init__()
        self.projector = Projector(vit_dim, llm_dim, hidden=64)
        self.head = nn.Linear(llm_dim, num_classes)

    def forward(self, vision_tokens):
        projected = self.projector(vision_tokens)
        pooled = projected.mean(dim=1)
        return self.head(pooled)
~~~

## 五、把代码运行起来：补充入口与检查

原文缺的东西（呼应 0.4 节）：4.2、4.4 块不带 import；4.2 需要的 vit、llm 组件原文未提供。下面的补充入口用桩模块补齐，并附可手算断言。先按顺序执行 4.1（导入与 `Projector`）、4.2（`MinimalVLM`）、4.3（`cross_modal_error_rate`）、4.4（`ToyVLM`），再执行本块。未执行，数值以实际运行为准：

~~~python
# 本块中文说明：补充的最小入口——串起投影器、CMER、玩具 VLM 与 _merge 检查（未执行）。
import torch
import torch.nn as nn

torch.manual_seed(0)

# ―― 检查 1：投影器的参数量与形状（对照 0.3 节手算）――
proj = Projector(vit_dim=768, llm_dim=4096, hidden=4096)
n_params = sum(p.numel() for p in proj.parameters())
# 可手算预期：768×4096＋4096＋4096×4096＋4096＝19,931,136。
assert n_params == 19_931_136
# 可手算预期：输入 (2, 5, 768) 投影后形状为 (2, 5, 4096)。
assert proj(torch.randn(2, 5, 768)).shape == (2, 5, 4096)

# ―― 检查 2：CMER 的四个手算样例（对照 0.3 节）――
image_emb = torch.tensor([[3.0, 4.0], [1.0, 0.0], [0.0, 1.0], [6.0, 8.0]])
text_emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
text_confidence = torch.tensor([0.9, 0.9, 0.5, 0.9])
# 可手算预期：四条余弦相似度分别为 0.6、0、1、0.6；只有第 2 条同时满足
# 置信度＞0.8 且相似度＜0.25，CMER＝1÷4＝0.25。
cmer = cross_modal_error_rate(image_emb, text_emb, text_confidence)
assert abs(cmer - 0.25) < 1e-12

# ―― 检查 3：玩具 VLM 的前向形状（训练效果需实际运行核对）――
toy = ToyVLM(vit_dim=32, llm_dim=64, num_classes=5)
# 可手算预期：投影后 (3, 6, 64)，沿 token 维平均池化得 (3, 64)，分类头输出 (3, 5)。
assert toy(torch.randn(3, 6, 32)).shape == (3, 5)

# ―― 检查 4：MinimalVLM 的 _merge 占位符替换（桩模块补齐原文缺失的组件）――
class _StubViT(nn.Module):
    def forward(self, image):
        return image  # 把“图像”直接当作视觉 token

class _StubLLM(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.last = None

    def get_input_embeddings(self):
        return self.emb

    def forward(self, inputs_embeds=None, attention_mask=None):
        self.last = inputs_embeds
        return inputs_embeds

stub_vit = _StubViT()
stub_proj = Projector(vit_dim=4, llm_dim=4, hidden=4)
stub_llm = _StubLLM(vocab=10, d=4)
vlm = MinimalVLM(stub_vit, stub_proj, stub_llm, image_token_id=9)

image = torch.ones(2, 3, 4)  # 2 个样本、3 个“patch”、d_vit＝4
input_ids = torch.tensor([[9, 9, 9, 1, 2], [9, 9, 9, 3, 4]])
mask = torch.ones(2, 5, dtype=torch.long)
out = vlm(image, input_ids, mask)
# 可手算预期：合并后序列形状不变，为 (2, 5, 4)；第 0 个样本的第 4 个位置是词表里
# token 1 的嵌入，第 1 个样本的第 4 个位置是 token 3 的嵌入（占位符 9 被图像嵌入替换）。
assert out.shape == (2, 5, 4)
assert torch.equal(out[0, 4], stub_llm.emb.weight[1])
assert torch.equal(out[1, 4], stub_llm.emb.weight[3])
assert torch.equal(out[0, 0], stub_proj(torch.ones(2, 3, 4))[0, 0])
~~~

补充检查方法：ToyVLM 在合成 (feature, class) 对上的训练（原文称 200 步以内可拟合）需实际运行核对；CMER 的阈值 0.25／0.8 是原文默认值，生产中应按端点校准（补充）。

## 六、Use It：使用现成工具

2026 年生产团队用 VLM 的三种方式（原文）：

- **托管 API** —— OpenAI Vision、Anthropic Claude Vision、Google Gemini Vision。零基础设施，但有供应商风险。
- **开源自托管** —— Qwen3-VL 或 InternVL3.5，经 `transformers` 与 `vllm` 部署。完全掌控，前期投入更高。
- **领域微调** —— 载入 Qwen2.5-VL-7B 或 LLaVA-1.6-7B，在 5k～50k 条自定义样本上做 LoRA，用 `vllm` 或 `TGI` 服务化。

~~~python
# 本块中文说明：用 transformers 跑 Qwen3-VL-8B 的图像问答（原文示例）。
from transformers import AutoProcessor, AutoModelForVision2Seq
import torch
from PIL import Image

model_id = "Qwen/Qwen3-VL-8B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForVision2Seq.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": Image.open("plot.png")},
        {"type": "text", "text": "What does this chart show?"},
    ],
}]
inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
generated = model.generate(**inputs, max_new_tokens=256)
answer = processor.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
~~~

`apply_chat_template` 隐藏了 <image> 占位符的分词细节；模型在内部处理合并。

核对（原文边界，补充声明）：本块需要当前目录存在 plot.png、需联网下载 Qwen3-VL-8B-Instruct 权重并有一张够大的 CUDA 显卡；示例本身未定义测试数据。

## 七、失败模式、原文边界与工程注意

1. 爬取数据集约 12% 的图文对描述未完全立足图像，在这种数据上训练的 VLM 会默默学会幻觉——生产中的主导失败模式（原文）。
2. CMER 的用法是“监控＋路由”：按端点／提示类型／客户分维度监控，把高 CMER 输出送人工审核，而不是试图一次性“修好模型”（原文）。
3. 空间推理仍是短板：基准 50～60%、低于人类；纯空间任务优先用关键点／姿态估计器、深度模型或带框几何后处理的检测模型（原文）。
4. `_merge` 要求 batch 中每个样本的图像占位 token 数恰好等于 patch 数，否则抛 ValueError——上线前要把 tokenizer 的填充逻辑与 patch 数对齐（原文代码行为）。
5. 置信度高不等于对：LLM 的 token 概率与图文一致性是两回事，CMER 正是把这两者脱钩的程度量化成指标（补充）。
6. 投影器是微调主战场：三件套里它参数最少（0.3 节手算约 1990 万）却最常训练；LoRA 通常打在注意力＋投影器层（原文＋0.3 节手算）。
7. Use It 示例需要 plot.png 存在、联网下载约 16 GB 的 bf16 权重与足够显存；示例变量未在原文定义数据（补充声明）。
8. “开源 VLM 比肩 GPT-5／Gemini-2.5-Pro”是 2026 年多模态基准上的整体说法（原课参考），具体任务仍应以自测对照实验定夺（补充降级表述）。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 给出的产出：

- `outputs/prompt-vlm-selector.md` —— 给定精度、延迟、上下文长度与预算，在 Qwen3-VL／InternVL3.5／LLaVA-Next／托管 API 之间做选择。
- `outputs/skill-cmer-monitor.md` —— 给生产 VLM 端点装上跨模态错误率监控的代码，含分端点仪表盘与告警阈值。

中文检查模板（补充）：

~~~markdown
检查 VLM 接入：写明接入方式（托管 API／自托管／领域微调）与理由；自托管注明模型版本、上下文长度与显存占用；微调注明 LoRA rank、目标模块、样本量与训练成本；上线前在自有测试集上跑零样本基线；接入 CMER（或初版人工判分）监控，注明相似度阈值与置信度阈值；配置分端点／分提示类型的告警；高 CMER 输出有人工审核闭环；空间敏感用例另用专用模型交叉验证；所有未实际运行的数值标为参考。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 把三个提示（“这是什么？”“数一数物体”“描述这个场景”）在任意开源 VLM 上对五张图像各跑一遍。逐条人工打分：正确／部分正确／幻觉，并计算一个初版 CMER 式比率。验收标准：五张图×三个提示共 15 条输出逐条留档判定理由；初版比率＝被判幻觉的条数÷15，能复算（补充）。
2. **（Medium）** 用 LoRA（rank 16）在目标领域的 500 张带描述图像上微调 Qwen2.5-VL-3B 或 LLaVA-1.6-7B，比较零样本与微调后的 MMBench 式准确率。验收标准：同一测试集上两种设置各跑一遍并报告准确率差值；LoRA 配置（rank、目标模块、样本数）留档可复现（补充）。
3. **（Hard）** 把 VLM 的图像编码器换成 DINOv3，替换其默认的 SigLIP／CLIP。只重训投影器（冻结 LLM＋冻结 DINOv3）。测量密集预测任务（计数、空间推理）是否提升。验收标准：至少在计数与空间两类任务上给出替换前后的定量对比；用梯度统计或参数快照确认 DINOv3 与 LLM 确实处于冻结状态（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| ViT-MLP-LLM | “VLM 模式” | 视觉编码器＋投影器＋语言模型；2026 年每个 VLM 都是这一套 |
| 投影器（projector） | “那座桥” | 2～4 层 MLP（或 Q-former），把视觉 token 映射进 LLM 嵌入空间 |
| DeepStack | “Qwen3-VL 的特征技巧” | 多层 ViT 特征堆叠，而不是只取最后一层 |
| 图像 token（image token） | “<image> 占位符” | 文本流中的特殊 token，运行时被投影后的视觉嵌入替换 |
| CMER | “幻觉 KPI” | 跨模态错误率；文本置信度高而图文相似度低时偏高 |
| 视觉智能体（visual agent） | “会点鼠标的 VLM” | 操作 GUI（OSWorld、移动端、网页）并带工具调用的 VLM |
| Q-former | “固定数量 token 的桥” | BLIP-2 式投影器，产生固定数量的视觉查询 token |
| 对齐／预训练／指令微调 | “三个阶段” | 标准 VLM 训练流水线 |

完成检查：

- 能画出 ViT-MLP-LLM 三件套的数据流并说出每件的输入输出形状（0.3 节）。
- 能解释为什么多数微调只动投影器，LoRA 打在哪些层。
- 能说出三个训练阶段各自冻结什么、教什么。
- 能解释 DeepStack 为什么比只取最后一层好。
- 能手算一个 4 条输出的 CMER（0.3 节与第五节）。
- 能列出至少三个纯空间任务的“别用通用 VLM”替代方案。
- 能说出 CMER 告警后的处理动作（路由人工审核）。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为按新标准从头撰写的新笔记，原文内容全译。Learning Objectives 4 条（第一节）；The Problem 3 段（第一节）；概念小节 9 个全部逐句译入（2.1 架构含三部件清单、2.2 DeepStack、2.3 三训练阶段、2.4 模型对比表 8 行、2.5 视觉智能体、2.6 RoPE 变体、2.7 对齐问题与 CMER、2.8 LoRA／QLoRA、2.9 空间推理）；Build It 4 步（第四节，代码逐字转录）；Use It 三种用法与示例代码（第六节）；Ship It 产出 2 项（第八节）；练习 3 题（第九节，难度标签按原文直译保留）；Key Terms 8 条（第十节）；Further Reading 6 条（本节下方）。原文 1 张 mermaid 图翻译重画为中文（三色规范，读图说明附后）；原文没有 math 公式块，正文中的维度记号如 (N, d_vit) 按原文以行内代码与纯文本照录，未新增公式；原文 1 处 figure 引用（v4-vlm-projector）按实际处理为文字提及；原文 1 处无语言标注的围栏（CMER 定义）转为 text 围栏块并翻译。原文缺依赖情况：4.2、4.4 代码块未自带 import（依赖 4.1 的导入），4.2 的 vit、llm 组件原文未提供——均已在第五节补齐说明。与原文对不上的勘误：无；补充核对两处（4.1 的“2～4 层”示例代码实为一层隐藏层，属区间下端；Use It 示例需 plot.png 与模型下载，原文未声明）。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

自查结果（2026-12-29，临时脚本前缀 p4check_25_）：各项计数对照——LO 4／4、Problem 3／3、概念小节 9／9、Build It 4／4、mermaid 1／1、figure 1／1（提及）、math 公式块 0／0、python 块原文 5 个全部逐字存在（另含第五节补充入口 1 个，共 6 个）、无语言围栏 1 处（CMER 定义，转 text 围栏）、练习 3／3、Key Terms 8／8、Further Reading 6／6；6 个 python 块全部通过 ast.parse 静态语法检查（仅解析，未执行）；围栏外无直引号与直角引号；零～十一标题齐全且顺序正确。第一节段落计数为 4 是把“原课学习目标……的翻译：”引导行计入，原文 3 段均已译入。

原文 Further Reading 部分的中译：

- [Qwen3-VL 技术报告（arXiv 2511.21631）](https://arxiv.org/abs/2511.21631)——本课 DeepStack 与时间戳对齐的出处。
- [InternVL3.5：推进开源多模态模型（arXiv 2508.18265）](https://arxiv.org/html/2508.18265v1)——InternVL3.5 家族的技术报告。
- [LLaVA-Next 系列](https://llava-vl.github.io/blog/2024-05-10-llava-next-stronger-llms/)——LLaVA-Next 的官方博客与改进说明。
- [BentoML：2026 年最佳开源 VLM](https://www.bentoml.com/blog/multimodal-ai-a-guide-to-open-source-vision-language-models)——开源 VLM 选型指南。
- [MMMU：多学科多模态理解基准](https://mmmu-benchmark.github.io/)——本课提到的多模态基准之一。
- [制造业中的 VLM（Robotics Tomorrow，2026 年 3 月）](https://www.roboticstomorrow.com/story/2026/03/when-machines-learn-to-see-like-experts-the-rise-of-vision-language-models-in-manufacturing/26335/)——VLM 落地制造业的行业视角。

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
