# 11：Stable Diffusion——架构与微调

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/04-computer-vision/11-stable-diffusion) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/04-computer-vision/11-stable-diffusion/docs/en.md)。原题：Stable Diffusion — Architecture & Fine-Tuning。原文一句话导语：“Stable Diffusion 是一个在预训练 VAE 的潜空间里运行、通过跨注意力以文本为条件、用一个快速的确定性 ODE 求解器采样、并由无分类器引导操控的 DDPM。”原文元信息：类型 Learn + Use；语言 Python；前置 本阶段第 10 课（Diffusion）、第七阶段第 02 课（Self-Attention）；时长约 75 分钟。

## 零、初学者先读：在 4×64×64 的潜空间里做扩散，再用 LoRA 换风格

> 2026-12-29 新增的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。需要先有本阶段第 10 课（Diffusion）的 DDPM 加噪／去噪直觉与第七阶段第 02 课（Self-Attention）的注意力概念；VAE 本阶段前几课没有单独讲，先记住它就是“编码器把图压成小张量、解码器再把小张量还原成图”的自编码器即可。

### 0.1 先理解这一课在做什么

文生图（text-to-image）要解决的问题是：给一句文字，生成一张 512×512 的彩色图像。最直接的做法是在像素上做扩散（DDPM），但每个训练步都要让 U-Net 看 3×512×512＝786,432 个数，训练和采样都太贵。Stable Diffusion 的做法是先训练一个 VAE，把图像压成 4×64×64 的潜变量（latent），再在这个潜空间里做扩散——计算量只有像素空间的 1/48。文字通过跨注意力（cross-attention）注入 U-Net，无分类器引导（CFG）负责把“听不听话”的强度拧到 7.5 这样的刻度；采样交给调度器，最后用 VAE 解码器还原成图像。想用自己的 10～20 张图改变风格时，不必更新 860M 个参数，只训练一个 10～50 MB 的 LoRA 小适配器就行。

### 0.2 本课术语先翻成白话

- 潜扩散（latent diffusion）＝不在像素图上做扩散，而是在 VAE 压缩出来的 4×64×64 潜变量上做扩散
- 变分自编码器（VAE，variational autoencoder）＝编码器把 3×512×512 图像压成 4×64×64，解码器再还原回图像
- VAE 缩放系数（VAE scale factor，0.18215）＝把 VAE 原始潜变量重新缩放到大致单位方差的常数
- 文本编码器（text encoder）＝CLIP 或 T5，把提示词变成一串 token 嵌入
- 跨注意力（cross-attention）＝潜变量去“看”文本 token 的注意力层，每个分辨率层都有
- U-Net 去噪器（denoiser）＝在给定时间步和文本条件下预测噪声的网络
- 调度器（scheduler，也叫采样器 sampler）＝决定怎样把噪声一步步变成干净潜变量的算法
- 无分类器引导（classifier-free guidance，CFG）＝同时算无条件与条件噪声预测，再按引导尺度 w 外推
- 引导尺度（guidance scale，w）＝CFG 的强度旋钮：0＝无条件，1＝纯条件，>1＝更贴提示词但更少样
- 图生图（img2img）＝把输入图编码成潜变量、加一部分噪声（由强度 strength 控制）、去噪、再解码
- 修复（inpainting）＝只在掩码白色区域重新生成，黑色区域保持不变
- 低秩适配（LoRA，Low-Rank Adaptation）＝冻结基座权重，只训练注入注意力层的低秩小矩阵
- 触发短语（trigger phrase）＝LoRA 模型卡上要求写进提示词、用来打开该风格的词
- ControlNet＝单独训练的结构条件适配器，用边缘、深度、姿态等额外输入引导生成

### 0.3 用小数字走一遍

先把“为什么是 48 倍”算清楚：

~~~text
像素空间：3 × 512 × 512 = 786,432 个数
潜空间：  4 × 64 × 64  = 16,384 个数
比值：    786,432 ÷ 16,384 = 48

换个算法：
  每边缩 8 倍（512 ÷ 64 = 8），空间位置少 8 × 8 = 64 倍；
  通道从 3 变 4（乘以 4/3），净倍数 = 64 ÷ (4/3) = 48。
~~~

再拿 0.1 和 0.5 两个示例噪声预测走一遍 CFG 公式，设 `eps_uncond = 0.1`、`eps_cond = 0.5`，两者之差为 0.4：

| 引导尺度 w | 计算 | 结果 |
|---|---|---|
| 0 | 0.1＋0×0.4 | 0.1（无条件） |
| 1 | 0.1＋1×0.4 | 0.5（纯条件） |
| 2 | 0.1＋2×0.4 | 0.9（外推） |
| 7.5 | 0.1＋7.5×0.4 | 3.1（SD 默认） |

最后算 LoRA 省了多少参数。取一个注意力层 `W_q` 为 640×640，LoRA 秩 r 取原文说的典型范围 4～32：

| r | A 的参数量 640×r | B 的参数量 r×640 | 合计 | 占 W_q（409,600）的比例 |
|---|---|---|---|---|
| 4 | 2,560 | 2,560 | 5,120 | 1.25% |
| 8 | 5,120 | 5,120 | 10,240 | 2.5% |
| 16 | 10,240 | 10,240 | 20,480 | 5% |
| 32 | 20,480 | 20,480 | 40,960 | 10% |

r＝8 时只占原权重的 1/40（2.5%），这就是一个适配器只有 10～50 MB 的原因（适配器体积是原课参考）。以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按原课顺序读六步：第 1 步 `StableDiffusionPipeline` 文生图（加载权重、调 `pipe(...)`）→ 第 2 步换调度器（改 `pipe.scheduler`）→ 第 3 步 `StableDiffusionImg2ImgPipeline` 图生图（调用强度参数 `strength`）→ 第 4 步 `StableDiffusionInpaintPipeline` 修复（传 `mask_image`）→ 第 5 步加载并融合社区 LoRA（`load_lora_weights`、`fuse_lora`）→ 第 6 步 LoRA 训练伪代码（只更新 LoRA 矩阵）。

核心数据结构：`pipe` 是 diffusers 的管线对象，`.scheduler` 是它的调度器属性；`image`／`out` 是 PIL 图像（RGB，512×512）；`mask` 是 PIL 灰度图（`convert("L")`，白色＝重绘、黑色＝保留）；训练里的 `latents` 是 4×64×64 张量（伪代码中乘 0.18215），`noisy_latents` 是加噪后的同形状张量。要记住的旋钮：`guidance_scale`、`num_inference_steps`、`strength`、`lora_scale`、`generator` 的随机种子。

原文缺的导入与衔接（后文第五节呼应）：第 2 步块直接用第 1 步的 `pipe`；第 4 步块用到 `Image` 却没有自己的 `from PIL import Image`，靠第 3 步的导入；第 5 步块也用第 1 步的 `pipe`；第 6 步块标注为 `# Pseudocode`，其中 `vae`、`text_encoder`、`tokenizer`、`unet`、`scheduler`、`dataloader`、`optimizer`、`F`、`batch_size`、`num_train_timesteps` 全部未定义。此外第 3 步的 `img2img` 是另加载的管线对象，第 5 步给 `pipe` 融合的 LoRA 不会自动出现在 `img2img` 上（补充）。第五节给出纯算术断言块与 GPU 端到端 main 骨架。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么把扩散搬进 4×64×64 的潜空间能省 48 倍计算？这个“48”怎么来？

**参考答案：** 像素张量是 3×512×512＝786,432 个数，潜张量是 4×64×64＝16,384 个数，786,432 ÷ 16,384＝48。U-Net 的输入从 3×512×512 变成 4×64×64，每一步要处理的数值个数就只有原来的 1/48。

**问题2：** CFG 的 w＝0、w＝1、w＝7.5 分别是什么意思？

**参考答案：** 公式是 ε＝ε_uncond＋w·(ε_cond−ε_uncond)。w＝0 只剩无条件预测；w＝1 等于纯条件预测；w＝7.5 沿着“条件减无条件”的方向外推到条件预测之外，输出更受提示词约束，但多样性下降（SD 默认 7.5）。

**问题3：** LoRA 训练时哪些参数在更新？为什么一个适配器只有 10～50 MB？

**参考答案：** 只有注入注意力层的小秩分解矩阵 A、B 接收梯度；基座 U-Net、VAE 和文本编码器全部冻结。A、B 的参数量是 d_in×r＋r×d_out，远小于 d_in×d_out（0.3 的 640×640、r＝8 例子里是 10,240 对 409,600，只占 2.5%），所以适配器文件只有 10～50 MB 量级（原课参考）。

能答上这三问，再看下面的管线图与 diffusers 代码就顺了。

---

## 一、这一课解决什么问题？

直接在 512×512 的 RGB 图像上训练 DDPM 代价很高。每个训练步都要反向传播穿过一个看到 3×512×512＝786,432 个输入值的 U-Net，而采样要对同一个 U-Net 做 50 次以上前向传播。在 Stable Diffusion 1.5（2022 年发布）的质量水平上，像素空间的扩散大约需要 256 个 GPU·月的训练，并且在消费级 GPU 上每张图要 10～30 秒。

让开放权重的文生图变得实用的技巧是**潜扩散**（latent diffusion，Rombach 等人，CVPR 2022）。训练一个 VAE，把 3×512×512 图像映射成 4×64×64 的潜变量张量并能反向解码回来，然后在这个潜空间里做扩散。计算量降到原来的 1/48（原文写作 `(3*512*512)/(4*64*64) = 48x`）。在同一块 GPU 上，采样从几十秒降到两秒以内。

几乎所有现代图像生成模型——SDXL、SD3、FLUX、HunyuanDiT、Wan-Video——都是潜扩散模型，只是自编码器、去噪器（U-Net 或 DiT）和文本条件方式各有变化。学会 Stable Diffusion，你就学会了这个模板。

原课学习目标（Learning Objectives）的翻译：

- 梳理一条 Stable Diffusion 管线的五个部件：VAE、文本编码器、U-Net、调度器、安全检查器——并说出每个部件实际在做什么。
- 解释潜扩散，以及为什么在 4×64×64 的潜空间（而不是 3×512×512 的图像）里训练能把计算量减少 48 倍而不损失质量。
- 用 `diffusers` 生成图像，运行图生图（image-to-image）、修复（inpainting）和 ControlNet 引导生成。
- 在小型自定义数据集上用 LoRA 微调 Stable Diffusion，并在推理时加载 LoRA 适配器。

## 二、核心概念与推导

### 2.1 管线总览

原文用一张流程图给出整条管线：

```mermaid
flowchart LR
    TXT["文本提示词"] --> TE["文本编码器<br/>（CLIP-L 或 T5）"]
    TE --> CT["文本<br/>嵌入"]
    NOISE["噪声<br/>4×64×64"] --> UNET["UNet<br/>（带对文本跨注意力的<br/>去噪器）"]
    CT --> UNET
    UNET --> SCHED["调度器<br/>（DPM-Solver++、<br/>Euler）"]
    SCHED --> LATENT["干净潜变量<br/>4×64×64"]
    LATENT --> VAE["VAE 解码器"]
    VAE --> IMG["512×512<br/>RGB 图像"]
    classDef textFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef coreFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef outFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class TXT,TE,CT textFill
    class NOISE,UNET,SCHED coreFill
    class LATENT,VAE,IMG outFill
```

读图两句：文本提示词先由文本编码器变成文本嵌入，从侧边进入 U-Net；噪声张量 4×64×64 也进入 U-Net，U-Net 每一步参考文本嵌入预测噪声，调度器据此把噪声混合回潜变量，得到干净的 4×64×64 潜变量，最后由 VAE 解码器解码成 512×512 的 RGB 图像。（对应原文 mermaid 图翻译重画：蓝色＝文本条件路径（文本提示词、文本编码器、文本嵌入），黄色＝去噪核心（噪声、U-Net、调度器），绿色＝潜变量与输出（干净潜变量、VAE 解码器、RGB 图像）。）

五个部件（原文逐条）：

- **VAE**——冻结的自编码器。编码器把图像变成潜变量（用于 img2img 和训练）。解码器把潜变量变回图像。
- **文本编码器（Text encoder）**——CLIP 文本编码器（SD 1.x／2.x）、CLIP-L＋CLIP-G（SDXL），或 T5-XXL（SD3／FLUX）。它产生一串 token 嵌入。
- **U-Net**——去噪器。它带有跨注意力层，在每个分辨率层级上从潜变量注意文本嵌入。
- **调度器（Scheduler）**——采样算法（DDIM、Euler、DPM-Solver++）。它挑选 sigmas，把预测的噪声混合回潜变量。
- **安全检查器（Safety checker）**——可选的输出图像过滤器，用于过滤 NSFW／违法内容。

（补充：原文列了五个部件，但流程图只画出文本编码器、U-Net、调度器、VAE 四条主路径；安全检查器挂在输出图像之后，属于可选的检查环节，所以没有画进图里。）

### 2.2 无分类器引导（CFG）

纯文本条件训练对每个提示词 `c` 学习 `epsilon_theta(x_t, t, c)`。CFG 训练同一个网络时，把 `c` 以 10% 的概率丢掉（替换为空嵌入），于是得到单个模型，它既能预测条件噪声，也能预测无条件噪声。推理时：

$$\epsilon = \epsilon_{\text{uncond}} + w \cdot (\epsilon_{\text{cond}} - \epsilon_{\text{uncond}})$$

公式解读：$\epsilon$ 是这一步交给调度器的噪声预测；$\epsilon_{\text{cond}}$ 是带着提示词嵌入算出的预测，$\epsilon_{\text{uncond}}$ 是把提示词换成空嵌入算出的预测。括号里的差 $\epsilon_{\text{cond}}-\epsilon_{\text{uncond}}$ 是“提示词把预测往哪边推”的方向；$w$ 决定沿这个方向走多远。$w=0$ 停在无条件预测，$w=1$ 停在条件预测，$w>1$ 越过条件预测继续外推，所以输出更贴着提示词，但多样性下降。SD 默认 $w=7.5$。它叫“引导”而不是简单的“插值”，正因为 $w$ 可以大于 1。

`w` 是引导尺度（guidance scale）。`w=0` 是无条件，`w=1` 是纯条件，`w>1` 把输出推向“更受提示词条件约束”，代价是多样性。SD 的默认值是 `w=7.5`。

CFG 是文生图能达到生产质量的原因。没有它，提示词只会弱弱地偏置输出；有了它，提示词占主导地位。

### 2.3 潜空间几何

VAE 的 4 通道潜变量不只是压缩后的图像。它是一个流形：在这里，算术大致对应语义编辑（提示词工程与插值都住在这里），也是扩散 U-Net 被训练来花掉全部建模预算的地方。解码一个随机的 4×64×64 潜变量不会得到一张看起来随机的图像——它会得到垃圾，因为只有潜空间中一个特定的子流形才能解码成有效图像。

两个推论：

1. **图生图（Img2img）**＝把图像编码成潜变量，加入部分噪声，运行去噪器，再解码。图像结构得以保留，因为编码接近可逆；内容则根据提示词改变。
2. **修复（Inpainting）**＝与图生图相同，但去噪器只更新被掩码覆盖的区域；未被掩码的区域保持在编码后的潜变量上。

### 2.4 U-Net 架构

SD 的 U-Net 是第 10 课 TinyUNet 的大号版本，多了三样东西：

- **Transformer 块**：出现在每个空间分辨率上，包含自注意力＋对文本嵌入的跨注意力。
- **时间嵌入（Time embedding）**：对正弦编码过一个 MLP。
- **跳跃连接（Skip connections）**：在编码器与解码器之间、相同分辨率处相连。

SD 1.5 的总参数量：约 860M。SDXL：约 2.6B。FLUX：约 12B。参数量的跃升主要发生在注意力层。

### 2.5 LoRA 微调

完整微调 Stable Diffusion 需要 20+ GB 显存，并更新 860M 个参数。LoRA（Low-Rank Adaptation，低秩适配）让基座模型保持冻结，向注意力层注入小的秩分解矩阵。一个 SD 的 LoRA 适配器通常为 10～50 MB，在单块消费级 GPU 上训练 10～60 分钟，推理时作为即插即用的修改加载。

原文用一段无语言标注的示意块说明 LoRA 的结构：

~~~text
原始权重：W_q : (d_in, d_out)   冻结
LoRA：    W_q + alpha * (A @ B)   其中 A : (d_in, r)，B : (r, d_out)

r 通常取 4～32。
~~~

LoRA 几乎是每一个社区微调模型的发布方式。CivitAI 和 Hugging Face 上托管着数以百万计的 LoRA。

### 2.6 你会遇到的调度器

- **DDIM**——确定性，约 50 步，简单。
- **Euler ancestral（欧拉祖先采样器）**——随机，30～50 步，样本稍微更有创意。
- **DPM-Solver++ 2M Karras**——确定性，20～30 步，生产默认。
- **LCM／TCD／Turbo**——一致性模型与蒸馏变体；1～4 步，代价是质量有所下降。

在 `diffusers` 里换调度器是一行改动，有时不用任何重新训练就能修好样本问题。

原文此处配有名为 cv3-latent-compression 的插图（本笔记未收录原图）。

## 三、操作前准备

前置知识：本阶段第 10 课（Diffusion）的 DDPM 加噪／去噪过程与 TinyUNet，第七阶段第 02 课（Self-Attention）的注意力机制；如果对 U-Net 的编码器—解码器结构与跳跃连接不熟，回看[第07课](<07：语义分割——U-Net.md>)。CLIP／T5 文本编码器、VAE 不是本阶段前几课的内容，本课只要求知道它们各自把什么变成什么。

运行环境：Windows 与 WSL 均可；建议 Python 3.9 以上（补充，以所装 PyTorch／diffusers 的版本要求为准）。原课代码以 CUDA GPU 为前提（`.to("cuda")`、`torch.Generator("cuda")`），需要可用的 NVIDIA GPU 和带 CUDA 支持的 PyTorch；仅 CPU 环境无法按原文照抄运行（补充）。第 1、3、4 步的 `from_pretrained` 会联网下载模型权重，第 5 步会下载社区 LoRA 权重，离线环境需预先缓存。第 3、4 步还要读取本地的 `dog.png` 与 `dog_mask.png`（后者原文未提供）。

依赖按原文 import 汇总：`torch`；`diffusers` 的 `StableDiffusionPipeline`、`DPMSolverMultistepScheduler`、`EulerAncestralDiscreteScheduler`、`StableDiffusionImg2ImgPipeline`、`StableDiffusionInpaintPipeline`；`PIL`（Pillow）的 `Image`。第 6 步伪代码涉及 `torch.nn.functional`（记作 `F`）、`vae`、`text_encoder`、`tokenizer`、`unet`、`scheduler`、`dataloader`、`optimizer`，这些对象由 diffusers／transformers／peft 生态提供；LoRA 权重文件是 `.safetensors` 格式。原文未给安装命令，下面按需补充：

~~~bash
# 本块中文说明：补充安装本课依赖（原文未给安装命令，未执行）。
python -m pip install torch diffusers transformers accelerate safetensors pillow peft
~~~

先激活你已有的 Python 虚拟环境；上文安装命令只供你按需执行，本次没有替你安装、下载模型或运行任何代码。

原文缺的导入声明（供第五节呼应）：第 2 步块只改 `pipe.scheduler`，`pipe` 来自第 1 步；第 4 步块用到 `Image`，但只在第 3 步块里有 `from PIL import Image`；第 5 步块同样依赖第 1 步的 `pipe`；第 6 步块是明确标注的伪代码，没有任何导入语句，变量全部来自外部。按顺序放在同一文件里，第 1→5 步可以衔接（第 4 步需要自备掩码文件），第 6 步不能直接运行。

## 四、Build It：原课分步代码与中文讲解

原课 Build It 开头说明：“本课端到端使用 `diffusers`，而不是从零重建 Stable Diffusion。你可能想重建的那些部件（VAE、文本编码器、U-Net、调度器）各自都是独立课程的主题；这里的目标是熟练使用生产 API。”原课 Build It 共 6 步、每步 1 个 python 代码块，共 6 个 python 块（Use It 没有代码块）。以下代码逐字转录（块之间的依赖见第三节，补齐方式见第五节）。

### 4.1 第 1 步：文生图

原文只给代码、没有导语；加载 `runwayml/stable-diffusion-v1-5` 管线，用一条英文提示词生成图像并保存。

~~~python
# 本块中文说明：用 diffusers 的 StableDiffusionPipeline 文生图并保存为 dog.png。
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
).to("cuda")

image = pipe(
    prompt="a dog riding a skateboard in tokyo, studio ghibli style",
    guidance_scale=7.5,
    num_inference_steps=25,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("dog.png")
~~~

原文说明：`float16` 把显存减半，而且没有可见的质量损失。默认 DPM-Solver++ 下 `num_inference_steps=25` 与 DDIM 的 `num_inference_steps=50` 效果相当。

核对（补充）：这两句是原课参考，本笔记未运行验证。“默认 DPM-Solver++”这一点与 SD 1.5 权重仓库的管线配置有出入——该仓库的 `model_index.json` 默认调度器通常是 PNDM，第 2 步正是手动把调度器换成 DPM-Solver++（见第七节第 2 条与第十一节）。代码本身：`torch_dtype=torch.float16` 把权重加载为半精度；`guidance_scale=7.5` 对应 2.2 节的 SD 默认引导尺度；`manual_seed(42)` 固定噪声，便于复现；`.images[0]` 从返回的列表里取第一张 PIL 图像；`image.save("dog.png")` 把它存到当前目录。

### 4.2 第 2 步：更换调度器

原文只给代码、没有导语；用 `from_config` 从旧调度器的配置构造新调度器并赋给 `pipe.scheduler`。

~~~python
# 本块中文说明：保留旧配置，把管线调度器依次换成 DPM-Solver++ 与 Euler ancestral。
from diffusers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler

pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
~~~

原文说明：调度器状态与 U-Net 权重是解耦的。你可以用 DDPM 训练，再用任意调度器采样。

核对（补充）：两行赋值是覆盖关系——第二行执行后，`pipe.scheduler` 是 `EulerAncestralDiscreteScheduler`，第一行的 `DPMSolverMultistepScheduler` 不会保留；想用 DPM-Solver++ 就只保留第一行。要用的具体求解器阶数与 Karras sigma 选项，以调度器配置为准。本块依赖第 1 步定义的 `pipe`，单独粘贴会报未定义。

### 4.3 第 3 步：图生图

原文只给代码、没有导语；加载图生图管线，读入上一步保存的图像，按 `strength=0.6` 重新生成。

~~~python
# 本块中文说明：加载 StableDiffusionImg2ImgPipeline，对 dog.png 做 strength=0.6 的风格化。
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
).to("cuda")

init_image = Image.open("dog.png").convert("RGB").resize((512, 512))
out = img2img(
    prompt="a dog riding a skateboard, oil painting",
    image=init_image,
    strength=0.6,
    guidance_scale=7.5,
).images[0]
~~~

原文说明：`strength` 是去噪之前要加多少噪声（0.0＝不变，1.0＝完全重新生成）。0.5～0.7 是风格迁移的标准区间。

核对（补充）：`init_image` 用 `Image.open("dog.png").convert("RGB").resize((512, 512))` 读入第 1 步的结果并统一尺寸；`img2img` 是新加载的 `StableDiffusionImg2ImgPipeline` 对象，和第 1 步的 `pipe` 不是同一个对象；输出取 `.images[0]` 赋给 `out`，本块没有保存文件。`strength=0.6` 落在原文给出的 0.5～0.7 标准区间内。

### 4.4 第 4 步：修复

原文只给代码、没有导语；加载专门的修复管线，传入图像与掩码，把提示词改成 `a cat` 重绘掩码区域。

~~~python
# 本块中文说明：加载 StableDiffusionInpaintPipeline，按掩码对 dog.png 做局部重绘。
from diffusers import StableDiffusionInpaintPipeline

inpaint = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float16,
).to("cuda")

image = Image.open("dog.png").convert("RGB").resize((512, 512))
mask = Image.open("dog_mask.png").convert("L").resize((512, 512))

out = inpaint(
    prompt="a cat",
    image=image,
    mask_image=mask,
    guidance_scale=7.5,
).images[0]
~~~

原文说明：掩码里的白色像素是要重新生成的区域。黑色像素被保留。

核对（补充）：`mask` 以 `convert("L")` 读成单通道灰度图，再通过 `mask_image=mask` 传进修复管线；本块用到 `Image`，依赖第 3 步的 `from PIL import Image`；`dog_mask.png` 原文没有提供，需自备（白色＝重绘）。这里加载的是专门的 `runwayml/stable-diffusion-inpainting` 权重，不是第 1 步的普通权重；`image` 变量在本块被重新赋值，`out` 覆盖了第 3 步的同名变量。

### 4.5 第 5 步：加载 LoRA

原文只给代码、没有导语；给第 1 步的 `pipe` 加载社区 LoRA 权重、融合进权重，并用触发短语生成新图。

~~~python
# 本块中文说明：给管线加载吉卜力风格 LoRA、按 lora_scale=0.8 融合，并用触发短语生成图像。
pipe.load_lora_weights(
    "artificialguybr/studioghibli-redmond-1-5v-studio-ghibli-lora-for-liberteredmond-sd-1-5",
    weight_name="StudioGhibliRedmond-15V-LiberteRedmond-StdGBRedmAF-StudioGhibli.safetensors",
)
pipe.fuse_lora(lora_scale=0.8)

image = pipe(prompt="a village square, StdGBRedmAF, Studio Ghibli").images[0]
~~~

原文说明：模型卡里的触发短语（`StdGBRedmAF, Studio Ghibli`）打开风格开关。`lora_scale` 控制强度；0.0＝无效果，1.0＝完全效果。`fuse_lora` 为了速度把适配器原地烘进权重，但会妨碍切换。加载另一个适配器之前要先调用 `pipe.unfuse_lora()`。

核对（补充）：本块依赖第 1 步的 `pipe`（`StableDiffusionPipeline` 实例）；仓库名与 `.safetensors` 文件名都很长，是社区发布的某个吉卜力风格 LoRA 的例子，若失效可换任意带模型卡的 LoRA 并照它的触发短语改写提示词。融合之后再调用 `pipe(prompt=...)` 不需要额外的 LoRA 参数；输出同样取 `.images[0]`，本块没有保存文件。想让第 3 步的 `img2img` 也带上这个 LoRA，需要对 `img2img` 对象另行加载（补充）。

### 4.6 第 6 步：LoRA 训练（草图）

原文说明：“真正的 LoRA 训练住在 `peft` 或 `diffusers.training` 里。要点如下：”

~~~python
# 本块中文说明：LoRA 训练的单步循环伪代码（原文标注 Pseudocode，不可直接运行）。
# Pseudocode
for step, batch in enumerate(dataloader):
    images, prompts = batch
    latents = vae.encode(images).latent_dist.sample() * 0.18215

    t = torch.randint(0, num_train_timesteps, (batch_size,))
    noise = torch.randn_like(latents)
    noisy_latents = scheduler.add_noise(latents, noise, t)

    text_emb = text_encoder(tokenizer(prompts))

    pred_noise = unet(noisy_latents, t, text_emb)  # LoRA weights injected here

    loss = F.mse_loss(pred_noise, noise)
    loss.backward()
    optimizer.step()
~~~

原文说明：只有 LoRA 矩阵接收梯度；基座 U-Net、VAE 和文本编码器都是冻结的。batch size 为 1 并开启梯度检查点（gradient checkpointing）时，这能装进 8 GB 显存。

核对（补充）：块内第一行注释 `# Pseudocode` 是原文自带；它展示的是一步训练循环的骨架——VAE 编码图像得到潜变量并乘 0.18215（见 2.5 与 Key Terms 的 VAE 缩放系数），随机采样时间步 `t`，用调度器的 `add_noise` 加噪，文本编码器处理提示词，U-Net 预测噪声，MSE 损失对照真实噪声，反向传播并更新优化器。块中 `vae`、`text_encoder`、`tokenizer`、`unet`、`scheduler`、`dataloader`、`optimizer`、`F`、`batch_size`、`num_train_timesteps` 都没有在本课里定义，也没有导入语句，不能直接运行；真实训练请用原文指出的 `peft` 或 `diffusers.training`。“8 GB 显存”是原课参考，需实际运行核对。

## 五、把代码运行起来：补充入口与检查

原文第 1→5 步按顺序放在同一文件里可以衔接（第 4 步需自备 `dog_mask.png`），第 6 步是伪代码。下面有两个补充块：第一块是纯算术的可手算断言，把 0.3 的算例写成可执行检查；第二块是把第 1～5 步串成 main 的 GPU 端到端骨架，需要 CUDA 与联网下载权重。**本篇不运行任何代码，以下数值以实际运行为准。**

~~~python
# 本块中文说明：补充的可手算算术断言（只做算术，未执行，数值以实际运行为准）。
def check_arithmetic():
    # 可手算预期：3×512×512 = 786432，4×64×64 = 16384，比值恰为 48。
    assert 3 * 512 * 512 == 786432
    assert 4 * 64 * 64 == 16384
    assert (3 * 512 * 512) / (4 * 64 * 64) == 48.0
    # 可手算预期：每边缩 8 倍，空间位置少 64 倍；通道 3→4，净倍数 64 ÷ (4/3) = 48。
    assert 512 // 64 == 8
    assert 8 * 8 == 64
    assert abs(64 / (4 / 3) - 48) < 1e-12

    def cfg(eps_uncond, eps_cond, w):
        return eps_uncond + w * (eps_cond - eps_uncond)

    # 可手算预期（算例 eps_uncond=0.1、eps_cond=0.5，差为 0.4）：
    # w=0 → 0.1；w=1 → 0.5；w=2 → 0.9；w=7.5 → 0.1 + 7.5×0.4 = 3.1。
    assert abs(cfg(0.1, 0.5, 0.0) - 0.1) < 1e-12
    assert abs(cfg(0.1, 0.5, 1.0) - 0.5) < 1e-12
    assert abs(cfg(0.1, 0.5, 2.0) - 0.9) < 1e-12
    assert abs(cfg(0.1, 0.5, 7.5) - 3.1) < 1e-12

    # 可手算预期：d_in=d_out=640 时，r=4/8/16/32 的 LoRA 参数量
    # 依次为 5120、10240、20480、40960，占 409600 的 1.25%／2.5%／5%／10%。
    d_in, d_out = 640, 640
    base_params = d_in * d_out
    assert base_params == 409600
    expected_params = {4: 5120, 8: 10240, 16: 20480, 32: 40960}
    expected_ratio = {4: 0.0125, 8: 0.025, 16: 0.05, 32: 0.1}
    for r, params in expected_params.items():
        lora_params = d_in * r + r * d_out
        assert lora_params == params
        assert abs(lora_params / base_params - expected_ratio[r]) < 1e-12

    print("可手算断言全部通过（本块未执行，以实际运行为准）")


if __name__ == "__main__":
    check_arithmetic()
~~~

~~~python
# 本块中文说明：补充把第 1～5 步串成 main 的 GPU 端到端骨架（需 CUDA 与模型权重，未执行）。
import torch
from PIL import Image
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    DPMSolverMultistepScheduler,
)

def generate(pipe, prompt):
    # 与第 1 步一致：guidance_scale=7.5、25 步、固定随机种子 42。
    return pipe(
        prompt=prompt,
        guidance_scale=7.5,
        num_inference_steps=25,
        generator=torch.Generator("cuda").manual_seed(42),
    ).images[0]

def main():
    # 第 1 步：文生图。
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
    ).to("cuda")
    image = generate(pipe, "a dog riding a skateboard in tokyo, studio ghibli style")
    image.save("dog.png")
    # 需实际运行核对：SD 1.5 默认输出 512×512，image.size 与耗时需实际运行打印。
    print("step 1 size:", image.size)

    # 第 2 步：只保留 DPM-Solver++ 一行；原文连续两行赋值时以第二行为准。
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # 第 3 步：图生图，读入刚保存的 dog.png。
    img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
    ).to("cuda")
    init_image = Image.open("dog.png").convert("RGB").resize((512, 512))
    out = img2img(
        prompt="a dog riding a skateboard, oil painting",
        image=init_image,
        strength=0.6,
        guidance_scale=7.5,
    ).images[0]
    out.save("dog_oil.png")

    # 第 4 步：在原课里加载 StableDiffusionInpaintPipeline 并传入自备的 dog_mask.png；
    # 掩码要自己准备（白色＝重绘，黑色＝保留），这里不生成假掩码。
    # 第 5 步：加载社区 LoRA 并融合后生成。
    pipe.load_lora_weights(
        "artificialguybr/studioghibli-redmond-1-5v-studio-ghibli-lora-for-liberteredmond-sd-1-5",
        weight_name="StudioGhibliRedmond-15V-LiberteRedmond-StdGBRedmAF-StudioGhibli.safetensors",
    )
    pipe.fuse_lora(lora_scale=0.8)
    lora_image = pipe(prompt="a village square, StdGBRedmAF, Studio Ghibli").images[0]
    lora_image.save("village.png")
    # 第 6 步是训练伪代码，不在推理 main 里；真实训练见 peft 或 diffusers.training。

if __name__ == "__main__":
    main()
~~~

补充检查方法：先跑第一块的算术断言，确认 48 倍压缩、CFG 的四个算例点、LoRA 四种秩的参数量与占比都对得上 0.3；再在具备 CUDA 的机器上跑第二块，确认三步生成都产出 512×512 图像（需实际运行核对）。第 1 步输出的 `image.size`、第 1 步说明中的“25 步 DPM-Solver++ 与 50 步 DDIM 效果相当”、第 4 步的掩码文件 `dog_mask.png` 的来源、LoRA 仓库是否仍可访问、LoRA 训练草图里的 8 GB 显存，都无法手算，需实际运行核对。本次未执行任何代码、未下载模型。

## 六、Use It：使用现成工具

原文说：在生产中，你实际要做的决策是：

- **模型家族（Model family）**：SD 1.5 用于开源社区的微调模型，SDXL 用于更高保真度，SD3／FLUX 用于最先进水平与严格的许可要求。
- **调度器（Scheduler）**：20～30 步用 DPM-Solver++ 2M Karras；延迟要求低于 1 秒时用 LCM-LoRA。
- **精度（Precision）**：4080／4090 上用 `float16`，A100 及更新的显卡上用 `bfloat16`，显存紧张时用 `int8`（通过 `bitsandbytes`）。
- **条件控制（Conditioning）**：纯文本就能用；想要更强控制，就在基础管线之上加 ControlNet（canny、深度、姿态）。

做批量生成时，`AUTO1111`／`ComfyUI` 是社区工具（补充：`AUTO1111` 即社区常说的 AUTOMATIC1111 WebUI，原文写作 AUTO1111）；做生产 API 时，用 `diffusers`＋`accelerate`，或用 `optimum-nvidia` 配合 TensorRT 编译。

核对声明（补充）：原文 Use It 是决策建议、没有代码块；其中的模型家族、显卡型号、精度、调度器步数与工具名称都是原课参考与当时经验（Key Terms 里还明确出现 2026 年的时效口径），不是本机实测，也不构成在你的硬件或许可证条件下的保证。

## 七、失败模式、原文边界与工程注意

1. 代码默认 CUDA 环境（原文隐含＋补充）：`.to("cuda")` 与 `torch.Generator("cuda")` 要求可用的 NVIDIA GPU 与 CUDA 版 PyTorch；`from_pretrained` 还会联网下载权重。没有 CUDA 或离线环境时，按原文照抄第 1 步就会失败，需要改用 CPU／已缓存权重并相应改写法。
2. 第 2 步连续两行赋值是覆盖关系（补充）：第二行会覆盖第一行，最终调度器是 Euler ancestral；想用 DPM-Solver++ 只保留第一行。另外原文第 1 步把管线默认调度器称为 DPM-Solver++，这与 SD 1.5 权重仓库默认用 PNDM 的常见情况不符，第 2 步才显式替换（见第十一节）。
3. `fuse_lora` 会妨碍切换，`lora_scale` 与触发短语别漏（原文）：`fuse_lora` 把适配器原地烘进权重以提速，加载另一个适配器前要先 `pipe.unfuse_lora()`；`lora_scale` 0.0 表示无效果、1.0 表示完全效果；触发短语要写进提示词（本课例子是 `StdGBRedmAF, Studio Ghibli`），否则风格可能不出现。
4. 随机潜变量解码出来是垃圾（原文）：4 通道潜变量中只有特定子流形能解码成有效图像，不要把随机 4×64×64 张量直接喂给 VAE 解码器；原文说潜空间算术“大致”对应语义编辑，这种对应是粗糙的，不能当作精确操作使用（补充）。
5. LoRA 训练示例是伪代码（原文＋补充）：原文自己标注了 `# Pseudocode`，所有张量、模型、优化器都没有定义，真实训练在 `peft` 或 `diffusers.training`；唯一更新的参数是 LoRA 矩阵，基座 U-Net、VAE、文本编码器冻结，batch size 1 加梯度检查点能装进 8 GB 显存（原文，原课参考，本次未运行）。
6. 0.18215 不是跨模型通用常数（原文＋补充）：Key Terms 说它硬编码在每条 SD 管线里；自己写训练循环时确实会看到 `vae.encode(...).latent_dist.sample() * 0.18215`，但换用其他 VAE 家族时应以所加载 VAE 配置的 `scaling_factor` 为准，不能默认照抄（补充）。
7. 图生图与修复的输入边界（原文＋补充）：`strength` 0.0 等于不改图、1.0 等于完全重新生成，风格迁移常用 0.5～0.7；修复的掩码白色重绘、黑色保留，而且 `dog_mask.png` 原课并未提供，需要自己制作。`img2img` 与 `inpaint` 是独立加载的管线，第 5 步融合到 `pipe` 上的 LoRA 不会同步到它们（补充）。
8. 原文数值都是原课参考（原文边界）：SD 1.5 约 860M、SDXL 约 2.6B、FLUX 约 12B、256 个 GPU·月、每张 10～30 秒与两秒以内、LoRA 适配器 10～50 MB 与训练 10～60 分钟、8 GB 显存，本笔记均未复现；2.6 节“生产默认”与 Use It 的调度器／显卡建议带有时间敏感性（补充）。

## 八、Ship It：本课可复用的中文检查模板

原课 Ship It 的产出清单（两个文件）：

- `outputs/prompt-sd-pipeline-planner.md`——一个提示词：给定延迟预算、保真度目标与许可约束，挑选 SD 1.5／SDXL／SD3／FLUX，并给出调度器与精度。
- `outputs/skill-lora-training-setup.md`——一个技能：为自定义数据集写出完整的 LoRA 训练配置，包括说明文字（captions）、秩、batch size 与学习率。

本课可复用的中文检查模板（按本课要点整理，补充）：

~~~markdown
检查 Stable Diffusion 方案：
1. 管线五件套：确认所选权重里 VAE、文本编码器、U-Net、调度器、安全检查器分别是什么；安全检查器保留还是关闭、理由写清楚。
2. 模型家族选择：按延迟预算、保真度目标、许可约束在 SD 1.5／SDXL／SD3／FLUX 中选型；写明权重来源与许可证。
3. 调参记录：逐项记录 guidance_scale、num_inference_steps、scheduler、精度（float16／bfloat16／int8）与随机种子；换调度器时注明是否保留原默认，连续赋值时以最后一行为准。
4. 条件控制：纯文本不够时再加 ControlNet（canny／深度／姿态／分割），写明控制图来源与权重；说明纯文本 + CFG 的基线效果。
5. 图生图与修复：记录 strength（风格迁移常用 0.5～0.7）与掩码约定（白色＝重绘，黑色＝保留）；写清掩码如何生成，保证可复现。
6. LoRA 使用：记录基础模型、LoRA 仓库与权重文件名、触发短语、lora_scale（0.0 无效果～1.0 完全效果）；切换适配器前先 unfuse_lora；img2img／inpaint 管线需要另行加载 LoRA。
7. LoRA 自训配置：数据集张数与说明文字、秩（常用 4～32）、学习率、batch size、训练步数、是否开启梯度检查点、显存占用；声明基座 U-Net、VAE、文本编码器冻结。
8. 数值声明：所有参数量、耗时、显存、适配器大小都区分“原课参考”与“实际运行结果”；未运行的代码与断言不得写成实测结论。
~~~

## 九、Exercises：保留原课练习与验收方法

1. **（Easy）** 用 `guidance_scale` 取 `[1, 3, 5, 7.5, 10, 15]` 生成同一个提示词。描述图像如何变化。在哪个引导值开始出现伪影？验收标准：固定模型、提示词、调度器、步数与随机种子，只改变 `guidance_scale`；逐档描述“更贴题／更饱和／出现过饱和伪影”的变化，指出伪影首次出现的档位并保存对应图像；结论能用 2.2 节公式解释（w＞1 沿条件方向外推、以多样性为代价），数值与观感需实际运行核对（补充）。
2. **（Medium）** 任选一张真实照片，用 `StableDiffusionImg2ImgPipeline` 在 `strength` 取 `[0.2, 0.4, 0.6, 0.8, 1.0]` 下运行。哪个强度能在改变风格的同时保留构图？为什么 1.0 会完全忽略输入？验收标准：固定输入图、提示词、引导尺度与随机种子，只改变 `strength`，给出五档对照图；指出保留构图且改变风格的档位（原文给出风格迁移常用区间 0.5～0.7）；用原文定义解释 0.0＝不变、1.0＝完全重新生成，因而 1.0 等价于不参考输入（2.3 节：编码接近可逆，`strength` 控制加多少噪声）（补充）。
3. **（Hard）** 用某个单一主体（宠物、标志、角色）的 10～20 张图像训练一个 LoRA，并生成包含该主体的新场景。报告产生最佳身份保持、且不过拟合输入图像的 LoRA 秩和训练步数。验收标准：数据集为 10～20 张同一主体图像并写好含触发短语的说明文字；报告秩（原文常见 4～32）、训练步数、学习率、batch size、训练耗时与显存；展示若干未在训练集中出现的新场景，分别评估主体身份保持与提示词遵循度；说明如何判断没有过拟合（如新场景中的主体仍可辨认、背景不照抄训练图）；训练与生成结果需实际运行，不能只给配置（补充）。

## 十、术语与完成标准

原课 Key Terms 表（8 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| 潜扩散（Latent diffusion） | “在潜变量里扩散” | 在 VAE 潜空间（4×64×64）而不是像素空间（3×512×512）里跑整个 DDPM；48 倍计算节省 |
| VAE 缩放系数（VAE scale factor） | “0.18215” | 把 VAE 的原始潜变量重新缩放到大致单位方差的常数；硬编码在每条 SD 管线里 |
| 无分类器引导（Classifier-free guidance） | “CFG” | 混合条件噪声预测与无条件噪声预测；影响力最大的单个推理旋钮 |
| 调度器（Scheduler） | “采样器” | 把噪声＋模型预测变成一条去噪潜变量轨迹的算法 |
| LoRA | “低秩适配器” | 小规模秩分解矩阵，用来微调注意力层而不动基座权重 |
| 跨注意力（Cross-attention） | “文图注意力” | 从潜变量 token 到文本 token 的注意力；在每个 U-Net 层级注入提示词信息 |
| ControlNet | “结构条件” | 一个单独训练的适配器，用额外输入（canny、深度、姿态、分割）引导 SD |
| DPM-Solver++ | “默认调度器” | 二阶确定性 ODE 求解器；2026 年在低步数（20～30 步）下质量最好 |

完成检查：

- 能说出管线五个部件各自做什么，并复述 2.1 的流程图。
- 能手算 48 倍压缩：3×512×512 与 4×64×64 的比值。
- 能写出 CFG 公式并说明 w＝0、1、7.5 的含义。
- 能解释潜空间几何的两个推论（img2img、inpainting），以及为什么随机潜变量解码出垃圾。
- 能说出 U-Net 相对 TinyUNet 的三个增项，以及参数量跃升主要来自注意力层。
- 能计算 LoRA 的参数占比（640×640、r＝8 时为 2.5%），并解释 `fuse_lora` 与 `unfuse_lora` 的取舍。
- 能列出 2.6 的四种调度器特点，并说明换调度器为什么只需一行。

## 十一、验证范围与来源许可

本次整理记录（2026-12-29）：本篇为新笔记，按新标准从头撰写。原文内容全译情况：Learning Objectives 4 条、The Problem 3 段、The Concept 6 个小节（2.1–2.6）、Build It 6 步（6 个 python 块）、Use It 4 条决策与 1 段工具说明（原文无代码块）、Ship It 2 个产出、Exercises 3 题、Key Terms 8 个术语、Further Reading 4 条。译入并重画 mermaid 图 1 张（管线总览，按本库规范改为三色 classDef）；原文 1 个 math 块（CFG 公式）转为 $$ 并配公式解读；原文没有 `$…$` 行内公式；原文 1 个无语言围栏（LoRA 权重结构 ASCII 示意）转为 ~~~text 并翻译英文标注；原文 1 处 figure 引用（cv3-latent-compression）按原位置保留提及、未收录原图。原文代码块之间的依赖（第 2、5 步依赖第 1 步的 `pipe`，第 4 步依赖第 3 步的 `Image`，第 6 步是未定义变量的伪代码）已在第三节与 0.4 说明，第五节补充纯算术断言与 GPU 端到端 main 骨架。勘误与出入说明：原文第 1 步把管线默认调度器说成 DPM-Solver++，而 SD 1.5 权重仓库的管线配置默认调度器通常为 PNDM，第 2 步才手动替换（见第七节第 2 条）；原文第 2 步连续两行调度器赋值是覆盖关系（见 4.2）；原文 Key Terms 的“硬编码”说法按补充降级为“以所加载 VAE 配置为准”；其余按原文译出，未发现需要改动原文数值的勘误。代码块逐字转录，未改逻辑；本次未运行任何代码，正文 python 代码块仅做 ast.parse 静态语法检查（结果如下）。

静态检查结果（2026-12-29，临时脚本 p4check_11.py 存于 `C:\Users\FTS5S40\AppData\Local\Temp\opencode`）：

- 正文 python 代码块共 8 个（原文逐字转录 6 个＋第五节补充 2 个），全部通过 `ast.parse` 静态语法检查（8/8）。
- 原文 6 个 python 块与笔记中对应的 6 个块去掉首行中文说明后逐字一致（原块行数依次为 15、4、15、16、7、16）。
- 围栏外（行内代码内按规则原样保留的引号除外）未发现半角直引号与直角引号。
- 标题结构：零～十一全部在位；0.1–0.5、2.1–2.6、4.1–4.6 编号连续；mermaid 图 1 张含三色 classDef、无虚线边；$$ 公式 1 处并配公式解读。
- 0.3 节与第五节的算术（786,432÷16,384＝48、64÷(4/3)＝48、CFG 四档 0.1／0.5／0.9／3.1、LoRA 四种秩的参数量 5,120／10,240／20,480／40,960 及占比 1.25%／2.5%／5%／10%）另用同一临时脚本的算术断言复核一致；本次未运行任何原文或补充 Python 代码，未下载模型。

原文 Further Reading 部分的中译：

- [High-Resolution Image Synthesis with Latent Diffusion (Rombach et al., 2022)](https://arxiv.org/abs/2112.10752)——Stable Diffusion 论文；包含为这一设计做论证的每一项消融实验。
- [Classifier-Free Diffusion Guidance (Ho & Salimans, 2022)](https://arxiv.org/abs/2207.12598)——CFG 论文。
- [LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)](https://arxiv.org/abs/2106.09685)——LoRA 起家于 NLP；它几乎不做改动就迁移到了 SD。
- [diffusers documentation](https://huggingface.co/docs/diffusers)——每条 SD／SDXL／SD3／FLUX 管线的参考。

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
