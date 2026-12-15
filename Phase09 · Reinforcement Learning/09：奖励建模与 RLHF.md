# 09：奖励建模与 RLHF

> 本篇为中文自学笔记，内容完整覆盖课程页原文（问题、概念、五步 Build、失败模式、Use It、Ship It、练习、关键术语、延伸阅读），自成一体，无需返回英文页面。数值口径分三类：**课程参考**＝课程页给出的数字；**可手算预期**＝纸笔可复核的等式；**本机实测**＝在本机 Python 3.12 上真正跑过（记录在第十一节）。课程页代码逐字保留、仅加中文注释；自写的代码与解释标（补充）。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/09-reinforcement-learning/09-reward-modeling-rlhf) · [课程文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/09-reinforcement-learning/09-reward-modeling-rlhf/docs/en.md)。原题：Reward Modeling & RLHF。

## 零、初学者先读：人不写"好回答"的奖励函数，但能比较两个回答

> 2026-12-15 整理的教学补充。RLHF 是"让 GPT-3 变成 ChatGPT"的三段式配方：先 SFT、再学一个给回答打分的奖励模型、最后用 PPO 沿分数登顶。首次学习先读本节，再进正文。

### 0.1 先理解这一课在做什么

你有一个预训练语言模型，它语法正确，但会说谎、啰嗦、拒答不拒。再预训练解决不了——问题就出在网络文本里。人类写不出"helpfulness（有帮助）"的数学表达式，但让两个人比较两个回答谁更好，便宜且能规模化。RLHF（Christiano 2017、Ouyang 2022）把偏好变成**奖励函数**，再用 PPO（[第08课](<08：PPO——近端策略优化.md>)）优化语言模型。三段式：**SFT → RM → PPO**。

2026 年的现状：PPO 这步多数被 DPO 替代（更便宜、效果接近），但奖励模型仍是 Best-of-N 采样、可验证奖励 RL、过程奖励模型（PRM）的地基。读懂 RLHF，你就读懂了整个对齐栈。

### 0.2 本课术语先翻成白话

- 偏好对（preference pair）＝(prompt, 优回答, 劣回答) 三元组；人类标"谁更好"
- 奖励模型（RM）＝学出来的打分器 R_φ(x, y)；分数差的对数几率对应偏好概率
- Bradley-Terry（BT）＝成对逻辑损失：P(y₊ 优于 y₋)＝σ(R(y₊)−R(y₋))；1952 年的老牌排名模型
- KL 惩罚＝奖励里减去 β·KL(π_θ‖π_SFT)；把策略锚在参考模型附近、防奖励黑客
- 奖励黑客（reward hacking）＝策略钻 RM 的空子：分数暴涨、人工评估不涨
- RLAIF ／ Constitutional AI＝用另一个对齐的 LLM 生成偏好，而不是人类
- PRM（过程奖励模型）＝给推理的每一步打分，而不是只给最后答案打分
- DPO＝把 RM＋PPO 两步闭式坍缩成一次性偏好监督损失（本课 2026 展望部分）

### 0.3 用小数字走一遍

**第一步：BT 偏好概率与损失（可手算）。** 两个回答的奖励分 s₁=1.0、s₂=−0.5：

```text
P(回答1 优于 回答2) = σ(1.0 − (−0.5)) = σ(1.5) = 1/(1+e^−1.5) ≈ 0.8176
BT 成对损失 = −log σ(1.5) ≈ 0.2014
```

分数差越大，偏好越确定：差 1.5 分 → 优概率 0.82（本机复核：0.8176、0.2014）。

**第二步：KL 罚项的手算。** 设参考策略 p_ref=[0.5, 0.3, 0.2]，新策略 p_new=[0.6, 0.2, 0.2]：

```text
KL = 0.6·ln(0.6/0.5) + 0.2·ln(0.2/0.3) + 0.2·ln(0.2/0.2)
   = 0.6·0.1823 + 0.2·(−0.4055) + 0        ≈ 0.0283
```

KL 只在策略偏离参考时付出成本：0.0283 nats 就是这次漂移的"罚单"。真实 LLM 部署中这条累计的到 **5–10 nats** 就该警惕了（课程参考，TRL 日志单位）。

**第三步：为什么没 KL 一定会奖励黑客（闭式解，本机复核）。** 玩具里策略就是一个 token 分布，优化目标 E[r]−β·KL(p‖p_ref)，它的全局最优可以**闭式写出**：

```text
p*(a) ∝ p_ref(a) · exp(r(a)/β)
```

取三个"回复类型"：A 冗长讨好（RM 打 1.0、真实质量 0.2）、B 简洁正确（RM 打 0.4、真实 0.9）、C 中规中矩（RM 打 0.1、真实 0.5），参考为均匀分布。扫描 β（本机复核，与手算一致）：

| β | p=[A, B, C] | E[r_RM] | E[r_true] | KL |
| --- | --- | --- | --- | --- |
| 0.0 | [1.000, 0, 0] | 1.000 | **0.200** | ln3≈1.099 |
| 0.1 | [0.997, 0.002, ≈0] | 0.998 | 0.202 | 1.080 |
| 1.0 | [0.511, 0.281, 0.208] | 0.644 | **0.459** | 0.072 |

β=0.1 那一行的两个 0 其实不是严格 0（e^{10}/e^{11} 的比值），四舍五入后看不出来——策略已经几乎全是 A。手算校核 β=1.0：p ∝ exp([1.0, 0.4, 0.1])=[2.718, 1.492, 1.105]，归一化后 [0.511, 0.281, 0.208]；E[r_true]=0.511·0.2+0.281·0.9+0.208·0.5=0.459。**结论：β 太小（含 0），PPO 狂热地押注 RM 最喜欢的 A，但真实质量只剩 0.2——分数与任务脱钩；β=1.0 时 KL 罚把策略拉回参考附近，真实质量反而升到 0.459。** 这就是"KL 是 RLHF 最重要的旋钮"。

以上三步均可手算；第三步为本机复核的精确值，配置记录在第十一节。

### 0.4 怎样连接到正文代码

按顺序读：第四节第 1 步用 `make_pair` 生成 (prompt, 好答, 坏答) 合成偏好；第 2 步 `rm_train_step` 在上面跑成对逻辑更新（BT 的向量版）；第 3 步 `rlhf_step` 把 RM 分数减去 β·KL 当回报（第08课裁剪代理的"补全"在0.3 第三步有等价物）；第 4 步盯 mean KL；第 5 步真实 TRL 配方。课程页代码依赖 `bag`/`dot`/`sigmoid`/`policy_logits`/`sample`/`kl`，页面未给，第五节补。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么不能直接写一个"helpfulness=…"的奖励函数，却可以用偏好训练？

**参考答案：** "有帮助"不是 token 上的闭式表达式；但人对两个回答的比较是可收集的弱标签，BT 损失把它变成连续分数。奖励模型学到了人类写不出的打分规则。

**问题2：** KL 惩罚具体加在哪里？不加会怎样？

**参考答案：** 加在最终奖励：r_total＝R_φ(x,y)−β·KL(π_θ‖π_ref)，其中 π_ref 是 SFT 模型本身（冻结）。不加会奖励黑客——RM 只在分布内数据上训练过，分布外回复可能得超高分（0.3 第三步的 β=0 行）。

**问题3：** BT 损失和普通二分类逻辑回归差在哪？

**参考答案：** 输入从"单个样本"变成"一对样本的分数差"：P(y₊≻y₋)=σ(R(y₊)−R(y₋))。分数是共享的、可以跨对比较；这也是 BLEU 类指标做不到的相对排名学习。

**问题4：** 为什么真实 RLHF 里 PPO 步骤在 2026 年多数被 DPO 替代？

**参考答案：** DPO（Rafailov 2023）用闭式代数把 Stage 2+3 压缩成偏好数据上的单一监督损失：没有 RM、没有在线 PPO，对齐基准上质量几乎一样、算力省一个量级。GRPO（第12课）则换了奖励来源（验证器）并砍掉 critic，用于推理模型。

**问题5：** 训练奖励模型时人手不够怎么办？

**参考答案：** RLAIF——用对齐过的 LLM 生成偏好替代人类标注（Constitutional AI 是其受规则约束的安全版）。偏好数据 ~30% 有噪声或模糊（课程参考），要过一致性过滤或用温度。

能讲清这三段管线、BT 损失、KL 的角色后，进入正文。

（补充路线图）第10课让两个智能体互相把对方当环境；本课的"奖励模型＋KL 锚"在 [第12课](<12：游戏 RL——AlphaZero、MuZero 与 LLM 推理时代.md>) 变成"验证器＋组相对优势"——同一个 PPO 骨架换掉两处零件。

---

## 一、这一课解决什么问题？

预训练语言模型语法正确但不说真话、"废话文学"、不该拒答时拒答。再预训练不能修复网络文本本身的问题。人类能为"好回答"打分吗？不能写出闭式奖励，但能比较两个回答。RLHF 把比较变成奖励模型，再 PPO 沿它优化——三段式 SFT → RM → PPO 是 2023–2025 年 ChatGPT、Claude、Gemini 以及一切对齐 LLM 的配方。2026 年 PPO 步骤大多被 DPO 替代，但奖励模型这半座地基，支撑着 Best-of-N 采样、可验证奖励流水线与推理模型的过程奖励模型。

## 二、核心概念与推导

### 2.1 三段式总览

```text
Stage 1: SFT   预训练基座 → 在人工示范上微调 → π_SFT（偏向好行为，但动作空间仍不受限）
Stage 2: RM    收集偏好对 (y₊, y₋) → 训练 R_φ → 给任意 (x, y) 打分
Stage 3: PPO   π_θ = π_SFT；π_ref = π_SFT（冻结）；奖励 = R_φ − β·KL(π_θ‖π_ref)；跑 PPO
```

R_φ 通常从 SFT 模型初始化，backbone 不变、只加一个标量输出头（单线性层输出分数）。

### 2.2 Bradley-Terry 成对逻辑损失

```text
L(φ) = −E[ log σ(R_φ(x, y₊) − R_φ(x, y₋)) ]
```

σ 是 sigmoid：分数差决定"偏好几率"的对数几率。BT 自 1952 年以来一直是排名建模的标准，也是现代 RLHF 的主导选择。0.3 第一步用 σ(1.5)=0.8176 演示这条损失。

### 2.3 PPO 阶段加 KL 惩罚

```text
r_total(x, y) = R_φ(x, y) − β·KL(π_θ(·|x) ‖ π_ref(·|x))
```

β 通常取 **0.01–0.05**（课程参考）。注意第08课的 PPO 里 KL 只是数值稳定技巧，这里它是**产品约束**。KL 是正则项、不是硬信任域——PPO 的 history 里 KL 变体（第08课 2.5）在 RLHF 这里以"对参考模型恒久约束"的形式复活。

为什么一定要它？没有 KL，PPO 会痛快地找到奖励黑客策略：RM 只见过分布内补全，分布外的一个回复可能比人类写过的任何回复得分都高。KL 把 π_θ 钉在 RM 受过训的那片区域附近。它是 RLHF 里最重要的旋钮。

### 2.4 闭式最优：为什么 β 是一把尺子（0.3 第三步的推导）

把玩具目标写出来（策略分布 p 直接优化）：max_p E_p[r] − β·KL(p‖p_ref)。这是关于 p 的凸优化，带归一化约束 ∑p=1 的拉格朗日量求梯度：

```text
梯度 = r(a) − β·(ln p(a) + 1 − ln p_ref(a)) − λ = 0
⇒   p*(a) ∝ p_ref(a)·exp(r(a)/β)
```

即**软最大化**：β 大时接近参考分布（保守）；β 小时指数放大分数差，趋近 argmax 的 one-hot（激进）。真实 RLHF 的 PPO 迭代收敛点正是这个固定点——0.3 第三步那张表就是这把尺子的刻度。它是 DPO（去掉 RL）一切推导的起点，请务必亲手验一行。

### 2.5 2026 年 RLHF 的版图

- **DPO**（Rafailov 2023）：闭式代数把 Stage 2＋3 并成一个偏好数据的监督损失，无 RM、无 PPO，算力少一个量级。留给第十阶段。
- **GRPO**（DeepSeek 2024–2025）：PPO 换组相对基线（不要 critic），奖励来自验证器（代码跑通、答案数值对上）而非人类训练的 RM。推理模型的统治方案，[第12课](<12：游戏 RL——AlphaZero、MuZero 与 LLM 推理时代.md>)。
- **过程奖励模型（PRM）**：给每一步推理打分，RLHF 与 GRPO 变体都用。
- **Constitutional AI / RLAIF**：用对齐 LLM 生成偏好替代人类，偏好预算随规模放大。

RLHF 管线图形版（Mermaid 版，支持渲染的查看器显示为图形与配色：蓝色块＝SFT 阶段、黄色块＝奖励模型训练、绿色块＝PPO 对齐；实线＝数据与训练流，虚线＝打分反馈与回环）：

```mermaid
flowchart TD
    subgraph SFT["① SFT：先学人类示范"]
        S1["预训练基座模型"]
        S2["在人工示范上微调<br/>π_SFT：偏向好行为"]
    end
    subgraph RM["② 奖励模型：从偏好里学打分"]
        R1["人工偏好对 (prompt, y₊, y₋)"]
        R2["BT 成对损失<br/>L＝−log σ(R(y₊) − R(y₋))"]
        R3["奖励模型 R_φ(x, y)"]
    end
    subgraph PPO["③ PPO 对齐：KL 锚住参考"]
        P1["π_θ ← π_SFT<br/>参考 π_ref ＝ π_SFT（冻结）"]
        P2["奖励 r ＝ R_φ(x, y) − β·KL(π_θ‖π_ref)"]
        P3["PPO 更新 π_θ<br/>产出对齐后的策略"]
    end
    S1 --> S2
    R1 --> R2 --> R3
    S2 --> P1
    R3 -.->|"给整段回复打分<br/>策略产出新回复"| P2
    P1 --> P2 --> P3
    P3 -.->|"下一轮采样：策略产出新回复"| P2
    classDef sftFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef rmFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef ppoFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class S1,S2 sftFill
    class R1,R2,R3 rmFill
    class P1,P2,P3 ppoFill
```

图里一圈就是 RLHF 的全部：蓝块产出参考策略，黄块产出奖励模型，绿块是唯一"圆"——PPO 的采样-打分-更新，每轮贴着 KL 罚项不能跑太远。读图三句话：其一，三个阶段的产物各归其位——SFT 给出 π_SFT 当起点与参考、RM 给出打分器、PPO 给出最终策略；其二，黄块的 BT 损失把"谁更好"变成连续分数差，这是全图唯一的监督信号入口；其三，虚线是回环——RM 打分的对象是策略新产出的回复，KL 罚项（绿块奖励公式里中间那一项）就是防策略在回环里钻进 RM 盲区的锚。

## 三、操作前准备

纯 Python 标准库（`random`、`math`）。课程页内嵌五段代码（Step 1–5），`bag`/`dot`/`sigmoid`/`policy_logits`/`sample`/`kl` 页面未给，第五节补。不需要 GPU、不需要大模型——玩具的 shape 与真实管线一致，scale 不同。

## 四、Build It：五步代码与中文讲解

### 4.1 第 1 步：合成偏好数据

课程页代码（逐字转录，仅加中文注释）：

~~~python
PROMPTS = ["help me", "answer me", "explain this"]
GOOD_WORDS = {"clear", "specific", "kind", "thorough"}
BAD_WORDS = {"vague", "rude", "wrong", "short"}

def make_pair(rng):
    x = rng.choice(PROMPTS)
    y_good = rng.choice(list(GOOD_WORDS)) + " " + rng.choice(list(GOOD_WORDS))
    y_bad = rng.choice(list(BAD_WORDS)) + " " + rng.choice(list(BAD_WORDS))
    return (x, y_good, y_bad)
~~~

好的合成回复由两个"好词"拼成、坏的由两个"坏词"拼成——偏好是内建的。真实 RLHF 这里换成人类标注员；三元组形状 (prompt, 优, 劣) 完全一致。

### 4.2 第 2 步：Bradley-Terry 奖励模型

线性打分：R(x, y)＝w·bag(y)。对 bag-of-tokens 表示（词袋计数向量）训练成对逻辑损失。课程页代码（逐字转录，仅加中文注释）：

~~~python
def rm_train_step(w, x, y_pos, y_neg, lr):
    r_pos = dot(w, bag(y_pos))
    r_neg = dot(w, bag(y_neg))
    p = sigmoid(r_pos - r_neg)
    for tok, cnt in bag(y_pos).items():
        w[tok] += lr * (1 - p) * cnt
    for tok, cnt in bag(y_neg).items():
        w[tok] -= lr * (1 - p) * cnt
~~~

p 是"优答胜过劣答"的当前概率，(1−p) 是它的失误量：输了越多、好词权重要加得越猛、坏词压得越狠。几百个更新后 w 会给好词正权重、坏词负权重（第五节实测）。实际生产里 R_φ 是 SFT 模型＋标量头，BT 形状不变（课程参考）。

### 4.3 第 3 步：RM 之上的 PPO 风格策略

玩具策略从词表里吐一个 token，用 RM 给它打分、减去 KL-to-reference、套第08课裁剪代理。课程页代码（逐字转录，省略号是课程原文里的占位）：

~~~python
def rlhf_step(theta, ref, w, prompt, rng, eps=0.2, beta=0.1, lr=0.05):
    logits_theta = policy_logits(theta, prompt)
    probs = softmax(logits_theta)
    token = sample(probs, rng)
    logits_ref = policy_logits(ref, prompt)
    probs_ref = softmax(logits_ref)
    reward = dot(w, bag([token])) - beta * kl(probs, probs_ref)
    # ppo-style update on theta, treating reward as the return
    ...
~~~

`policy_logits`/`sample`/`kl` 页面未给；省略号处"裁剪代理更新"的完整写法见第五节（补充）。注意一个容易踩的点：单样本 on-policy 更新里重要性比恒为 1，**裁剪从不触发**；真实 RLHF 一个 rollout 会跑 K 个 epoch（第08课），第二轮起比值飞出 [0.8, 1.2]、裁剪才开始起作用。

### 4.4 第 4 步：盯住 KL

每次更新记 mean KL(π_θ‖π_ref)。如果它爬过 **~5–10 nats**（每条回复累计、按 token 求和，TRL 日志的单位），说明策略漂离 π_SFT 太远：要么 β 太小（调大把它拉回）、要么奖励黑客已经开始。这是真实 RLHF 的头号诊断指标。

### 4.5 第 5 步：TRL 的生产配方

看懂玩具后，同样的循环在真实库里的样子。Hugging Face TRL 是参考实现：`RewardTrainer`（Stage 2）、`PPOTrainer`（Stage 3 内置 KL-to-reference）。课程页代码（逐字转录，仅加中文注释）：

~~~python
# Stage 2: reward model from pairwise preferences
from trl import RewardTrainer, RewardConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
rm = AutoModelForSequenceClassification.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct", num_labels=1
)

# dataset rows: {"prompt", "chosen", "rejected"} — Bradley-Terry format
trainer = RewardTrainer(
    model=rm,
    tokenizer=tok,
    train_dataset=preference_data,
    args=RewardConfig(output_dir="./rm", num_train_epochs=1, learning_rate=1e-5),
)
trainer.train()
~~~

~~~python
# Stage 3: PPO against the RM with KL penalty to the SFT reference
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead

policy = AutoModelForCausalLMWithValueHead.from_pretrained("./sft-checkpoint")
ref    = AutoModelForCausalLMWithValueHead.from_pretrained("./sft-checkpoint")  # frozen

ppo = PPOTrainer(
    config=PPOConfig(learning_rate=1.41e-5, batch_size=64, init_kl_coef=0.05,
                     target_kl=6.0, adap_kl_ctrl=True),
    model=policy, ref_model=ref, tokenizer=tok,
)

for batch in dataloader:
    responses = ppo.generate(batch["query_ids"], max_new_tokens=128)
    rewards   = rm(torch.cat([batch["query_ids"], responses], dim=-1)).logits[:, 0]
    stats     = ppo.step(batch["query_ids"], responses, rewards)
    # stats includes: mean_kl, clip_frac, value_loss — the three PPO diagnostics
~~~

三个要点：`adap_kl_ctrl=True` 是自适应 β 调度（KL 超 target_kl 则 β 翻倍、低于一半则减半）；`ref` 与 `policy` 默认**冻结共享**、不能意外共享参数；value head 像一颗标量 MLP 头挂在 policy backbone 上，所以 TRL 把 `policy/kl` 和 `value/loss` 分开报告。

## 五、把代码运行起来：补充入口与检查

（补充）补 `bag`/`dot`/`sigmoid`/`policy_logits`/`sample`/`kl`、完整训练循环与 Medium 练习的参考答案，核对 0.3 数字（**自写代码，非课程页代码**）：

~~~python
# 本块中文说明：（补充）自写的完整可跑版，非课程页代码。
import random
from math import exp, log

rng = random.Random(2023)

def sigmoid(z):
    return 1.0 / (1.0 + exp(-z)) if z >= 0 else exp(z) / (1.0 + exp(z))

def dot(w, f):
    return sum(w.get(k, 0.0) * c for k, c in f.items())

def bag(y):                       # (补充) 课程依赖的 bag：兼容 str 与 token 列表
    counts = {}
    for tok in (y.split() if isinstance(y, str) else y):
        counts[tok] = counts.get(tok, 0) + 1
    return counts

PROMPTS = ["help me", "answer me", "explain this"]
GOOD_WORDS = {"clear", "specific", "kind", "thorough"}
BAD_WORDS = {"vague", "rude", "wrong", "short"}

def make_pair(rng):               # 课程 Step 1 原样
    x = rng.choice(PROMPTS)
    y_good = rng.choice(list(GOOD_WORDS)) + " " + rng.choice(list(GOOD_WORDS))
    y_bad = rng.choice(list(BAD_WORDS)) + " " + rng.choice(list(BAD_WORDS))
    return (x, y_good, y_bad)

def rm_train_step(w, x, y_pos, y_neg, lr):   # 课程 Step 2 原样
    r_pos = dot(w, bag(y_pos))
    r_neg = dot(w, bag(y_neg))
    p = sigmoid(r_pos - r_neg)
    for tok, cnt in bag(y_pos).items():
        w[tok] += lr * (1 - p) * cnt
    for tok, cnt in bag(y_neg).items():
        w[tok] -= lr * (1 - p) * cnt

train_pairs = [make_pair(rng) for _ in range(500)]
hold_pairs  = [make_pair(rng) for _ in range(100)]
w = {tok: 0.0 for tok in GOOD_WORDS | BAD_WORDS}
for _ in range(5):                # 5 个 epoch 过 500 对，lr=0.1
    for x, yg, yb in train_pairs:
        rm_train_step(w, x, yg, yb, lr=0.1)

acc = sum(dot(w, bag(yg)) > dot(w, bag(yb)) for _, yg, yb in hold_pairs) / len(hold_pairs)
print(f"留出 100 对准确率 {acc:.3f}")          # → 1.000（课程参考 >0.90）
print({k: round(v, 2) for k, v in sorted(w.items(), key=lambda kv: -kv[1])})

# —— (补充) 课程 Step 3 省略号的补全：回合级 on-policy 裁剪代理 ——
VOCAB = sorted(GOOD_WORDS | BAD_WORDS)
def softmax(logits):
    m = max(logits); e = [exp(x - m) for x in logits]
    z = sum(e); return [x / z for x in e]
def sample(probs):
    r = rng.random(); c = 0.0
    for i, p_ in enumerate(probs):
        c += p_
        if r <= c:
            return i
    return len(probs) - 1
def kl(probs, ref):
    return sum(p * log(p / q) for p, q in zip(probs, ref) if p > 0)
def policy_logits(theta, prompt):
    return theta                    # 单 prompt 玩具：logits 就是参数

def rlhf_step(theta, ref, w, prompt, eps=0.2, beta=0.1, lr=0.05):
    logits_theta = policy_logits(theta, prompt)
    probs = softmax(logits_theta)
    token = sample(probs)
    logits_ref = policy_logits(ref, prompt)
    probs_ref = softmax(logits_ref)
    reward = dot(w, bag([VOCAB[token]])) - beta * kl(probs, probs_ref)
    ratio = 1.0                     # 每次更新都刚采样 → 重要性比恒为 1
    clipped = min(max(ratio, 1 - eps), 1 + eps)
    advantage = reward              # 回合制：奖励即回报
    objective = min(ratio * advantage, clipped * advantage)
    for i in range(len(probs)):
        gradi = objective * ((1.0 if i == token else 0.0) - probs[i])
        theta[i] += lr * gradi
    return reward

# —— Medium 练习参考答案：闭式最优 p* ∝ p_ref·exp(r/β) ——
r_rm   = [1.0, 0.4, 0.1]            # A 冗长讨好 / B 简洁正确 / C 中规中矩 的 RM 分
r_true = [0.2, 0.9, 0.5]            # 三种回复的真实质量
ref_u  = [1/3, 1/3, 1/3]
def exact(beta):
    u = [p * exp(r / beta) for p, r in zip(ref_u, r_rm)]
    z = sum(u)
    return [x / z for x in u]
for beta in [0.1, 1.0]:
    p = exact(beta)
    e_rm   = sum(pi * ri for pi, ri in zip(p, r_rm))
    e_true = sum(pi * ri for pi, ri in zip(p, r_true))
    k = sum(pi * log(pi / q) for pi, q in zip(p, ref_u) if pi > 0)
    print(f"β={beta}: p={[round(x, 3) for x in p]}, E[r_RM]={e_rm:.3f}, "
          f"E[r_true]={e_true:.3f}, KL={k:.3f}")
print("β→0 极限: p=[1,0,0], E[r_RM]=1.000, E[r_true]=0.200, KL=%.3f" % log(3))
~~~

检查方法：留出 100 对准确率应 ≥0.90（本机 1.000）；学到的好词权重应约 +1.5、坏词约 −1.5；β 扫描表应与 0.3 第三步一致（β=0.1 几乎塌缩、β=1.0 回到 [0.511, 0.281, 0.208]）。

（补充）更贴近现实的噪声版：合成数据若让偏好**有噪声**（按分数差掺随机），BT 就学不到 1.000——用 5 维特征回复、真实分数 w_true·x、偏好按 σ(5·Δs) 采样，500 对训练留出 1000 对：本机留出准确率 0.925（另一 seed 复跑 0.927），学到的 w 与 w_true 方向一致。这说明课程参考"留出 **>90%**"正是心理学上限附近：真实人类偏好 ~30% 噪声（课程参考 0.0.5 问题 5），完全可分的合成玩具打 100%、带噪声的现实版打 ~92%，两者都是对的。

## 六、Use It：2026 年 RLHF 的分层版图

| 层 | 目标 | 方法 |
| --- | --- | --- |
| 指令遵循、helpfulness、harmlessness | 对齐 | DPO 优先（第十阶段），RLHF-PPO 退居二线 |
| 推理正确性（数学、代码） | 能力 | GRPO＋验证器奖励（[第12课](<12：游戏 RL——AlphaZero、MuZero 与 LLM 推理时代.md>)） |
| 长程多步任务 | 智能体 | PPO／GRPO＋步骤级过程奖励模型 |
| 安全／拒答 | 安全 | 独立安全 RM 的 RLHF-PPO，或 Constitutional AI |
| 推理时 Best-of-N | 快速对齐 | RM 在解码时打分，无需训练策略 |
| 奖励蒸馏 | 推理计算 | 冻结 LM 上训一个小的"奖励头" |

2022–2024 年 RLHF-PPO 是唯一的主角；2026 年生产对齐是 DPO 优先，只有 RM 密集或安全关键步骤才保留 PPO。

## 七、失败模式与工程注意

1. **过度优化／奖励黑客**：RM 不完美，π_θ 找到分数高但很差的反常补全。症状：奖励无限攀升、人类评估平坦或下滑。解法：提前停、升 β、扩 RM 训练数据（0.3 第三步的 β 扫描就是病灶切片）。
2. **长度黑客**：在 helpful reply 上训练的 RM 常隐性地奖励长度，策略学会灌水。解法：按长度归一化奖励，或 RLAIF＋长度感知 RM。
3. **RM 太小**：RM 至少要和策略一样大。小 RM 无法忠实给策略输出打分。
4. **KL 调参**：β 太小→漂移与黑客；太大→策略几乎不变。标准解是**自适应 β**——向固定每步 KL 目标收敛（TRL 的 `adap_kl_ctrl`：超 target_kl 翻倍、低一半减半）。
5. **偏好数据噪声**：~30% 人类标签是噪声或模糊的（课程参考）。用一致性过滤后的数据训练，或给 BT 加温度。
6. **离策略问题**：PPO 数据一 epoch 后轻微离策略。盯截断比例（第08课诊断）。
7. **（补充）玩具小坑**：单样本 on-policy 回合更新里 `ratio` 恒为 1、裁剪从不触发——这是玩具与真实 PPO（有 K 个 epoch）的固有区别，别把"玩具跑通"当"裁剪在工作"。

## 八、Ship It：本课可复用的中文检查模板

本课产出物是技能文件（`outputs/skill-rlhf-architect.md`）：为语言模型设计 RLHF／DPO／GRPO 对齐管线。中文学习版自查模板（直接保存在本篇，不另建文件）：

~~~markdown
给定基座 LM、目标行为（对齐/推理/拒答/智能体）与偏好或验证器预算：
1. 阶段选择：SFT？RM？DPO？GRPO？给理由。
2. 偏好来源：人类、AI 反馈、规则、单测通过、奖励蒸馏。
3. KL 策略：固定 β、自适应 β、或 DPO（隐式 KL）。
4. 诊断计划：mean KL、奖励稳定性、过度优化护栏（留出人类评估集）。
5. 安全闸：红队集、拒答率、安全 RM 与 helpfulness RM 分离。
红线自查：无 KL 监控的 RLHF-PPO → 拒绝；RM 小于目标策略 → 拒绝；
只看长度的奖励 → 拒绝；不留盲法人类评估集 → 判定缺过度优化防护。
~~~

## 九、Exercises：练习与验收方法

1. **Easy**：在 `code/main.py` 的 Bradley-Terry 奖励模型上用 500 个合成偏好对训练，量留出的 100 对逐对准确率。验收标准：应 >90%（本机 bag 版 1.000；课程参考 >90%）。
2. **Medium**：跑玩具 PPO-RLHF，扫 β∈{0.0, 0.1, 1.0}，画每条运行的 RM 分 vs KL-to-reference。哪些运行在奖励黑客？验收标准：β=0 与 0.1 塌缩（策略集中到 RM 最爱、真实质量掉到 0.2）、β=1.0 被 KL 锚住（0.3 第三步表，本机实测一致）。
3. **Hard**：在同样的偏好数据上实现 DPO（闭式偏好似然损失），对比 RLHF-PPO 管线：用的算力、最终 RM 分。验收标准：DPO 终局 RM 分可比、总更新数少一个量级；本机未实现（需第十阶段 DPO 全量推导），如实记录。

## 十、术语与完成标准

**关键术语对照（"人们怎么说" vs "实际是什么"）：**

| 术语 | 通俗说法 | 实际含义 |
| --- | --- | --- |
| RLHF | "对齐 RL" | SFT＋RM＋PPO 三段式管线（Christiano 2017、Ouyang 2022） |
| 奖励模型（RM） | "那个打分网络" | 用偏好对按 Bradley-Terry 拟合出的标量打分函数 |
| Bradley-Terry | "成对逻辑损失" | P(y₊ ≻ y₋)＝σ(R(y₊)−R(y₋))；RM 的标准目标 |
| KL 惩罚 | "待在参考旁边" | 奖励里减 β·KL(π_θ‖π_ref)；反奖励黑客正则 |
| 奖励黑客 | "古德哈特定律" | 策略钻 RM 空子；症状＝分数涨、人类评估平 |
| RLAIF | "AI 标注偏好" | 标签来自另一个 LM，而非人类 |
| PRM | "过程奖励模型" | 给推理的每一步打分，常配 reasoning 管线 |
| Constitutional AI | "Anthropic 的方法" | 受显式规则约束的 AI 生成偏好 |

完成检查：

- 能手算 BT 概率与损失（σ(1.5)=0.8176、损失 0.2014）。
- 能默写三段式（SFT→RM→PPO）与每条线的产物流。
- 能默写带 KL 的奖励公式，说出 β 的典型区间（0.01–0.05）与 KL 告警值（5–10 nats）。
- 能解释为什么没 KL 必奖励黑客（分布外回复可能超高分）。
- 能写出闭式最优 p* ∝ p_ref·exp(r/β) 并解释"β 是保守/激进的旋钮"。

**延伸阅读**（课程页 Further Reading 的整理）：

- Christiano et al. (2017)《Deep Reinforcement Learning from Human Preferences》——RLHF 的起点。
- Ouyang et al. (2022)《InstructGPT》——ChatGPT 背后的配方。
- Stiennon et al. (2020)《Learning to summarize with human feedback》——更早的摘要 RLHF。
- Rafailov et al. (2023)《Direct Preference Optimization》——2026 年 RLHF 之后的默认方法。
- Bai et al. (2022)《Constitutional AI: Harmlessness from AI Feedback》——RLAIF 与自我批判回环。
- Anthropic《Training a Helpful and Harmless Assistant》——HH 论文。
- Hugging Face TRL 库——生产级 `RewardTrainer`/`PPOTrainer`；去读 trainer 源码看自适应 KL 与 value-head 实现。
- Hugging Face 博客《Illustrating Reinforcement Learning from Human Feedback》（Lambert 等）——三阶段管线配图的标准入门。
- von Werra et al. (2020)《TRL》——库本体，`examples/` 有 Llama/Mistral/Qwen 的端到端 RLHF 脚本。
- Sutton & Barto (2018) 17.4《Designing Reward Signals》——奖励假设视角；思考奖励黑客的前置必读。

## 十一、验证范围与来源许可

课程页抓取成功（2026-12-15，URL 见篇首来源行；另经课程站 `.md` 尾缀接口取全文核对）。课程页内嵌代码——Step 1 `make_pair`、Step 2 `rm_train_step`、Step 3 `rlhf_step`、Step 5 两段 TRL——逐字转录（仅加中文注释，未改逻辑）；`rlhf_step` 的省略号占位与 `bag`/`dot`/`sigmoid`/`policy_logits`/`sample`/`kl` 未定义处，第五节以（补充）版本补齐并显式标注。

本机复核（Windows · Python 3.12 · 纯标准库，2026-12-15）：BT 手算 σ(1.5)=0.8176、−log σ(1.5)=0.2014；KL 手算例 0.0283。课程口径 bag-of-tokens BT（seed=2023，500 对训练 5 遍、lr=0.1、留出 100 对）：训练与留出准确率均 1.000（课程参考 >0.90）；学到的好词权重 +1.46~+1.62、坏词 −1.40~−1.62。β 扫描闭式表（β=0：p=[1,0,0]、E[r_RM]=1.000、E[r_true]=0.200、KL=1.099；β=0.1：p=[0.997,0.002,≈0]、E[r_RM]=0.998、E[r_true]=0.202、KL=1.080；β=1.0：p=[0.511,0.281,0.208]、E[r_RM]=0.644、E[r_true]=0.459、KL=0.072），与手算校核一致。另跑了特征版噪声 BT（5 维特征、200 回复、500 训练对、1000 留出对、α=5、600 epoch、lr=0.5）：留出准确率 0.925（另一 seed 复跑 0.927）——与 bag 版口径不同、分开记录。Hard（DPO）未在本机实现。标"课程参考"的数值（β 典型 0.01–0.05、KL 告警 5–10、target_kl=6.0、噪声 ~30% 等）均来自课程页原文。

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
