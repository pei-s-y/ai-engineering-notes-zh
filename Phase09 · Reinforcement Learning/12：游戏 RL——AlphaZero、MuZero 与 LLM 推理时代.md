# 12：游戏 RL——AlphaZero、MuZero 与 LLM 推理时代

> 本篇为中文自学笔记，内容完整覆盖课程页原文（问题、概念、五步 Build、失败模式、Use It、Ship It、练习、关键术语、延伸阅读），自成一体，无需返回英文页面。数值口径分三类：**课程参考**＝课程页给出的数字；**可手算预期**＝纸笔可复核的等式；**本机实测**＝在本机 Python 3.12 上真正跑过（记录在第十一节）。课程页代码逐字保留、仅加中文注释；自写的代码与解释标（补充）。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/09-reinforcement-learning/12-rl-for-games) · [课程文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/09-reinforcement-learning/12-rl-for-games/docs/en.md)。原题：RL for Games — AlphaZero, MuZero, and the LLM-Reasoning Era。

## 零、初学者先读：从棋盘到数学推理，靠的是同一套配方

> 2026-12-15 整理的教学补充。1992 年 TD-Gammon 用纯 TD 打败人类冠军；2017 年 AlphaZero 从零拿下棋、将、Go；2025 年 DeepSeek-R1 用同一套配方（PPO 换成 GRPO）把推理能力从零训出来。游戏是贯穿整个阶段每个突破的试金石。首次学习先读本节，再进正文。

### 0.1 先理解这一课在做什么

游戏具备 RL 想要的一切：干净的奖励（输/赢）、无限回合（自我对弈重置）、完美仿真（游戏本身就是仿真器）、小而离散的动作空间、迫使对抗稳健性的多智能体结构。而**游戏是所有重大 RL 突破的试验场**：TD-Gammon（1992）→ Atari-DQN（2013）→ AlphaGo（2016）→ AlphaZero（2017）→ OpenAI Five（2019）→ AlphaStar（2019）→ MuZero（2019）→ AlphaTensor（2022）→ AlphaDev（2023）→ DeepSeek-R1（2025，最新证明"游戏 RL 技术能用在文本上"）。

本课是阶段收官课（Build 型，约 120 分钟），用**同一副透镜**串起三座地标：**自我对弈（self-play）＋搜索（search）＋策略改进（policy improvement）**。三者互为推广：MuZero 是 AlphaZero 的学习动力学版；GRPO 是把 AlphaZero 配方套到 LLM 推理上——token 是动作、数学验证是胜者信号，搜索那一步被删掉了。

### 0.2 本课术语先翻成白话

- 策略-价值网络（policy-value net）＝一个塔，棋盘局面进，出两个头：动作先验 p 和局面价值 v
- MCTS＝蒙特卡洛树搜索：沿着可能的续着展开一棵树，用 (p, v) 当先验和引导
- PUCT＝AlphaZero 用的选择公式：Q(s,a) ＋ c·p(a)·√N(s)/(1+N(s,a))，价值估计加"先验+访问次数"的探索分
- GRPO＝无 critic 的 PPO：对同一 prompt 采 G 条回复，把每条奖励转成**组相对优势**再 REINFORCE 式更新
- 组相对优势（group-relative advantage）＝Aᵢ＝(rᵢ−mean)/std，组内归一化，替代 PPO 的价值网络
- 验证器奖励（verifier reward）＝可验证 RL：奖励来自确定性检查器（单测通过、数值对上）
- 过程奖励（process reward, PRM）＝给推理的**每一步**打分，而不是只给最终答案打分
- 特权信息蒸馏 → 在本课对应"把搜出来的目标（而不是自发的策略）教给网络"

### 0.3 用小数字走一遍

**第一步：组相对优势的手算（可手算）。** GRPO 对一组采样 r＝[1, −1, 2, 0] 求优势：

```text
mean ＝ (1 − 1 + 2 + 0)/4 ＝ 0.5
残差 [1−0.5, −1−0.5, 2−0.5, 0−0.5] ＝ [0.5, −1.5, 1.5, −0.5]
std  ＝ √( (0.25＋2.25＋2.25＋0.25)/4 ) ＝ √1.25 ＝ 1.1180
A    ＝ 残差 / std ＝ [0.447, −1.342, 1.342, −0.447]
```

本机复核与此完全一致。读它的含义：正的样本（r=1、r=2）被**抬**到 +0.447/+1.342，负的样本（r=−1、r=0）被压到 −1.342/−0.447——**分数是组内相对的**：一个"本身及格但在组里垫底"的回复会被压成负数信号。

**第二步：PUCT 的一个手选步（可手算）。** 某局面已访问 N(s)=10 次，探索常数 c=1.0，两个候选子结点：

```text
子结点1：Q＝0.2，先验 p＝0.7，已访问 N_a＝4
   得分 ＝ 0.2 ＋ 1.0·0.7·√10/(1＋4) ＝ 0.2 ＋ 0.4427 ＝ 0.6427
子结点2：Q＝−0.1，先验 p＝0.3，已访问 N_a＝1
   得分 ＝ −0.1 ＋ 1.0·0.3·√10/(1＋1) ＝ −0.1 ＋ 0.4743 ＝ 0.3743
```

√10＝3.1623、0.7·√10/5＝0.4427（本机复核）。两个子结点**都会被继续访问**（正分数），但子结点1领先——它既有更高的当前价值（Q=0.2）又有更高的网络先验（p=0.7），探索分也合理；子结点2靠"访问少＋有先验"补分，还没到 1.0 的压倒优势。PUCT 就这样把"经验的 Q＋网络的 p＋访问次数的好奇"搓成一个可比较的分数。

**第三步：GRPO bandit 玩具（本机实测）。** 课程口径：2 个 prompt × 4 个答案 token，正确 token 分别为 3 和 1；G=8、β=0.01、lr=0.1、seed=123。贪心选择**第 1 轮**就两个 prompt 全对，此后 2000 轮一次没翻车——远低于课程参考的 1000 次更新。末态策略（训练"完成"的样子）：

| prompt | 策略分布 p=[token0…3] | 贪心 | KL(‖均匀) | 熵 |
| --- | --- | --- | --- | --- |
| q1（正确=3） | [0.010, 0.009, 0.008, **0.973**] | 3 ✓ | 1.233 | 0.154 |
| q2（正确=1） | [0.003, **0.987**, 0.004, 0.006] | 1 ✓ | 1.302 | 0.085 |

均匀分布的熵是 ln4≈1.386——末态熵 0.154/0.085 说明策略已经高度集中，但 KL 罚项把它钉在 0.973/0.987，没让它塌成 1.0。对照 **vanilla REINFORCE**（同算力、无组基线、无 KL）：同样首轮全对（玩具太小；课程 Step 4 的"GRPO 更快更稳"在本机玩具上无法区分，如实记录），但末态**彻底塌缩成 one-hot**（p=[0,0,0,1.0] 与 [0,1.0,0,0]，实测 KL 1.382、熵 0.005，逼近 ln4≈1.386／0 的塌缩极限）。这就是肉眼可见的差异：**GRPO 的 KL 锚和多一号样本的信息复用（组基线），换来的是"学会了但没忘干净"的集中策略**。

三步读完，GRPO 的进步（组相对优势代替 critic）、AlphaZero 的引擎（PUCT）你就都亲手摸过了。

### 0.4 怎样连接到正文代码

第四节第 1 步最小验证器环境（QUESTIONS/verify）；第 2 步策略就是每个 prompt 一维 logits 的 softmax；第 3 步 `grpo_step` 实现组采样＋组相对优势＋KL 罚（课程代码里 `reference`、`softmax`、`sample`、`stddev`、`onehot` 都未定义，第五节补）；第 4/5 步（REINFORCE 对照、熵与 KL 诊断）是文字。第五节（补充）给完整可跑版并复现 0.3 第三步的表。

### 0.5 理解检查（含参考答案）

**问题1：** "自我对弈＋搜索＋策略改进"怎么统一套在 AlphaZero、MuZero、GRPO 三座地标上？

**参考答案：** AlphaZero：自我对弈＝智能体互下棋局、搜索＝MCTS、改进＝监督学习把价值对齐真实结局 z、把策略对齐 MCTS 访问分布；MuZero：搜索搬到**学出来的潜在动力学空间**里跑，其余不变；GRPO：自我对弈＝对同一 prompt 采 G 条完整回复、改进＝组相对优势＋REINFORCE 式更新＋KL 罚、**搜索那一步被删掉了**（课程原文明确说 the search step is dropped）——验证器代替搜索给信号。

**问题2：** 为什么推理任务用 GRPO 不用 PPO？给三条理由。

**参考答案：** DeepSeekMath 论文口径：①不训价值网络，显存减半；②组均值基线天然处理推理任务**稀疏的末端奖励**（一条回复只有最后得 0/1，PPO 的 critic 很难估计）；③**per-prompt 归一化**让不同难度题目的优势可比，而单一 critic 做不到。

**问题3：** PUCT 公式里每一项各代表什么？

**参考答案：** Q(s,a) 是价值的经验估计；c 是探索常数；p(a|s) 是网络的先验（对合法动作的平均偏好）；√N(s)/(1+N(a)) 是"访问得少的子结点加分"的探索项。三者相乘得出"该不该继续访问这里"的总分——等号右边是经验、知识、好奇心的加权和。

**问题4：** R1 的四阶段各治什么病？

**参考答案：** R1-Zero 从基座直接 GRPO 能学会推理，但思考链不可读、中英混杂、没文采。R1 四阶段：①cold-start SFT（几千条干净长 CoT 示范，给可读起点）；②推理向 GRPO（精度＋格式＋**语言一致性**三个奖励）；③拒绝采样＋第二轮 SFT（~600K 推理轨迹筛掉失败样本，再混 ~200K 非推理样本）；④全谱 GRPO（推理规则奖励＋对齐偏好奖励统筹）。产出在 AIME/MATH-500 上追平 o1（课程参考）。

**问题5：** 验证器为什么能被 hack？怎么防？

**参考答案：** GRPO 继承 RLHF 的奖励黑客风险：验证器错了就可被利用（比如单测覆盖不全，带 bug 的解照样通过、被强化）。防法：多测试用例、形式化证明、覆盖边界条件的验证器设计。

五题过关，进正文。

（补充路线图）第09课 [奖励建模与 RLHF](<09：奖励建模与 RLHF.md>) 的 KL 锚、第05课 DQN 的 Q-Learning、第08课 PPO 的裁剪、第10课 [多智能体强化学习](<10：多智能体强化学习.md>) 的自我对弈与联盟——本课把它们全部接起来，是第二阶段第一阶段的收官。

---

## 一、这一课解决什么问题？

1992 年 TD-Gammon 用纯时序差分打败人类双陆棋冠军。2016 年 AlphaGo 打败李世石。2017 年 AlphaZero 从零横扫棋、将、Go——零人类知识、零手工启发式，同一套配方各打了数千万局自我对弈就有了。2019 年 MuZero 更进一步：规则也不知道，在**学出来的潜在空间**里做同一套搜索。2025 年 DeepSeek-R1 证伪了"游戏 RL 只对棋盘有用"：同一配方（GRPO 替 PPO）让基座模型从零学会做数学推理。这一课的题目就是：用统一循环（自我对弈＋搜索＋策略改进）读这三座地标，并把它们的地基（MCTS、PUCT、组相对优势、验证器奖励）建起来。游戏是驱动本阶段一切突破的试金石。

## 二、核心概念与推导

### 2.1 统一循环

课程页的循环，三座地标都套它：

```text
while True:
    trajectory = self_play(current_policy, search)     # 对局：与自己对弈
    policy_target = search.improved_policy(trajectory) # 搜索改进原始策略
    policy_net.update(policy_target, value_target)     # 监督学习到网络
```

三处替换见 0.5 问题1。

### 2.2 AlphaZero（Silver 2017）

规则已知的完美信息游戏（棋、将、Go）：

- **策略-价值网络** f_θ(s)→(p, v)：p 是合法动作的先验分布，v 是期望局面结果（+1 赢 / 0 平 / −1 输）。
- **MCTS**：从当前局面展开可能的续着树，用 (p, v) 做先验与引导。节点选择 PUCT（见 0.3 第二步）。
- **自我对弈**：智能体互为对手；第 t 步的 MCTS **访问分布** π_t 就是策略的训练目标——不是自发的 π_θ，而是"想了一会儿"的 π_t。
- **损失**：L＝(v−z)² − π·log p ＋ c·‖θ‖²。值对局结果、策略对搜索输出、加权重衰减。

零人类知识、零手工启发式，每款游戏几千万局自我对弈后达到国际大师以上水平（课程参考）。

### 2.3 MuZero（Schrittwieser 2019）

删掉"规则已知"的假设，学一个**潜在动力学模型** (h, g, f)：

- h(s)：观测编码成潜在状态
- g(s_latent, a)：预测下一潜在状态＋奖励
- f(s_latent)：预测策略先验＋价值

MCTS 在**学出来的潜在空间**里跑，搜索与训练循环照旧。一套算法不用知道规则就同时拿下 Go、棋、将、Atari；随后是 Stochastic MuZero（2022，加随机动力学与机会节点，吃到双陆棋级）、Muesli/Gumbel MuZero（2022–2024，样本效率与确定性搜索优化）。

### 2.4 GRPO（2024–2025）与 R1 配方

**GRPO** 把 AlphaZero 的循环套到 LLM 推理上——"游戏"＝数学/代码/推理题，"获胜"＝验证器返回 1（单测通过、数值对上）；策略＝LLM、动作＝token、状态＝prompt＋已生成前缀。**没有 critic**（PPO 的 V_φ 整个删掉）：每个 prompt 采 G 条完整回复，算出每条奖励，用**组相对优势** Aᵢ＝(rᵢ−mean_r)/std_r 当 REINFORCE 式信号；再对参考策略做 KL 罚（和 RLHF 一样防漂移）。完整损失（课程原文 LaTeX）：

```text
L_GRPO(θ) ＝ −E_{q, {o_i}}[ (1/G)·Σ_i A_i·log π_θ(o_i｜q) ] ＋ β·KL(π_θ ‖ π_ref)
```

没有奖励模型、没有 critic、没有 MCTS：规则验证器供奖励、组均值基线代替 critic、搜索一步删除。**课程参考：推理基准上质量达到或超过 PPO-RLHF，算力却只有零头。**

**R1 全配方**（DeepSeek 2025，一篇论文俩模型）：R1-Zero 从 DeepSeek-V3 基座**直接 GRPO**（两个奖励：规则化 accuracy reward——最终答案解析对数字/代码过单测；format reward——CoT 包在 `<think>…</think>` 里）。几千步训练后平均回答长度从 **~100 涨到 ~10,000 tokens**（课程参考），数学基准逼近 o1-preview。代价是思考链不可读、中英混杂、没文采。R1 的四阶段 pipeline 修这些：①cold-start SFT（几千条干净长 CoT 示范）；②推理向 GRPO（精度＋格式＋**语言一致性**奖励防 code-switching）；③拒绝采样＋第二轮 SFT（~600K 正确且可读的推理轨迹＋~200K 非推理样本）；④全谱 GRPO（规则化推理＋对齐偏好奖励统筹）。同一篇论文还放出 6 个稠密蒸馏模型（Qwen-1.5B 到 Llama-70B，纯 SFT 蒸馏）——**强 RL 老师的蒸馏，在学生的尺度上通常胜过从零 RL**。

### 2.5 为什么推理不用 PPO 用 GRPO（DeepSeekMath 三点理由）

1. 省去价值网络训练，显存减半；
2. 组均值基线天然适配推理任务的**稀疏末端奖励**；
3. per-prompt 归一化让不同难度问题的优势可比，单一 critic 做不到。

**Search-free vs search-based 的分岔**：完美信息长视界游戏（Go、棋）继续搜索派（AlphaZero/MuZero 统治）；LLM 推理生产环境还没有 MCTS，GRPO 全 rollout＋推理期 best-of-N，过程奖励模型（PRM）暗示步骤级搜索会回归。

### 2.6 统一循环图形版（Mermaid 版，支持渲染的查看器显示为图形与配色：蓝色块＝数据发生器（自我对弈/组采样）、黄色块＝搜索/信号、绿色块＝策略改进；实线＝数据流，虚线＝回环）

```mermaid
flowchart TD
    subgraph SP["① 自我对弈 / 组采样"]
        S1["AlphaZero：与自己对局<br/>对手＝历史快照"]
        S2["GRPO：对每个 prompt 采 G 条完整回复"]
    end
    subgraph SE["② 搜索：产生改进的策略目标"]
        E1["AlphaZero：MCTS／PUCT<br/>访问分布 π_t 当训练目标"]
        E2["GRPO：组相对优势 Aᵢ ＝ (rᵢ − mean)/std<br/>无 critic、无 MCTS"]
    end
    subgraph PI["③ 策略改进：监督学习写回网络"]
        P1["AlphaZero：L ＝ (v−z)² − π·log p ＋ c·‖θ‖²"]
        P2["GRPO：L ＝ −E[(1/G)Σ Aᵢ·log π(oᵢ｜q)] ＋ β·KL"]
    end
    S1 --> E1
    S2 --> E2
    E1 --> P1
    E2 --> P2
    P1 -->|"更强策略 → 继续对弈"| S1
    P2 -->|"更强策略 → 继续组采样"| S2
    classDef spFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef seFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef piFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class S1,S2 spFill
    class E1,E2 seFill
    class P1,P2 piFill
```

图里一圈，就是四十年游戏 RL 结出来的那颗心脏：左半边出数据（真对局或对 prompt 的批量回复），中间把它转成"比自发策略更好的目标"（搜出来的访问分布，或组相对优势信号），右边用监督学习把目标写回网络；写回的更强策略又回到左半边给下一轮供料。读图三句话：其一，蓝色块两边各司其职——AlphaZero 靠回合长度无限的自我对弈，GRPO 靠对同一个 prompt 采 G 条回复，数据都免了人工标签；其二，黄色块是本课 2024 年最重要的零件——GRPO 把"基线"从 PPO 的 critic 换成组均值，搜索一步直接删掉，信号稳定且只要 1/G 的方差；其三，绿色块的监督更新在两端是一致的——Learn from search output 与 Learn from verifier signal 是同一条回环，只是目标来源不同，这也是 R1 论文反复强调"游戏推断配方规模不变"的原因。

## 三、操作前准备

纯 Python 标准库：`random`、`math`。课程代码依赖 `softmax`/`sample`/`stddev`/`onehot`/`reference`，未定义或仅声明（第五节补）；`grpo_step` 里的 KL 罚是**把 theta 向 reference 拉**的简化版（非 softmax-KL），第五节按课程原样实现并如实说明。前置：第05课 DQN（值近似）、第08课 PPO（裁剪与 KL）、第09课 RLHF（KL 锚）、第10课 MARL（自我对弈与联盟）。

## 四、Build It：五步代码与中文讲解

课程代码实现 GRPO 的**迷你 bandit**（多组采样）：算法与 LLM 上的 GRPO 相同，只是策略和环境更简单。教的是 **loss 与组相对优势**——DeepSeekMath 2024 的创新点。

### 4.1 第 1 步：微型验证器环境

课程页代码（逐字转录，仅加中文注释）：

~~~python
QUESTIONS = [
    {"prompt": "q1", "correct": 3},
    {"prompt": "q2", "correct": 1},
]

def verify(prompt_idx, answer_token):
    return 1.0 if answer_token == QUESTIONS[prompt_idx]["correct"] else 0.0
~~~

真实 GRPO 里验证器跑单测或做数学等价性检查；这里退成"答案 token 对不对"。奖励只有 0/1、且只在回合末出现——稀疏末端奖励的本义。

### 4.2 第 2 步：策略＝每个 prompt 一组 logits 的 softmax

课程页代码（逐字转录，仅加中文注释）：

~~~python
def policy_probs(theta, p_idx):
    return softmax(theta[p_idx])
~~~

等价于"LLM 被 prompt 条件化后的最终层输出"：theta[p_idx] 是第 p_idx 个 prompt 的词表 logits，softmax 变分布。

### 4.3 第 3 步：组采样与组相对优势

课程页代码（逐字转录，仅加中文注释；`reference` 课程片段里未定义→第五节补为初始 logits=0 的冻结副本，KL 罚按课程原样实现为"theta 向 reference 拉"）：

~~~python
def grpo_step(theta, p_idx, G=8, beta=0.01, lr=0.1, rng=None):
    probs = policy_probs(theta, p_idx)
    samples = [sample(probs, rng) for _ in range(G)]
    rewards = [verify(p_idx, s) for s in samples]
    mean_r = sum(rewards) / G
    std_r = stddev(rewards) + 1e-8
    advs = [(r - mean_r) / std_r for r in rewards]

    for a, A in zip(samples, advs):
        grad = onehot(a) - probs
        for i in range(len(probs)):
            theta[p_idx][i] += lr * A * grad[i]
    # KL penalty: pull theta toward reference
    for i in range(len(probs)):
        theta[p_idx][i] -= beta * (theta[p_idx][i] - reference[p_idx][i])
~~~

组相对优势是本课的关键：均值当基线、标准差当尺度，REINFORCE 更新里不再有任何价值网络。0.3 第一步的手算就是这个公式的 4 样本实例。（补充说明）课程注释里的 `grad = onehot(a) − probs` 是 log-softmax 策略的 REINFORCE 梯度（∇logπ(a)＝e_a − π）；单样本"立即用掉"，因此它其实在跑 on-policy REINFORCE 的一个变体。

### 4.4 第 4 步：与 REINFORCE 基线对比（文字步骤）

同配置、同算力，只把信号换成拿到明文奖励的 vanilla REINFORCE。课程参考：GRPO 收敛更快更稳。本机实测如实记录：玩具太小，两者都第 1 轮贪心全对（快慢比不出来，见 0.3 第三步的表）；真正的差别在**末态**——REINFORCE 塌成 one-hot（实测 KL 1.382、熵 0.005，逼近 ln4≈1.386／0 的极限），GRPO 靠 KL 锚停在 0.973/0.987（熵 0.154/0.085）。复现课程"更快更稳"需要放大 G 或拉长序列，留给 Hard 练习。

### 4.5 第 5 步：盯熵与 KL（文字步骤）

跟 RLHF 同一组诊断：mean KL-to-reference、策略熵、奖励曲线。都稳定了训练就结束。本机诊断值见 0.3 第三步表（KL 1.233/1.302、熵 0.154/0.085）。

## 五、把代码运行起来：补充入口与检查

（补充）补 `softmax`/`sample`/`stddev`/`onehot`、初始化 `reference`、给完整训练循环与 REINFORCE 对照，复现 0.3 数字（**自写代码，非课程页代码**；KL 罚按课程原样实现为 theta 向 reference 拉，非 softmax-KL，如实说明）：

~~~python
import random, math
from math import exp, log

rng = random.Random(123)

def softmax(logits):
    m = max(logits); e = [exp(x - m) for x in logits]
    z = sum(e); return [x / z for x in e]

def sample(probs):
    r = rng.random(); c = 0.0
    for i, p in enumerate(probs):
        c += p
        if r <= c:
            return i
    return len(probs) - 1

def stddev(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))

def onehot(a, n):
    return [1.0 if i == a else 0.0 for i in range(n)]

QUESTIONS = [{"prompt": "q1", "correct": 3}, {"prompt": "q2", "correct": 1}]
def verify(p_idx, a):
    return 1.0 if a == QUESTIONS[p_idx]["correct"] else 0.0

K = 4
theta = [[0.0] * K for _ in range(2)]       # (补充) 初始 logits=0（均匀策略）
reference = [row[:] for row in theta]       # (补充) reference 初始 logits=0 的冻结副本

def policy_probs(theta, p_idx):             # 课程 Step 2 原样
    return softmax(theta[p_idx])

def grpo_step(theta, p_idx, G=8, beta=0.01, lr=0.1, kl_pull=True):  # 课程 Step 3 原样＋(补充)reference
    probs = policy_probs(theta, p_idx)
    samples = [sample(probs) for _ in range(G)]
    rewards = [verify(p_idx, s) for s in samples]
    mean_r = sum(rewards) / G
    std_r = stddev(rewards) + 1e-8
    advs = [(r - mean_r) / std_r for r in rewards]
    for a, A in zip(samples, advs):
        grad = [onehot(a, K)[i] - probs[i] for i in range(K)]
        for i in range(K):
            theta[p_idx][i] += lr * A * grad[i]
    if kl_pull:                              # 课程原样：theta 向 reference 拉
        for i in range(K):
            theta[p_idx][i] -= beta * (theta[p_idx][i] - reference[p_idx][i])

def greedy_all_correct(theta):
    return all(max(range(K), key=lambda i: theta[p][i]) == QUESTIONS[p]["correct"]
               for p in range(2))

first_round, last_wrong = None, 0
for u in range(1, 2001):
    for p in range(2):
        grpo_step(theta, p, G=8, beta=0.01, lr=0.1)
    if greedy_all_correct(theta):
        if first_round is None:
            first_round = u
    else:
        last_wrong = u

print(f"GRPO（G=8、β=0.01、lr=0.1、seed=123）：贪心首次全对 = 第 {first_round} 轮，"
      f"2000 轮内末次翻车 = 第 {last_wrong} 轮（0＝从未翻车）")
for p in range(2):
    probs = policy_probs(theta, p)
    kls = sum(pi * log(pi / 0.25) for pi in probs if pi > 0)
    ent = -sum(pi * log(pi) for pi in probs if pi > 0)
    greedy = max(range(K), key=lambda i: probs[i])
    print(f"  prompt{p}: p={[round(x, 3) for x in probs]}, 贪心 {greedy}（正确 {QUESTIONS[p]['correct']}）, "
          f"KL {kls:.3f}, 熵 {ent:.3f}（均匀熵 {log(4):.3f}）")

# —— REINFORCE 对照：同配置，拿走组基线与 KL 罚（重置同颗种子，公平对照） ——
rng.seed(123)

def rein_step(theta, p_idx, G=8, lr=0.1):    # 原始奖励 0/1 当信号，无基线、无 KL
    probs = policy_probs(theta, p_idx)
    samples = [sample(probs) for _ in range(G)]
    rewards = [verify(p_idx, s) for s in samples]
    for a, r_ in zip(samples, rewards):
        grad = [onehot(a, K)[i] - probs[i] for i in range(K)]
        for i in range(K):
            theta[p_idx][i] += lr * r_ * grad[i]

def correct_all(theta):
    return all(max(range(K), key=lambda i: theta[p][i]) == QUESTIONS[p]["correct"] for p in range(2))

theta2 = [[0.0] * K for _ in range(2)]
first2 = None
for u in range(1, 2001):
    for p in range(2):
        rein_step(theta2, p)
    if first2 is None and correct_all(theta2):
        first2 = u
print(f"REINFORCE 对照：贪心首次全对 = 第 {first2} 轮（玩具太小，'更快'区分不开）")
for p in range(2):
    probs = policy_probs(theta2, p)
    kls = sum(pi * log(pi / 0.25) for pi in probs if pi > 0)
    ent = -sum(pi * log(pi) for pi in probs if pi > 0)
    print(f"  prompt{p}: p={[round(x, 3) for x in probs]}, KL {kls:.3f}, 熵 {ent:.3f}（已塌缩 one-hot）")

# —— PUCT 手算例复核与组优势手算复核 ——
import math as _m
s1 = 0.2 + 1.0 * 0.7 * _m.sqrt(10) / 5
s2 = -0.1 + 1.0 * 0.3 * _m.sqrt(10) / 2
R = [1.0, -1.0, 2.0, 0.0]
m, sd = sum(R) / 4, _m.sqrt(sum((r - sum(R) / 4) ** 2 for r in R) / 4)
A = [(r - m) / sd for r in R]
print(f"PUCT 复核：子结点1 {s1:.4f} vs 子结点2 {s2:.4f}")
print(f"组优势复核：std {sd:.4f}，A = {[round(x, 3) for x in A]}")
~~~

检查方法：GRPO 行贪心第 1 轮全对、2000 轮无翻车，末态概率与 KL/熵对齐 0.3 第三步表；REINFORCE 对照行同样第 1 轮全对，但末态 p=[0,0,0,1.0]／[0,1.0,0,0]（塌缩 one-hot）；PUCT 两值与组优势 A 复现手算。

## 六、Use It：2026 年游戏 RL 版图

| 领域 | 主要方法 |
| --- | --- |
| 双人零和棋盘博弈（Go、棋、将） | AlphaZero／MuZero／KataGo |
| 不完全信息牌类（扑克） | CFR＋深度学习（DeepStack、Libratus、Pluribus） |
| Atari／像素游戏 | Muesli／MuZero／IMPALA-PPO |
| 大型多人策略（Dota、StarCraft） | PPO＋自我对弈＋联盟（OpenAI Five、AlphaStar） |
| LLM 数学/代码推理 | GRPO（DeepSeek-R1、Qwen-RL、开放复现） |
| LLM 对齐 | DPO／RLHF-PPO（不是 GRPO——对齐的验证器是偏好、不可自动验证） |
| 机器人 | PPO＋DR（不是游戏 RL，但共用策略梯度工具） |
| 组合优化 | AlphaZero 变体（AlphaTensor、AlphaDev） |

配方（自我对弈、搜索增强的改进、策略蒸馏）横跨文本、像素、物理控制——GRPO 是最年轻的实例，更多在来的路上（课程原文）。

## 七、失败模式与工程注意

1. **验证器被 hack：** GRPO 继承 RLHF 的奖励黑客风险——验证器错就可被利用、LLM 会找到漏洞。强验证器（多测试用例、形式化证明）是硬前提。
2. **组太小：** 组均值基线的方差按 1/G 衰减（标准误差 1/√G）；**G<4 时信号噪声大，标准取 G=8–64**（课程参考）。
3. **长度偏置：** 不同长度的补全对数概率天然不同（长回答概率更小/累计方式更复杂）。按 token 归一化，或用序列级 log-prob，或截断到 max length。
4. **纯自我对弈循环**（一般和博弈）：AlphaZero 式训练可能陷入支配循环。解法：多样对手池（联盟训练，第10课）。
5. **搜索-策略失配：** AlphaZero 让策略模仿搜索输出；策略网络太小表达不了搜索的分布时，训练停滞。
6. **算力地板：** MuZero／AlphaZero 需巨量计算，单次消融常以百 GPU 小时计。学就用迷你 demo（如 Connect Four 上的 AlphaZero）。
7. **验证器覆盖：** 单测对 bug 也能通过，就是在强化这个 bug。验证器要设计成能抓边界情况。
8. **（补充，本机观察）玩具与论文的落差：** bandit 玩具里 GRPO 与 plain REINFORCE 都"首轮转正"，论文的"更快更稳"要在长序列、稀疏奖励、大 G 下才显形——用玩具学机制，用论文结论当工程预期，别拿玩具差异当结论。

## 八、Ship It：本课可复用的中文检查模板

本课产出物是技能文件 `outputs/skill-game-rl-designer.md`（为给定领域设计 AlphaZero／MuZero／GRPO 训练管线）。中文学习版自查模板（直接保存在本篇，不另建文件）：

~~~markdown
给定目标（完美信息游戏／不完全信息／Atari／LLM 推理／组合优化），输出：
1. 环境匹配：规则已知？马尔可夫？随机？多智能体？→ AlphaZero vs MuZero vs GRPO。
2. 搜索策略：MCTS（PUCT＋学习先验）、Gumbel 采样、best-of-N，还是无。
3. 自我对弈计划：对称对弈／联盟／离线数据／验证器生成。
4. 目标信号：对局结果／验证器奖励／偏好／学习模型——附稳健性计划。
5. 诊断：对基线胜率、ELO 曲线、验证器通过率、与参考模型的 KL。
红线自查：不完全信息游戏用 AlphaZero → 拒绝（转 CFR）；
没有可信验证器就用 GRPO → 拒绝；任何游戏 RL 管线没有固定基线对手组 → 拒绝
（否则自我对弈 ELO 无法定标）。
~~~

## 九、Exercises：练习与验收方法

1. **Easy**：在 `code/main.py` 实现 GRPO bandit，2 prompt × 4 answer token，G=8，< 1000 次更新收敛。验收标准：本机实测贪心第 1 轮即全对（远小于课程参考 1000）；末态 KL/熵应接近 0.3 第三步表（KL 1.233/1.302、熵 0.154/0.085）。
2. **Medium**：同一 bandit 上接 PPO（裁剪版）与 vanilla REINFORCE，对比样本效率与奖励方差。验收标准：本机实测（裁剪 PPO 未实作——需回溯第08课加 importance ratio；REINFORCE 已对比：首轮也全对、末态 one-hot 塌缩）；课程参考：G=8–64、REINFORCE 高方差、GRPO 更稳。能说出"为什么组基线比单样本 0/1 信号方差小"（0.3 第一步组内相对化）即算过。
3. **Hard**：扩成长度 2 的"推理链"：智能体吐两个 token、验证器对 pair 奖励。量 GRPO 怎么把跨两步序列的信用分配做起来（提示：优势按**整条完整序列**算、再回传到两个 token 位置）。验收标准：本机未实现（需扩展观测维与序列级 log-prob）；题眼是"per full sequence 求组优势、两个位置共享同一优势"，先给推导再给收益表。

## 十、术语与完成标准

**关键术语对照（"人们怎么说" vs "实际是什么"）：**

| 术语 | 通俗说法 | 实际含义 |
| --- | --- | --- |
| MCTS | "带网络先验的树搜索" | 蒙特卡洛树搜索；用学习到的 (p, v) 做选择的 UCB1/PUCT |
| AlphaZero | "自我对弈＋MCTS" | 策略-价值网络被训练成匹配 MCTS 访问分布与对局结果 |
| MuZero | "学习模型版 AlphaZero" | 同一循环，但在潜在空间跑，经学习到的动力学 |
| GRPO | "无 critic 的 PPO" | 组相对策略优化；组均值基线的 REINFORCE＋KL |
| PUCT | "AlphaZero 的 UCB" | Q＋c·p·√N/(1＋Nₐ)：价值估计×先验×探索平衡 |
| self-play | "与过去的自己打" | 零和标准的对称训练信号 |
| league play | "种群式自我对弈" | 过去＋当前＋exploiter 当对手采样 |
| verifier reward | "可验证 RL" | 奖励来自确定性检查器（测试通过、答案对上） |
| process reward | "PRM" | 给每一步推理打分而非只有最终答案 |

完成检查：

- 能默写统一循环伪码并说出 AlphaZero／MuZero／GRPO 各自的"搜索"到底做了什么（MCTS→潜在空间 MCTS→无搜索）。
- 能手算组相对优势（0.3 第一步：r=[1,−1,2,0]→A=[0.447,−1.342,1.342,−0.447]）与 PUCT 选择（子结点 0.6427 vs 0.3743）。
- 能背出 GRPO 损失公式并逐项解释（组优势、REINFORCE 梯度、KL 罚）。
- 能讲 DeepSeekMath 三点理由（省显存、天然适配稀疏末端奖励、per-prompt 归一化）。
- 能排出 R1 四阶段并说出每阶段治什么病（可读性→能力→数据清洗→对齐统筹）。

**延伸阅读**（课程页 Further Reading 的整理，URL 照录原页）：

- Silver et al. (2017). Mastering the game of Go without human knowledge (AlphaGo Zero)。
- Silver et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play (AlphaZero)。
- Schrittwieser et al. (2020). Mastering Atari, Go, chess and shogi by planning with a learned model (MuZero)。
- Vinyals et al. (2019). Grandmaster level in StarCraft II (AlphaStar)。
- DeepSeek-AI (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)。GRPO 与组相对基线的出处。
- DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning。四阶段 R1 配方＋R1-Zero 消融。
- Brown et al. (2019). Superhuman AI for multiplayer poker (Pluribus)。规模化 CFR＋深度学习。
- Tesauro (1995). Temporal Difference Learning and TD-Gammon。一切的起点。
- Hugging Face TRL — GRPOTrainer。生产可用的 GRPO 应用参考。
- Qwen Team (2024). Qwen2.5-Math — GRPO replication。多尺度的 R1 配方开放复现。
- Sutton & Barto (2018) 第17章 Frontier。自我对弈、搜索与"人工设计奖励"的教科书框架——R1 就是在 LLM 尺度上实现了它。

## 十一、验证范围与来源许可

课程页抓取成功（2026-12-15，URL 见篇首来源行；另经课程站 `.md` 尾缀接口取全文核对）。课程页内嵌代码 Step 1 `QUESTIONS`/`verify`、Step 2 `policy_probs`、Step 3 `grpo_step` 逐字转录（仅加中文注释，未改逻辑）；`softmax`/`sample`/`stddev`/`onehot`/`reference` 未定义或未初始化，第五节以（补充）补齐（reference 取初始 logits=0 的冻结副本）；课程 `grpo_step` 的 KL 罚按原文实现为"theta 向 reference 拉"的简化式（非 softmax-KL），笔记中如实说明；Step 4（REINFORCE 对照）、Step 5（熵与 KL 诊断）为文字步骤，按原文转写。

本机复核（Windows · Python 3.12 · 纯标准库，2026-12-15）：组相对优势手算 r=[1,−1,2,0]→mean 0.5、std 1.1180、A=[0.447,−1.342,1.342,−0.447]（脚本复核一致）。PUCT 手算（N=10、c=1.0：子结点1 Q=0.2、p=0.7、Nₐ=4 → 0.6427；子结点2 Q=−0.1、p=0.3、Nₐ=1 → 0.3743；√10=3.1623、0.7·√10/5=0.4427）脚本复核一致。GRPO bandit（课程口径：G=8、β=0.01、lr=0.1、seed=123、theta 向 reference 拉的 KL）：贪心**第 1 轮**即两 prompt 全对，2000 轮内无翻车（课程参考 < 1000 次更新，远小于参考）；末态 prompt0 p=[0.010,0.009,0.008,0.973]（贪心 3=正确）、prompt1 p=[0.003,0.987,0.004,0.006]（贪心 1=正确）；KL(‖均匀参考) [1.233,1.302]、熵 [0.154,0.085]（均匀熵 1.386）。REINFORCE 对照（同采样种子、无组基线无 KL）：贪心同样第 1 轮全对（本机玩具过小，课程 Step 4"GRPO 更快更稳"无法通过单轮对比复现，如实记录差异在末态集中度而非速度），末态塌缩 one-hot（p=[0,0,0,1.0]／[0,1.0,0,0]，实测 KL 1.382、熵 0.005，逼近 ln4≈1.386／0 的塌缩极限）。Medium 的裁剪版 PPO、Hard 的两步推理链未在本机实现（如实记录）。课程参考数值中 R1-Zero 链长 ~100→~10,000 tokens、六稠密蒸馏模型规模区间（Qwen-1.5B~Llama-70B）、四阶段样本数（~600K 推理＋~200K 非推理）、G=8–64 标准、AIME/MATH-500 追平 o1 等均转录自课程页原文。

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
