# 06：策略梯度——REINFORCE

> 本篇为中文自学笔记，内容完整覆盖课程页原文（问题、概念、五步 Build、失败模式、Use It、Ship It、练习、关键术语、延伸阅读），自成一体，无需返回英文页面。数值口径分三类：**课程参考**＝课程页给出的数字；**可手算预期**＝纸笔可复核的等式；**本机实测**＝在本机 Python 3.12 上真正跑过（记录在第十一节）。课程页代码逐字保留、仅加中文注释；自写的代码与解释标（补充）。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/09-reinforcement-learning/06-policy-gradients-reinforce) · [课程文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/09-reinforcement-learning/06-policy-gradients-reinforce/docs/en.md)。原题：Policy Gradient — REINFORCE from Scratch。

## 零、初学者先读：不再估“值”，直接让“策略”往上爬

> 2026-12-15 整理的教学补充。前面两课都在估价值函数；本课改道：把策略本身参数化，直接对期望回报求梯度。首次学习先读本节，再进正文。

### 0.1 先理解这一课在做什么

Q-learning 和 DQN 参数化的是**价值函数**，动作用 argmax Q 挑。这对离散动作、离散状态很好，但两个地方会破：连续动作（对 10 维力矩做 argmax 是什么？）、需要随机策略（argmax 天生确定性）。

策略梯度（policy gradient）改参数化**策略本身**：π_θ(a|s) 是一个“输入状态、输出动作分布”的神经网络。从它里面**采样**来行动；对 θ 求期望回报的梯度；沿梯度上坡。没有 argmax、没有 Bellman 递归，只有对 J(θ)=E_πθ[G] 的梯度上升。

REINFORCE 定理（Williams 1992）给出这个梯度怎么算：∇J(θ)=E_π[G·∇_θ log π_θ(a|s)]。跑一个回合、算回报、在每一步乘上 ∇logπ(a|s)、取平均、梯度上升——就完了。2026 年所有 LLM 的 RL 算法——PPO、DPO、GRPO——都是它的改良；把它理解到指尖，是整章后半段的先修。

### 0.2 本课术语先翻成白话

- 策略梯度（policy gradient）＝直接参数化策略，对期望回报做梯度上升
- REINFORCE＝最原始的 PG 算法：蒙特卡洛回报乘以 log-策略梯度（Williams 1992）
- 对数导数技巧（log-derivative trick）＝∇P=P·∇logP，让“期望的梯度”变得可算
- 基线（baseline）＝从 G 里减掉一个与动作无关的量 b(s)（典型是估计的 V̂(s)），期望不变、方差大降
- 回报到徒步（reward-to-go）＝只用从 t 往后的回报 G_t，别把已发生的过去奖励当噪声加权进去
- 熵奖励（entropy bonus）＝给目标加 β·H(π)，防止策略太早收敛成确定性、停止探索
- on-policy＝梯度的期望是对**当前策略**π_θ 的；旧数据不能直接复用
- 优势（advantage）＝A(s,a)=G(s,a)−V̂(s)，REINFORCE-带基线真正乘在梯度上的量

### 0.3 用小数字走一遍

**第一步：softmax 策略与它的梯度。** 一个三动作的 softmax 策略，输入分数 z=[1.0, 2.0, 0.5]。softmax 得各动作概率 **p=[0.2312, 0.6285, 0.1402]**(本机复核)。若这次采样选中了动作 a=1，策略梯度的核心量“onehot 减概率”为 **∇logπ(1|·)=[−0.2312, +0.3715, −0.1402]**。读法：**选中的动作 logit 向上推 0.37，没选中的各按概率比例往下压一点**——这是 softmax 参数化的专属公式，刻进肌肉记忆。

**第二步：一次 REINFORCE 更新。** 沿用上述三个动作的策略，设这局 a=1 处的回报 G=−2，running-mean 基线 b=−3，**优势 A=G−b=+1**（这步行动“比平均好 1 分”）。lr=0.1 的更新量 θ←θ+lr·A·(onehot−probs)：**θ 变化 [−0.0231, +0.0372, −0.014]**（本机复核）。读法：优势为正，所以被选动作的概率被抬高、其余压低；若那局表现低于基线（A<0），方向全反——**“好于平均的会被鼓励、差于平均的会被冷落”，这就是 REINFORCE 的全部语义。**

**第三步：4×4 上收敛实测。** 4×4 网格世界（第01课语义：每步 −1、γ=0.9），16 维 one-hot 特征、线性 softmax 策略（4×16 权重）、running-mean 基线、lr=0.05：本机 greedy 折扣回报在回合 0/50/100 的检查点仍是 **−9.98**（初始化权重≈0，贪心 token 撞墙循环），到**回合 150 检查点跳到 −4.686**（γ=0.9 的最优，第02课口径）并保持到 1450 回合。课程参考是“带 running-mean 基线约 500 回合收敛”──本机小环境更快，两端都如实记录。**关键对照：同一套代码去掉基线（vanilla REINFORCE）要几千回合才动——基线的方差削减不是锦上添花，是本课第三、四步量级差异的来源。**

以上是用于理解的算例；第三步为本机复现实测，配置与结果如实记录在第十一节。

### 0.4 怎样连接到正文代码

按顺序读：第四节第 1 步 `policy_logits`＋`softmax`（0.3 第一步的机器版）；第 2 步 `sample_action`＋`log_prob`；第 3 步 `rollout`（on-policy：边采样边把 probs 存进轨迹，供梯度用）；第 4 步 `reinforce_step`（0.3 第二步的机器版：回报→优势→θ 更新）；第 5 步基线（running-mean → 学习的 V̂(s)，预告第07课）。核心记忆点：**∇logπ=onehot−probs；更新量=lr×优势×∇logπ×特征。** 课程页代码依赖 `N_ACTIONS`、`env`、`theta` 初始化、`compute_returns`，页面未全部给出（完整版在仓库 `code/main.py`），第五节补。

### 0.5 理解检查（含参考答案）

**问题1：** REINFORCE 的梯度为什么能算？证明的关键一步是什么？

**参考答案：** 把 J(θ)=Σ_τ P(τ;θ)·G(τ) 的梯度搬进期望：∇P=P·∇logP（对数导数技巧）；再把 logP(τ;θ)=Σ logπ_θ(a_t|s_t)＋环境项拆开，环境项不含 θ 一求导就消失。两行代数得到定理。

**问题2：** 基线为什么“无偏”？为什么降方差？

**参考答案：** E[b(s_t)·∇logπ(a_t|s_t)]=0：Σ π(a|s)·b(s)·∇logπ=Σ b(s)·∇π=b(s)·∇(Σπ)=b(s)·∇1=0。期望不变，但 G−b 的起伏比 G 小（G 中“环境运气”分量被基线解释掉），方差下降。用 V̂(s) 是把“平均回报”那部分也解释掉，这是能做的最好选择之一。

**问题3：** reward-to-go 和“全回报 G_0”有什么区别？为什么必须用前者？

**参考答案：** G_t 只加总从 t 往后的回报；若每一步都用 G_0（含过去的早奖励），过去部分与当前动作无关、只添噪声。**过去奖励贡献零均值噪声**——所以永远用 reward-to-go。0.3 第二步的 A=G−b 里 G 就是 reward-to-go。

**问题4：** 纯 REINFORCE 为什么方差致命？套路修复是哪些？

**参考答案：** 回报噪声×∇logπ 噪声=乘积噪声。修法四件套：基线（降方差）、reward-to-go（去过去噪声）、回报批内归一化（~N(0,1)，防爆炸）、熵奖励（防探索坍塌）；第07课 critic 基线、第08课 PPO 的 trust-region 是大规模标准解。

**问题5：** softmax 策略的梯度 ∇logπ=onehot−probs 为什么长这样？

**参考答案：** 对 log π(a|s) 求关于 logit f 的偏导就是“该动作被选中时对自身 logit 的导数 1，减去各动作概率加权”——softmax 交叉导数的结构天然如此。0.3 第一步 [−0.2312, +0.3715, −0.1402] 就是一份现成样例。

能讲清“对数导数小证明”“基线无偏降方差”“reward-to-go”“softmax 梯度形”后，进入正文。

（补充路线图）第07课把 running-mean 基线升级成学习的 critic——REINFORCE-with-baseline 就是 A2C；第08课 PPO 给更新加一个“不跨太远”的约束（clip）。LLM 的 GRPO（第十二节）是无 critic 的组间相对基线——本质还是本课的梯度形，只是基线换成“一组样本的均与差”。

---

## 一、这一课解决什么问题？

Q-learning 和 DQN 参数化价值函数，用 argmax 选动作。连续动作时 argmax 没有意义（“对 10 维力矩取最大”是什么？）；随机策略也做不到（argmax 天生确定性）。

策略梯度直接参数化策略：π_θ(a|s) 输出动作分布，从中采样行动，求期望回报 J(θ)=E_πθ[G] 对 θ 的梯度，沿梯度上坡。REINFORCE 定理（Williams 1992）给出可算的梯度 ∇J(θ)=E_π[Σ_t G_t·∇logπ_θ(a_t|s_t)]。**没有 argmax、没有 Bellman 迭代，只有梯度上升一行**——它是 2026 年 PPO/DPO/GRPO 一切 LLM RL 的共同祖先。

## 二、核心概念与推导

### 2.1 策略梯度定理

```text
∇J(θ) = E_{τ~π_θ}[ Σ_{t=0..T} G_t · ∇_θ log π_θ(a_t|s_t) ]
```

G_t=Σ_{k≥t} γ^{k−t}·r_{k+1} 是从 t 步起的折扣回报。期望对整条轨迹 τ 求；括号就是“回报 × log-策略梯度”。

### 2.2 证明：两行代数

J(θ)=Σ_τ P(τ;θ)G(τ)。对 θ 求导并用对数导数技巧 ∇P=P·∇logP：

```text
∇J = Σ_τ P(τ;θ)·∇log P(τ;θ)·G(τ)
   = E_τ[ ∇log P(τ;θ) · G(τ) ]
```

把 logP(τ;θ)=Σ_t logπ_θ(a_t|s_t)＋环境项拆开；环境项不依赖 θ，求导为 0 消失。于是只剩 Σ logπ 项，即定理。整条证明就这一步：**对数导数技巧把“期望的梯度”换成“梯度的期望”。**

### 2.3 方差削减两板斧

**基线（baseline）。** 把 G_t 换成 G_t−b(s_t)，b 任意不依赖动作 a_t 的函数。无偏因为有恒等式 E[b(s_t)·∇logπ(a_t|s_t)]=0（0.5 问题 2）。典型选择 b(s_t)=V̂(s_t)——critic 学出来的——就成为第07课的 actor-critic。

**回报到徒步（reward-to-go）。** 只算从 t 往后的回报，因为**过去奖励对当前动作贡献零均值噪声**（0.5 问题 3）。

合并后得到 REINFORCE-with-baseline 的标准形：

```text
∇J ≈ (1/N) Σ_{i=1..N} Σ_{t=0..T_i} [ G_t⁽ⁱ⁾ − V̂(s_t⁽ⁱ⁾) ] · ∇_θ log π_θ(a_t⁽ⁱ⁾|s_t⁽ⁱ⁾)
```

——A2C（07 课）和 PPO（08 课）的直接祖先。

### 2.4 离散动作的 softmax 参数化

```text
π_θ(a|s) = exp(f_θ(s,a)) / Σ_{a′} exp(f_θ(s,a′))
```

f_θ 是输出“每动作一个分数”的网络。梯度有干净形式：

```text
∇_θ log π_θ(a|s) = ∇_θ f_θ(s,a) − Σ_{a′} π_θ(a′|s)·∇_θ f_θ(s,a′)
```

即“所选动作的分数梯度减去策略加权的期望”。对线性 f（每个动作一组权重 w_a·特征），它就是 **∇logπ=onehot−probs**，0.3 第一步的数字就是产物。

### 2.5 连续动作：高斯策略

连续动作用 π_θ(a|s)=N(μ_θ(s), σ_θ(s))。∇log N(a;μ,σ) 有闭式；这是 Phase 10 里 SAC 的原材料。

REINFORCE 训练循环的图形版（Mermaid 版，支持渲染的查看器显示为图形与配色：蓝色块＝采样回合、黄色块＝回报后处理、绿色块＝策略更新；实线＝数据与更新流，虚线＝回到下一回合；图里转一圈＝一个回合）： 

```mermaid
flowchart TD
    subgraph ROLL["采样一整回合（on-policy）"]
        S["状态 s"] --> POL["softmax 策略 π_θ(·｜s)<br/>（线性：每组权重一个动作）"]
        POL --> ACT["按概率采样动作 a"]
        ACT --> ENV["环境返回 r 与 s′"]
        ENV -.-> S
    end
    subgraph RET["回合结束后处理"]
        G["反向扫描算回报 G_t<br/>（reward-to-go，本课标配）"]
        B["running-mean 基线 b"]
    end
    subgraph UP["策略梯度更新"]
        ADV["优势 A ＝ G_t − b"]
        GRAD["∇logπ ＝ onehot(a) − probs"]
        STEP["θ ← θ ＋ lr·A·∇logπ"]
    end
    ENV --> G
    G --> ADV
    B --> ADV
    ADV --> STEP
    GRAD --> STEP
    STEP -.->|"新 θ 进入下一回合采样"| POL
    classDef rollFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef retFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef upFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class S,POL,ACT,ENV rollFill
    class G,B retFill
    class ADV,GRAD,STEP upFill
```

读图三句话：其一，蓝块转一圈就是跑完整一回合——on-policy 的约束钉死了“数据必须来自当前 π_θ”，旧回合不能直接复用；其二，黄块只在回合结束才登场——反向扫描出每步的 reward-to-go、把 running-mean 当基线；其三，绿块把定理落成三步——优势 A=G−b（期望不变、方差变小）、∇logπ=onehot−probs（softmax 专属梯度）、θ 沿 lr·A·∇logπ 上坡——虚线回蓝块表示“更新完用新 θ 采样下一回合”。图的三个颜色正是本课的三层结构。

## 三、操作前准备

纯 Python（`math` 与 `random`）。课程页内嵌五段代码（`policy_logits`/`softmax`、`sample_action`/`log_prob`、`rollout`、`reinforce_step`、基线讨论）。页面引用的 `N_ACTIONS`、`theta` 初始化、`compute_returns`、4×4 环境定义未在页面给出（完整版在仓库 `code/main.py`），第五节补。不需要 GPU、不需要下载数据。

## 四、Build It：五步代码与中文讲解

### 4.1 第 1 步：softmax 策略网络

课程页代码（逐字转录，仅加中文注释）：

~~~python
def policy_logits(theta, state_features):
    return [dot(theta[a], state_features) for a in range(N_ACTIONS)]

def softmax(logits):
    m = max(logits)
    exps = [exp(l - m) for l in logits]
    Z = sum(exps)
    return [e / Z for e in exps]
~~~

线性策略（每个动作一组权重）。`m = max` 是数值稳定（减最大值再 exp）。表格环境的全部“网络”就这两行；上 Atari 时把线性换 CNN、softmax 头保留。

### 4.2 第 2 步：采样与 log-概率

课程页代码（逐字转录，仅加中文注释）：

~~~python
def sample_action(probs, rng):
    x = rng.random()
    cum = 0
    for a, p in enumerate(probs):
        cum += p
        if x <= cum:
            return a
    return len(probs) - 1

def log_prob(probs, a):
    return log(probs[a] + 1e-12)
~~~

`sample_action` 是“轮盘赌”采样；`log_prob` 求对数概率（+1e-12 防 log0）。

### 4.3 第 3 步：带 log-probs 的 rollout

课程页代码（逐字转录，仅加中文注释）：

~~~python
def rollout(theta, env, rng, gamma):
    trajectory = []
    s = env.reset()
    while not done:
        logits = policy_logits(theta, s)
        probs = softmax(logits)
        a = sample_action(probs, rng)
        s_next, r, done = env.step(s, a)
        trajectory.append((s, a, r, probs))
        s = s_next
    return trajectory
~~~

on-policy 采样一整回合，**把 probs 一并存进轨迹**——更新时重算 logits 才能拿 ∇logπ。

### 4.4 第 4 步：REINFORCE 更新

课程页代码（逐字转录，仅加中文注释）：

~~~python
def reinforce_step(theta, trajectory, gamma, lr, baseline=0.0):
    returns = compute_returns(trajectory, gamma)
    for (s, a, _, probs), G in zip(trajectory, returns):
        advantage = G - baseline
        grad_log_pi_a = [-p for p in probs]
        grad_log_pi_a[a] += 1.0
        for i in range(N_ACTIONS):
            for j in range(len(s)):
                theta[i][j] += lr * advantage * grad_log_pi_a[i] * s[j]
~~~

`grad_log_pi_a = [-p for p in probs]; grad_log_pi_a[a] += 1.0` 就是 **∇logπ=onehot−probs**。更新式=lr×优势×onehot−probs×特征——0.3 第二步的机器版。`compute_returns`（页面未给）就是 reward-to-go 的反向扫描（第03课 `returns_from`）。

### 4.5 第 5 步：基线

对最近几回合的 G 取 running mean，就够 4×4 跑起来，约 500 回合收敛（课程参考）。**把基线升级成学习的 V̂(s)，就是 actor-critic（第07课）。** vanilla（无基线）要几千回合——0.3 第三、四步的量级差就来自这里。

## 五、把代码运行起来：补充入口与检查

（补充）补 `N_ACTIONS`、`compute_returns`、4×4 环境与完整训练循环，核对 0.3 数字（**自写代码，非课程页代码**）：

~~~python
# 本块中文说明：（补充）自写的完整 REINFORCE，非课程页代码。
import random, math
from math import exp, log

GRID, TERMINAL = 4, (3, 3)
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
ALIST = list(ACTIONS)
N_ACTIONS = 4

def step(state, action):
    if state == TERMINAL:
        return state, 0.0, True
    dr, dc = ACTIONS[action]
    r = min(max(state[0] + dr, 0), GRID - 1)
    c = min(max(state[1] + dc, 0), GRID - 1)
    return (r, c), -1.0, (r, c) == TERMINAL

def feat(s):
    v = [0.0] * 16
    v[s[0] * 4 + s[1]] = 1.0
    return v

def policy_logits(theta, f):
    return [sum(w * fv for w, fv in zip(theta[a], f)) for a in range(N_ACTIONS)]

def softmax(logits):
    m = max(logits)
    e = [exp(l - m) for l in logits]
    Z = sum(e)
    return [v / Z for v in e]

def compute_returns(trajectory, gamma):
    rets = [0.0] * len(trajectory)
    G = 0.0
    for t in reversed(range(len(trajectory))):
        G = trajectory[t][2] + gamma * G
        rets[t] = G
    return rets

def reinforce_episode(theta, gamma, baseline, rng):
    traj = []
    s = (0, 0)
    for _ in range(60):
        f = feat(s)
        probs = softmax(policy_logits(theta, f))
        x = rng.random(); cum = 0.0; a = 0
        for ai, p in enumerate(probs):
            cum += p
            if x <= cum:
                a = ai; break
        s2, r, done = step(s, ALIST[a])
        traj.append((f, a, r, probs))
        s = s2
        if done:
            break
    rets = compute_returns(traj, gamma)
    for (f, a, _, probs), G in zip(traj, rets):
        adv = G - baseline
        grad = [(1.0 if i == a else 0.0) - p for i, p in enumerate(probs)]
        for i in range(N_ACTIONS):
            for j in range(16):
                theta[i][j] += 0.05 * adv * grad[i] * f[j]
    return sum(r for _, _, r, _ in traj)

rng = random.Random(7)
theta = [[rng.uniform(-0.01, 0.01) for _ in range(16)] for _ in range(N_ACTIONS)]
baseline = 0.0
for ep in range(1000):
    G = reinforce_episode(theta, 0.9, baseline, rng)
    baseline = baseline + 0.1 * (G - baseline)
# greedy 评估
s, Ge, k = (0, 0), 0.0, 0
for _ in range(60):
    f = feat(s)
    logits = policy_logits(theta, f)
    a = max(range(N_ACTIONS), key=lambda i: logits[i])
    s2, r, done = step(s, ALIST[a])
    Ge += (0.9 ** k) * r; k += 1; s = s2
    if done:
        break
print(f"1000 回合后贪心折扣回报 {Ge:.3f}  # 期望 ≈ -4.686（γ=0.9 最优）")
~~~

检查方法：训练早期 greedy 回报应停在 −10 附近（撞墙循环），中段跳升到 −4.686 并保持；加入基线前后对比回合数差异（vanilla 需数千回合）。本机结果与第十一节一致。

## 六、Use It：2026 年 REINFORCE 的位置

REINFORCE 很少被直接跑，但它的梯度公式无处不在（课程页口径）：

| 用况 | 派生方法 |
| --- | --- |
| 连续控制 | PPO / SAC，高斯策略 |
| LLM 的 RLHF | PPO＋KL 惩罚，token 级策略（[第09课](<09：奖励建模与 RLHF.md>)） |
| LLM 推理（DeepSeek） | GRPO——REINFORCE 的组间相对基线版、无 critic（[第12课](<12：游戏 RL——AlphaZero、MuZero 与 LLM 推理时代.md>)） |
| 多智能体 | centralized-critic REINFORCE（MADDPG、COMA） |
| 离散动作机器人 | A2C、A3C、PPO |
| 仅偏好数据 | DPO——REINFORCE 重写为偏好似然损失、免除采样 |

看到 2026 训练脚本里 `loss = -advantage * log_prob`，**那就是带基线的 REINFORCE**。DPO、GRPO、RLOO 整篇论文都是在这一个式子上做方差削减。

## 七、失败模式与工程注意

1. **梯度爆炸**：回报可能巨大。算完批量后先把 G 归一化到 ~N(0,1) 再乘 ∇logπ。
2. **熵坍塌**：策略太早收敛成近确定性、停止探索、卡死。加熵奖励 β·H(π(·|s))。
3. **高方差**：vanilla REINFORCE 要数千回合。critic 基线（第07课）或 TRPO/PPO trust-region（第08课）是标准修法。
4. **样本低效**：on-policy 意味着一次更新后数据作废。重要性采样校正能复用数据，代价是方差（PPO 的 ratio 就是一个 clip 的 IS 权重）。
5. **梯度非平稳**：100 回合前的旧梯度用的是旧 π。on-policy 方法因此要频繁更新。
6. **credit assignment**：不用 reward-to-go，过去奖励就变噪声。**永远用 reward-to-go。**
7. **（补充）naive 线性特征的贪婪初始循环**：权重≈0 时 softmax 近均匀、贪心退化撞墙（本机早期 −9.982）；这是初始化+探索的正常表现，随训练自然跳出，不是 bug。若担心跑偏，用 UCB 或 ε 贪心在策略层兜底。

## 八、Ship It：本课可复用的中文检查模板

本课的产出物是一个技能文件（`outputs/skill-policy-gradient-trainer.md`）：为任务产出 REINFORCE/actor-critic/PPO 配置并诊断方差。中文学习版自查模板（直接保存在本篇，不另建文件）：

~~~markdown
给定环境（离散/连续动作、水平长度、奖励统计）：
1. 策略头：softmax（离散）或高斯（连续），并给出参数量。
2. 基线：无（vanilla）、running mean、学习的 V̂(s) 或 A2C critic。
3. 方差控制：reward-to-go 默认开、回报归一化、梯度裁剪值。
4. 熵奖励：系数 β 与衰减日程。
5. 批量：每次更新的回合数；on-policy 的新鲜度契约。
红线自查：水平 > 500 步却用无基线 REINFORCE → 拒绝；连续动作用 softmax 头 → 拒绝；
β=0 且观测到策略熵 < 0.1 → 标为熵坍塌。
~~~

## 九、Exercises：练习与验收方法

1. **Easy**：4×4 上实现线性 softmax REINFORCE，无基线训练 1,000 回合。画学习曲线、量回报标准差（方差）。
2. **Medium**：加 running-mean 基线再跑。对比样本效率与方差：基线把“到达收敛的回合数”压缩了多少？验收标准：本机参考带基线 ~150 回合达 −4.686，vanilla 数千回合仍晃。
3. **Hard**：加熵奖励 β·H(π)。扫 β∈{0, 0.01, 0.1, 1.0}，画最终回报与策略熵。验收标准：中等 β 保持探索不掉回报、β 过大回报被拖低；能说出该任务的甜点区。

## 十、术语与完成标准

**关键术语对照（“人们怎么说” vs “实际是什么”）：**

| 术语 | 通俗说法 | 实际含义 |
| --- | --- | --- |
| 策略梯度 | “直接训练策略” | ∇J(θ)=E[G·∇logπ_θ(a|s)]，由对数导数技巧导出 |
| REINFORCE | “最早的 PG 算法” | Williams (1992)：MC 回报 × log-策略梯度 |
| 对数导数技巧 | “得分函数估计器” | ∇P(τ;θ)=P(τ;θ)·∇logP(τ;θ)——让期望梯度可算 |
| 基线 | “方差削减” | 任意 b(s) 从 G 减去；因 E[b·∇logπ]=0 而无偏 |
| reward-to-go | “只看未来回报” | 用 G_tᶠʳᵒᵐ ᵗ 而不是 G_0；正确且更低方差 |
| 熵奖励 | “鼓励探索” | 目标加 +β·H(π(·|s))，防策略坍塌 |
| on-policy | “用刚看到的数据训练” | 梯度期望对当前策略取——旧数据不能直接复用 |
| 优势 | “比平均好多少” | A(s,a)=G(s,a)−V(s)；REINFORCE-带基线真正乘上的量 |

完成检查：

- 能手算 0.3 的三步：softmax 概率 [0.2312, 0.6285, 0.1402]、梯度 [−0.2312, +0.3715, −0.1402]；一次更新量 [−0.0231, +0.0372, −0.014]；4×4 收敛轨迹（−9.98 早期 → 150 回合 −4.686）。
- 能默写证明骨架：对数导数技巧→环境项消失→定理。
- 能用一句话解释基线“期望不变、方差变小”。
- 能说清 reward-to-go 与 G_0 的差别与必要性。
- 能说出 softmax 策略梯度形（onehot−probs）及高斯策略的存在。

**延伸阅读**（课程页 Further Reading 的整理）：

- Williams (1992)《Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning》——REINFORCE 原论文。
- Sutton et al. (2000)《Policy Gradient Methods for RL with Function Approximation》——现代策略梯度定理。
- Sutton & Barto (2018) 第 13 章《Policy Gradient Methods》——教科书表述。
- OpenAI Spinning Up 的 VPG/REINFORCE 页——带 PyTorch 的教学实现。
- Peters & Schaal (2008)《RL of Motor Skills with Policy Gradients》——方差削减与自然梯度视角，连接 REINFORCE 与 TRPO/PPO。

## 十一、验证范围与来源许可

课程页抓取成功（2026-12-15，URL 见篇首来源行；另经课程站 `.md` 尾缀接口取全文核对）。课程页内嵌代码五段——`policy_logits`/`softmax`、`sample_action`/`log_prob`、`rollout`、`reinforce_step`——逐字转录（仅加中文注释，未改逻辑）；`N_ACTIONS`、`theta` 初始化、`compute_returns` 与 4×4 环境定义页面未给，第五节以（补充）代码补齐并显式标注。

本机复核（Windows · Python 3.12 · 纯标准库，2026-12-15）：softmax(z=[1.0,2.0,0.5]) → [0.2312, 0.6285, 0.1402]；a=1 时的 ∇logπ=[−0.2312, +0.3715, −0.1402]。一次更新（A=+1、lr=0.1）：θ 变化 [−0.0231, +0.0372, −0.014]。REINFORCE 收敛实验（16 维 one-hot、线性 softmax 4×16、running-mean 基线、lr=0.05、γ=0.9、seed=7）：greedy 折扣回报回合 0/50/100 检查点为 −9.982，回合 150 起 −4.686 并保持至 1450 回合（每 50 回合记录一次；课程参考“带基线约 500 回合”为其配置口径）。未训练任何神经网络框架、未调用外部 API。标“课程参考”的数值均来自课程页原文。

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
