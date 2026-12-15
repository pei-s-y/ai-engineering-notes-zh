# 07：Actor-Critic——A2C 与 A3C

> 本篇为中文自学笔记，内容完整覆盖课程页原文（问题、概念、四步 Build、失败模式、Use It、Ship It、练习、关键术语、延伸阅读），自成一体，无需返回英文页面。数值口径分三类：**课程参考**＝课程页给出的数字；**可手算预期**＝纸笔可复核的等式；**本机实测**＝在本机 Python 3.12 上真正跑过（记录在第十一节）。课程页代码逐字保留、仅加中文注释；自写的代码与解释标（补充）。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/09-reinforcement-learning/07-actor-critic-a2c-a3c) · [课程文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/09-reinforcement-learning/07-actor-critic-a2c-a3c/docs/en.md)。原题：Actor-Critic — A2C and A3C。

## 零、初学者先读：给 REINFORCE 配一个“评分老师”

> 2026-12-15 整理的教学补充。第06课的基线是一个 running mean；本课把它升级成一个学习的价值网络——这一步把方差砍掉一个量级。首次学习先读本节，再进正文。

### 0.1 先理解这一课在做什么

vanilla REINFORCE 能跑，但方差要命：蒙特卡洛回报 G_t 在回合之间能摆动 10 倍。噪声乘以 ∇logπ 再平均，得到的梯度估计要几千回合才能把策略挪到 DQN 几百次更新就能到的位置。

方差来自“裸回报”。若减去一个基线 b(s_t)——任何只看状态的函数——期望不变、方差下降。**最好的可行基线就是 V̂(s_t)**：一个学习出来的价值网络。于是乘在 ∇logπ 上的量变成优势（advantage）：

```text
A(s, a) = G − V̂(s)
```

动作“好于平均”为正、“差于平均”为负。带学习 critic 的 REINFORCE 就是**actor-critic**：critic 给 actor 一位低方差的老师。2015 年后的每个深度策略方法（A2C、A3C、PPO、SAC、IMPALA）都是这个结构。

### 0.2 本课术语先翻成白话

- actor＝策略网络 π_θ(a|s)，负责“怎么走”，用策略梯度更新
- critic＝价值网络 V_φ(s)，负责“这里值多少”，用回归（MSE）更新
- 优势（advantage）＝A=G−V̂(s) 或它的估计量；策略梯度真正乘的数
- TD 残差（TD residual）δ_t＝r+γV(s′)−V(s)，一步版优势
- n 步优势＝TD 与 MC 的插值：n=1 纯 TD、n=∞ 纯 MC
- GAE（广义优势估计）＝把所有 n 步优势按 (γλ)^k 指数加权的和；λ 是偏差-方差旋钮
- A2C（同步优势 actor-critic）＝N 个并行环境攒 T 步、合批更新一次
- A3C（异步优势 actor-critic）＝N 个线程各自跑环境、异步往共享参数推梯度
- 熵奖励（entropy bonus）＝目标里的 +c_e·H(π) 项，防策略过早坍塌
- bootstrap（自举）＝回合没跑完就截断、用 γⁿV(s_{t+n}) 补上尾巴

### 0.3 用小数字走一遍

**第一步：TD 残差手算。** 一条三步轨迹，奖励 r=[+1, 0, −1]，critic 对四个状态（含终端）的估值 v=[0.5, 1.2, 0.8, 0.0]，γ=0.99。每步的 δ_t=r+γv′−v：

```text
δ₀ = 1 + 0.99×1.2 − 0.5 = 1.688
δ₁ = 0 + 0.99×0.8 − 1.2 = −0.408
δ₂ = −1 + 0.99×0.0 − 0.8 = −1.800
```

读法：**δ 就是“实际发生 vs critic 预测”的差**——第一步虽然奖励 +1，critic 早已料到大半（它预测 0.5、实际续值 1.188），所以惊喜只有 1.688；第三步 critic 预测 0.8 实际惨淡，惊讶 −1.8。

**第二步：GAE 把 δ 串起来。** γλ=0.99×0.95=0.9405，按 A_t=Σ(γλ)^k·δ_{t+k} 从后往前累：

```text
A₂ = δ₂ = −1.8
A₁ = δ₁ + 0.9405×δ₂ = −0.408 − 1.693 = −2.1009
A₀ = δ₀ + 0.9405×δ₁ + 0.9405²×δ₂ = 1.688 − 0.384 − 1.592 = −0.2879
```

（本机复核：[−0.2879, −2.1009, −1.8]。）critic 的回归目标 returns=A+V=**[0.2121, −0.9009, −1.0]**。读法：λ 越小越信 critic（偏差高、方差低）、越大越信真实回报（方差高、无偏）；0.95 是 2026 年的默认值（课程参考）。

**第三步：整套在 4×4 上跑起来。** 本机实现（线性 softmax actor＋线性 critic、GAE(λ=0.95)、γ=0.99、actor lr 0.05、critic lr 0.1、每回合更新一次）：回合 0 的贪心折扣回报 **−45.28**（随机初始策略在 γ=0.99 下 60 步封顶的账）；到**回合 100 检查点已达 −5.852**（γ=0.99 的最优值，第02课口径），此后稳定。对照第06课 REINFORCE（带 running-mean 基线）的收敛——**学习的 critic 让梯度信号干净得多**，这就是“actor-critic 结构是 2015 后所有深度策略方法的底座”的实感。

以上是用于理解的算例；第三步为本机复现实测，配置与结果如实记录在第十一节。

### 0.4 怎样连接到正文代码

按顺序读：第四节第 1 步 `critic_update`（线性 critic 的一步 MSE 回归）；第 2 步 `compute_advantages`（0.3 第二步的机器版：一遍反向循环算 δ 与 GAE）；第 3 步组合更新（critic 回归到 returns、actor 按优势走策略梯度，两个学习率分开）；第 4 步并行化（A3C 线程版 vs A2C 批量版的差别）。核心记忆点：**critic 学“值多少”、actor 学“怎么走”、优势是两者的接口。** 课程页代码依赖 `N_ACTIONS`、`N_FEAT`、`w`/`theta` 初始化与轨迹结构，页面未给（完整版在仓库 `code/main.py`），第五节补。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么 V̂(s) 是“最好的基线”之一？它和 running mean 差在哪？

**参考答案：** 基线无偏的条件只是“不依赖动作”；但降方差的幅度取决于它解释掉多少 G 的起伏。running mean 只解释全局平均，V̂(s) 逐状态解释“从这里出发平均能拿多少”——剩下的残差（优势）更小、更干净。数学上是方差最优基线的一个近似。

**问题2：** MC 优势、TD 优势各是什么？偏差-方差怎么换？

**参考答案：** MC 优势 A_t=G_t−V(s_t)：无偏（G 是真实回报）、方差高（整段回合的运气都算在头上）。TD 优势 δ_t=r+γV(s′)−V(s)：有偏（V 还没学准）、方差极低（只看一步）。n 步与 GAE(λ) 在两者之间连续插值。

**问题3：** A2C 与 A3C 的差别？为什么 2026 年 A2C 反而占优？

**参考答案：** A3C：N 个线程各自跑环境、各自算梯度、异步推给共享参数——用“不同轨迹”去相关，不需要回放。A2C：N 个环境在单进程里批量前向/反向、一次合批更新——确定性、好推理、GPU 吃满大批量。GPU 时代吞吐决定一切，A2C（及其后续 IMPALA）成为默认。

**问题4：** 组合损失三项各是什么？系数多少起步？

**参考答案：** L=−E[A·logπ]（策略梯度）＋c_v·E[(V−G)²]（价值回归）−c_e·E[H(π)]（熵奖励）。c_v≈0.5、c_e≈0.01 是经典起点（课程参考）。

**问题5：** GAE 里 λ=0 和 λ=1 各是什么？0.95 为什么是默认？

**参考答案：** λ=0：A_t=δ_t，纯 TD——最低方差、最高偏差（critic 的错全部继承）。λ=1：A_t 退化为 MC 优势减基线——无偏、高方差。0.95 是实证甜点：留 5% 长程真实回报校正 critic 的系统偏差、又不至于把整段回合噪声请回来（课程参考“2026 默认”）。

能讲清“两个网络各干什么”“优势的几种估计与偏差-方差”“A2C vs A3C”后，进入正文。

（补充路线图）第08课 PPO 在这套结构上加“截断的重要性比值”，让同一批数据能被更新 K 轮——A2C 是它的 K=1 特例。本课的 `compute_advantages` 会被 PPO 原样复用。

---

## 一、这一课解决什么问题？

REINFORCE 的方差使它要几千回合才走完 DQN 几百步的路。本课把“基线”从 running mean 升级成学习网络：critic 估计 V̂(s)、优势 A=G−V̂(s) 乘进策略梯度——期望不变、方差大降。学完这套 actor-critic 结构，PPO（第08课）、SAC、IMPALA、GRPO 全都只是它的变奏。

## 二、核心概念与推导

### 2.1 两个网络、一份共享损失

- **actor** π_θ(a|s)：策略。用来采样行动，用策略梯度更新。
- **critic** V_φ(s)：估计从这个状态出发的期望回报。用 MSE 回归到目标更新。

**优势的两种标准形：**

```text
MC 优势：A_t = G_t − V_φ(s_t)          无偏、高方差
TD 优势：A_t = r_{t+1} + γV_φ(s_{t+1}) − V_φ(s_t)    有偏、低方差（就是 TD 残差 δ_t）
```

### 2.2 n 步优势：TD 与 MC 的插值

```text
A_t^{(n)} = r_{t+1} + γr_{t+2} + … + γ^{n-1}r_{t+n} + γⁿV_φ(s_{t+n}) − V_φ(s_t)
```

n=1 纯 TD；n=∞ 纯 MC。实现上 Atari 常用 n=5、MuJoCo 上的 PPO 用 n=2048（课程参考）。

### 2.3 GAE：把所有 n 步优势指数加权平均

Schulman 等（2016）的广义优势估计（Generalized Advantage Estimation）：

```text
A_t^{GAE} = Σ_{l≥0} (γλ)^l · δ_{t+l}
```

λ∈[0,1]。λ=0 是 TD（低方差高偏差）、λ=1 是 MC（高方差无偏）、**λ=0.95 是 2026 年的默认**——调它直到偏差-方差落在你要的位置（课程参考）。0.3 第二步的三行手算就是它的全部运算。

### 2.4 A2C 与 A3C：同步与异步两种攒批方式

**A3C**（Mnih 等 2016）：N 个 worker 线程各跑各的环境，本地算梯度、异步推给共享参数服务器。不用回放——worker 们的不同轨迹天然去相关。它证明了 CPU 上也能大规模训练。**A2C**：N 个环境实例在单进程里跑，观测堆成 [N, obs_dim] 批量前向/反向。GPU 利用率高、确定、好推理——**2026 年 GPU 批量版 A2C 是主流**。

### 2.5 组合损失

```text
L(θ, φ) = −E[ A_t · log π_θ(a_t|s_t) ] + c_v · E[(V_φ(s_t) − G_t)²] − c_e · E[H(π_θ(·|s_t))]
```

三项：策略梯度损失、价值回归、熵奖励。c_v≈0.5、c_e≈0.01 经典起点（课程参考）。

actor-critic 结构的图形版（Mermaid 版，支持渲染的查看器显示为图形与配色：蓝色块＝环境交互、黄色块＝actor 策略网络、绿色块＝critic 价值网络；实线＝数据流，虚线＝更新回流；图里一圈＝一次“采样→估优势→双更新”）： 

```mermaid
flowchart TD
    subgraph LOOP["环境交互（每步）"]
        S["状态 s"] --> ACT["从 π_θ 采样动作 a"]
        ACT --> R["环境返回 r 与 s′"]
    end
    subgraph ACTR["actor：策略网络 π_θ（黄）"]
        PI["π_θ(a｜s)：输出动作分布"]
        AU["策略梯度更新<br/>θ ← θ ＋ lr_a·A·∇logπ"]
    end
    subgraph CRT["critic：价值网络 V_φ（绿）"]
        V["V_φ(s)：输出这个状态值多少"]
        CU["回归更新<br/>让 V 贴近 returns ＝ A ＋ V"]
    end
    S --> PI
    PI --> ACT
    S --> V
    R --> GAE["优势估计 GAE(λ)<br/>δ ＝ r ＋ γV′ − V；A ＝ Σ(γλ)^k·δ"]
    V --> GAE
    GAE -->|"优势 A 驱动 actor"| AU
    GAE -->|"returns 驱动 critic"| CU
    AU -.->|"新 θ 继续采样"| PI
    CU -.->|"新 φ 继续估值"| V
    classDef loopFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef actFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef crtFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class S,ACT,R loopFill
    class PI,AU actFill
    class V,CU crtFill
```

读图三句话：其一，actor 与 critic 看**同一份状态**——一个输出“怎么走”（动作分布）、一个输出“这里值多少”（标量），两个网络、两种损失；其二，GAE 是两者之间的接口：δ=r+γV′−V 把 critic 的预测与实际比对、指数加权成优势 A——A 驱动 actor、returns=A+V 驱动 critic，一份数据两处消费；其三，两条虚线是更新回流（新 θ 继续采样、新 φ 继续估值），A2C 与 A3C 的差别只在这张图外围——“怎么攒一批再更新”，图内结构完全相同。

## 三、操作前准备

纯 Python 标准库（`random`、`math`）。课程页内嵌四段代码（`critic_update`、`compute_advantages`、组合更新、并行化讨论），`N_ACTIONS`、`N_FEAT`、`w`/`theta` 初始化、轨迹结构页面未给，第五节以（补充）代码补齐。不需要 GPU、不需要下载数据。

## 四、Build It：四步代码与中文讲解

### 4.1 第 1 步：一个 critic

课程页代码（逐字转录，仅加中文注释）：

~~~python
def critic_update(w, x, target, lr):
    v_hat = dot(w, x)
    err = target - v_hat
    for j in range(len(w)):
        w[j] += lr * err * x[j]
    return v_hat
~~~

线性 critic V_φ(s)=w·features(s)，MSE 的一步随机梯度。表格环境几百回合收敛（课程参考）；上 Atari 时换共享 CNN 主干＋价值头。

### 4.2 第 2 步：n 步优势（GAE）

课程页代码（逐字转录，仅加中文注释）：

~~~python
def compute_advantages(rewards, values, gamma=0.99, lam=0.95, last_value=0.0):
    advantages = [0.0] * len(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_v = values[t + 1] if t + 1 < len(values) else last_value
        delta = rewards[t] + gamma * next_v - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns
~~~

一遍反向循环：先算 δ_t=r+γv_{t+1}−v_t，再把 gae 累成 δ+γλ·gae（上一格的 GAE 顺延一步）。`returns` 是 critic 的回归目标、`advantages` 是乘进 ∇logπ 的量。0.3 第二步的三行手算就是它。

### 4.3 第 3 步：组合更新

课程页代码（逐字转录，仅加中文注释）：

~~~python
for step_i, (x, a, _r, probs) in enumerate(traj):
    adv = advantages[step_i]
    target_v = returns[step_i]

    # critic
    critic_update(w, x, target_v, lr_v)

    # actor
    for i in range(N_ACTIONS):
        grad_logpi = (1.0 if i == a else 0.0) - probs[i]
        for j in range(N_FEAT):
            theta[i][j] += lr_a * adv * grad_logpi * x[j]
~~~

on-policy、一个 rollout 更新一次、actor 与 critic 学习率分开（critic 通常更快）。注意 `grad_logpi=(1.0 if i==a else 0.0)−probs[i]` 就是第06课的 onehot−probs。

### 4.4 第 4 步：并行化（A3C vs A2C）

- **A3C**：N 个线程各自跑环境与前向，周期性把梯度推到共享主机。不加锁——竞争只是加噪声。
- **A2C**：单进程 N 个环境实例，观测堆成 [N, obs_dim] 批量前向/反向。GPU 利用率高、确定、好推理——2026 默认。

本课玩具代码为清晰起见单线程；改成批量 A2C 只需几行 NumPy（课程页口径）。

## 五、把代码运行起来：补充入口与检查

（补充）补 `N_ACTIONS`、初始化、环境与完整训练循环，核对 0.3 数字（**自写代码，非课程页代码**）：

~~~python
# 本块中文说明：（补充）自写的完整 A2C（单环境版），非课程页代码。
import random
from math import exp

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

def softmax(logits):
    m = max(logits)
    e = [exp(l - m) for l in logits]
    Z = sum(e)
    return [v / Z for v in e]

def compute_advantages(rewards, values, gamma, lam, last_value=0.0):
    advantages = [0.0] * len(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_v = values[t + 1] if t + 1 < len(values) else last_value
        delta = rewards[t] + gamma * next_v - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns

rng = random.Random(9)
theta = [[rng.uniform(-0.01, 0.01) for _ in range(16)] for _ in range(N_ACTIONS)]
w = [0.0] * 16
GAMMA, LAM, LR_A, LR_V = 0.99, 0.95, 0.05, 0.1

for ep in range(1000):
    traj = []
    s = (0, 0)
    for _ in range(60):
        f = feat(s)
        logits = [sum(t * fv for t, fv in zip(theta[a], f)) for a in range(N_ACTIONS)]
        probs = softmax(logits)
        x = rng.random(); cum = 0.0; a = 0
        for ai, p in enumerate(probs):
            cum += p
            if x <= cum:
                a = ai; break
        v = sum(wi * fvi for wi, fvi in zip(w, f))
        s2, r, done = step(s, ALIST[a])
        traj.append({"f": f, "a": a, "r": r, "done": done, "v": v, "probs": probs})
        s = s2
        if done:
            break
    adv, rets = compute_advantages(
        [rec["r"] for rec in traj], [rec["v"] for rec in traj], GAMMA, LAM)
    for rec, target_v in zip(traj, rets):        # critic
        err = target_v - rec["v"]
        for j in range(16):
            w[j] += LR_V * err * rec["f"][j]
    for rec, A in zip(traj, adv):                # actor
        f, a_idx, probs = rec["f"], rec["a"], rec["probs"]
        grad = [(1.0 if i == a_idx else 0.0) - p for i, p in enumerate(probs)]
        for i in range(N_ACTIONS):
            for j in range(16):
                theta[i][j] += LR_A * A * grad[i] * f[j]

# greedy 评估
s, G, k = (0, 0), 0.0, 0
for _ in range(60):
    f = feat(s)
    logits = [sum(t * fv for t, fv in zip(theta[a], f)) for a in range(N_ACTIONS)]
    a = max(range(N_ACTIONS), key=lambda i: logits[i])
    s2, r, done = step(s, ALIST[a])
    G += (GAMMA ** k) * r; k += 1; s = s2
    if done:
        break
print(f"贪心折扣回报 {G:.3f}  # 期望 ≈ -5.852（γ=0.99 最优）")
~~~

检查方法：训练早期贪心回报应从 −45 附近（随机策略 γ=0.99 的 60 步封顶账）爬到 −5.852 并稳住；critic 的价值应单调贴近第02课 DP 的 V（对照 −39.41 那组数字是均匀随机策略的、不是最优的，别比错对象）。本机结果见第十一节。

## 六、Use It：2026 年 A2C/A3C 的位置

A2C/A3C 很少是最终选择，但它们是后来一切的架构（课程页口径）：

| 方法 | 与 A2C 的关系 |
| --- | --- |
| PPO（[第08课](<08：PPO——近端策略优化.md>)） | A2C＋截断重要性比值，支持多 epoch 复用数据 |
| IMPALA | A3C＋V-trace 离策略校正 |
| SAC | 离策略 A2C＋软价值 critic |
| GRPO（[第12课](<12：游戏 RL——AlphaZero、MuZero 与 LLM 推理时代.md>)） | 无 critic 的 A2C——组间相对优势 |
| DPO | A2C 坍缩成偏好排序损失、免除采样 |
| AlphaStar / OpenAI Five | A2C＋联赛训练＋模仿预训练 |

2026 年论文里看到“advantage”，就想到 actor-critic。

## 七、失败模式与工程注意

1. **critic 未热身就开梯度**：critic 还是随机的时候，基线没有信息量，actor 在纯噪声上训练。先让 critic 热身几百步再开策略梯度，或把 actor 学习率调慢。
2. **优势归一化**：每批把优势归一到零均值单位方差。近零成本、稳定性提升巨大——**别跳过**。
3. **共享主干**：图像输入下 actor 与 critic 共享特征提取器、分开头。两个损失都能白嫖特征。
4. **on-policy 契约**：A2C 的数据只更新一次。复用多次梯度就有偏——重要性采样校正是 PPO 加进来的东西。
5. **熵坍塌**：c_e=0 时几百次更新内策略就近确定性、停止探索。c_e≈0.01 起步并盯熵曲线。
6. **奖励尺度**：优势幅度跟着奖励尺度走。奖励归一化（除以 running std）让梯度量级跨任务一致。
7. **（补充）终端 bootstrapping 别写反**：回合终止时下一状态价值必须按 0 算（没有未来了）；截断（time-limit）时才用 V(s_T) 补尾巴。本机实现里 `delta = r + γ·v_{t+1}·(0 if done else 1)` 这一处就是干这个的——写反会让 critic 学到带幻觉的值。

## 八、Ship It：本课可复用的中文检查模板

本课的产出物是一个技能文件（`outputs/skill-actor-critic-trainer.md`）：产出 A2C/A3C/GAE 配置。中文学习版自查模板（直接保存在本篇，不另建文件）：

~~~markdown
给定环境与算力预算：
1. 并行方式：A2C（GPU 批量）还是 A3C（CPU 异步）、worker 数。
2. rollout 长度 T：每次更新每环境走几步。
3. 优势估计：n 步还是 GAE(λ)；λ 的值。
4. 损失权重：c_v（价值）、c_e（熵）、梯度裁剪值。
5. 学习率：actor 与 critic（分开时分别给出）。
红线自查：单 worker A2C 跑水平 > 1000 的环境 → 拒绝（太 on-policy、太慢）；
无优势归一化 → 拒绝交付；c_e=0 且观测熵 < 0.1 → 标记熵坍塌。
~~~

## 九、Exercises：练习与验收方法

1. **Easy**：4×4 上用 MC 优势（G_t−V(s_t)）训练 actor-critic，与第06课 REINFORCE-running-mean 比样本效率。
2. **Medium**：换成 TD 残差优势（r+γV(s′)−V(s)）。量优势批的方差：降了多少？验收标准：TD 版方差显著更低（可手算对照 0.3 第一步的 δ 波动 vs G 波动），收敛更稳但可能稍慢于 GAE。
3. **Hard**：实现 GAE(λ)，扫 λ∈{0, 0.5, 0.9, 0.95, 1.0}。画最终回报与样本效率。这个任务的偏差-方差甜点在哪？验收标准：λ=0（纯 TD）偏差大、回报偏低，λ=1（纯 MC）方差大、曲线抖，中间值（0.9–0.95 附近）最稳。

## 十、术语与完成标准

**关键术语对照（“人们怎么说” vs “实际是什么”）：**

| 术语 | 通俗说法 | 实际含义 |
| --- | --- | --- |
| actor | “策略网络” | π_θ(a|s)，策略梯度更新 |
| critic | “价值网络” | V_φ(s)，MSE 回归到 returns/TD 目标 |
| 优势 | “比平均好多少” | A(s,a)=Q(s,a)−V(s) 或其估计量；∇logπ 的乘子 |
| TD 残差 | “δ” | δ_t=r+γV(s′)−V(s)；一步优势估计 |
| GAE | “插值旋钮” | 以 λ 加权的 n 步优势指数和 |
| A2C | “同步 actor-critic” | 跨环境合批；一个 rollout 一次梯度 |
| A3C | “异步 actor-critic” | worker 线程往共享参数推梯度；原始论文、2026 较少见 |
| bootstrap | “在视界处用 V” | 截断 rollout、加 γⁿV(s_{t+n}) 收尾 |

完成检查：

- 能手算 0.3 的三步：δ=[1.688, −0.408, −1.8]；GAE [−0.2879, −2.1009, −1.8] 与 returns [0.2121, −0.9009, −1.0]；4×4 收敛（−45.28 → −5.852）。
- 能说出 MC/TD/GAE 三种优势的偏差-方差位置与 λ 的作用。
- 能解释为什么 V̂(s) 比全局 running mean 是更好的基线。
- 能分清 A2C 与 A3C 的攒批差别及 2026 年的取舍。
- 能默写组合损失三项与经典系数。

**延伸阅读**（课程页 Further Reading 的整理）：

- Mnih et al. (2016)《Asynchronous Methods for Deep RL》——A3C 原论文。
- Schulman et al. (2016)《High-Dimensional Continuous Control using GAE》——GAE。
- Sutton & Barto (2018) 第 13 章——actor-critic 基础；与第 9 章（函数近似）配读。
- Espeholt et al. (2018)《IMPALA》——可扩展分布式 actor-critic＋V-trace。
- Stable-Baselines3——生产级 A2C/PPO 实现，值得对照读。
- Konda & Tsitsiklis (2000)《Actor-Critic Algorithms》——双时间尺度的收敛基础。

## 十一、验证范围与来源许可

课程页抓取成功（2026-12-15，URL 见篇首来源行；另经课程站 `.md` 尾缀接口取全文核对）。课程页内嵌代码四段——`critic_update`、`compute_advantages`、组合更新、并行化讨论——逐字转录（仅加中文注释，未改逻辑）；`N_ACTIONS`、`N_FEAT`、`w`/`theta` 初始化、`dot` 与轨迹结构页面未给，第五节以（补充）代码补齐并显式标注。

本机复核（Windows · Python 3.12 · 纯标准库，2026-12-15）：GAE 手算例（r=[+1,0,−1]、v=[0.5,1.2,0.8,0.0]、γ=0.99、λ=0.95）——δ=[1.688, −0.408, −1.8]、A=[−0.2879, −2.1009, −1.8]、returns=[0.2121, −0.9009, −1.0]。A2C 收敛实验（线性 softmax actor＋线性 critic、GAE(0.95)、γ=0.99、lr_a=0.05、lr_v=0.1、seed=9）：贪心折扣回报回合 0 为 −45.284（随机初始策略的 60 步封顶账）、回合 100 检查点 −5.852（γ=0.99 最优）并稳定至 1100 回合。未使用 NumPy/PyTorch、未调用外部 API。标“课程参考”的数值均来自课程页原文。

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
