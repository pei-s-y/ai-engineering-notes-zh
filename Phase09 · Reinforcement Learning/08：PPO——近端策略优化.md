# 08：PPO——近端策略优化

> 本篇为中文自学笔记，内容完整覆盖课程页原文（问题、概念、五步 Build、失败模式、Use It、Ship It、练习、关键术语、延伸阅读），自成一体，无需返回英文页面。数值口径分三类：**课程参考**＝课程页给出的数字；**可手算预期**＝纸笔可复核的等式；**本机实测**＝在本机 Python 3.12 上真正跑过（记录在第十一节）。课程页代码逐字保留、仅加中文注释；自写的代码与解释标（补充）。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/09-reinforcement-learning/08-ppo) · [课程文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/09-reinforcement-learning/08-ppo/docs/en.md)。原题：Proximal Policy Optimization (PPO)。

## 零、初学者先读：一条裁剪，让旧数据能多用十轮

> 2026-12-15 整理的教学补充。A2C 用完即弃；PPO 给它加一个“别走太远”的护栏，让同一批数据能被更新 K 轮。首次学习先读本节，再进正文。

### 0.1 先理解这一课在做什么

A2C（[第07课](<07：Actor-Critic——A2C 与 A3C.md>)）是在策略的：梯度 E_πθ[A·∇logπ_θ] 要求数据来自**当前的** π_θ。更新一次、π_θ 变了，刚用的数据就过期了——再拿去用，梯度有偏。

但采样贵：Atari 上一批 rollout（8 环境×128 步＝1024 转移）要十几秒环境时间，用一次就扔太浪费。TRPO（2015）的解法是硬约束“每步更新后新旧策略的 KL 不超过 δ”——理论干净，但每次更新要解共轭梯度，2026 年没人跑。PPO（Schulman 等 2017）把硬约束换成**一条裁剪**：代码就多一行、每个 rollout 能跑 10＋个 epoch、不用共轭梯度。九年之后它仍是从 MuJoCo 到 RLHF 的默认策略梯度算法。

### 0.2 本课术语先翻成白话

- 重要性比值（importance ratio）r_t(θ)＝新策略与旧策略对同一个动作的概率之比；r=1 表示没变
- 截断代理目标（clipped surrogate）＝min(r·A, clip(r, 1−ε, 1+ε)·A)；PPO 的全部核心
- 信任域（trust region）＝每次更新限制策略变化幅度（KL）以保证单调改进的思想
- ε（clip 系数）＝比值的裁剪带宽，0.2 是事实标准
- K（epoch 数）＝同一批 rollout 复用更新的轮数，10 是标准值
- clip fraction（截断比例）＝比值落在带外的样本比例；健康区间 0.1–0.3
- KL 惩罚变体＝PPO 的另一形态：L−β·KL(π_θ‖π_old)，β 自适应；RLHF 里它还活着（对参考模型的 KL 本来就是约束）
- 解释方差（explained variance）＝1−Var(目标−预测)/Var(目标)，critic 质量 diagnostic

### 0.3 用小数字走一遍

**第一步：重要性比值与四象限。** 设 ε=0.2、优势 A=±1，看四个比值各自落进哪个格子（本机复核）：

| 象限 | 比值 r | 优势 A | clip(r) | r·A | clip·A | 目标 L=min(r·A, clip·A) | 梯度 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 好＋涨过头 | 1.5 | +1 | 1.2 | 1.5 | **1.2** | **1.20** | **置 0（截断）** |
| 好＋带内 | 0.9 | +1 | 0.9 | 0.9 | 0.9 | **0.90** | 活跃（r·A） |
| 坏＋涨过头 | 1.3 | −1 | 1.2 | −1.3 | −1.2 | **−1.30** | 活跃（继续压坏动作） |
| 坏＋掉过头 | 0.5 | −1 | 0.8 | −0.5 | −0.8 | **−0.80** | **置 0（截断）** |

读法三句：**越带且方向“有利”时梯度置 0**——好动作涨过 1+ε（第 1 行）不再追涨、坏动作掉过 1−ε（第 4 行）不再追杀；**反方向永远不设限**——好动作变少（A>0、r<1−ε）或坏动作变多（A<0、r>1+ε）时梯度照常全速修正（第 2、3 行，min 会自动取到原始 r·A）。这正是“**有利侧装天花板、有害侧不装刹车**”。注意第 3 行 min(−1.3, −1.2) 取的是**原始值 −1.3**——不是 clip 值；判断截断与否要看 min 取了谁，不能只看比值出没出带。

**第二步：为什么能多轮复用。** A2C 的数据用一次就扔。PPO 的 rollout 用 K 轮：每轮里 π_θ 都比上一轮离 π_old 更远，比值 r 逐渐漂出 [0.8, 1.2]；漂出后有利方向的更新自动冻结（第一步第 1、4 行的机制）——**护栏防止策略在一批数据上过拟合到爆炸**。这就是“每步一行代码”买来的复用权。

**第三步：4×4 上实测与诊断量。** 本机实现（线性 softmax actor＋线性 critic、GAE(0.95)、优势批内标准化、K=4、ε=0.2、γ=0.9）：贪心折扣回报从回合 0 的 **−9.98**（随机初始撞墙）到**回合 100 检查点 −4.686**（最优）并保持；训练末段平均 **KL≈0.0065**（课程参考区间 [0, 0.02]）、**截断比例≈0.02**（课程参考 0.1–0.3；本机小环境收敛后策略不再大幅漂移，低于参考区间属正常）。诊断量不达标时的动作见第 4.5 步与第七节。

以上是用于理解的算例；第三步为本机复现实测，配置与结果如实记录在第十一节。

### 0.4 怎样连接到正文代码

按顺序读：第四节第 1 步在 rollout 时记下 `log_pi_old`（快照只拍一次）；第 2 步 GAE（直接复用第07课 `compute_advantages`）；第 3 步截断代理更新（0.3 第一步四象限的机器版，`pg_grad = 0.0` 那行就是“置 0”）；第 4 步价值与熵两项损失；第 5 步三个诊断量（KL、截断比例、解释方差）。核心记忆点：**比值＝exp(log_new−log_old)；越带且有利→梯度置 0；min 管“有利侧装天花板”。** 课程页代码依赖 `theta`/`w` 初始化、`state_features`、环境定义（完整版在仓库 `code/main.py`），第五节补。

### 0.5 理解检查（含参考答案）

**问题1：** PPO 比 A2C 多买的到底是什么？用什么代价换的？

**参考答案：** 同一批 rollout 复用 K 轮（数据效率约 K 倍）。代价：数据变“轻微离策略”，用截断的重要性比值校正——比值出带且方向有利时梯度置 0，防策略漂离采样策略过远。

**问题2：** 为什么 `min(r·A, clip(r)·A)` 里要有 min？只用 clip(r)·A 行不行？

**参考答案：** 不行。只用 clip 值时，“有利方向已经出带”和“有害方向已经出带”都会被冻住，但**有害方向**（好动作被压、坏动作被抬）恰恰需要全速修正。min 保证：有利侧出带时取 clip 值（梯度 0、装天花板）、有害侧取原始 r·A（梯度活跃、不装刹车）——0.3 第一步第 2、3 行就是证据。

**问题3：** 比值为什么必须用 `exp(log_new − log_old)` 而不是 `new/old`？

**参考答案：** 数值稳定。概率很小、商可能溢出或下溢；对数域相减再 exp 是标准做法。logπ 还本来就是 softmax 的自然产物。

**问题4：** 三个诊断量各自的健康区间与超标动作？

**参考答案：** mean KL 应在 [0, 0.02]；超 0.1 → 减 K 或降 lr。截断比例应 0.1–0.3；≈0 → clip 从不触发，可升 lr/K；≥0.5 → 过拟合 rollout，降之。解释方差应爬向 1（critic 变准）。

**问题5：** 0.3 第一步第 3 行（A<0、r=1.3）为什么“不设刹车”？

**参考答案：** 坏动作的概率涨过头了，此时把 r 拉回带内是**有利方向**——min 取原始 −1.3，梯度全速压它。护栏只挡“在有利方向上跑过头还想继续加速”（第 1、4 行），不挡纠偏。

**问题6：** PPO-KL 变体在 2026 年哪里还活着？

**参考答案：** RLHF（第09课）。那里 KL 不是数值稳定技巧而是**产品约束**（防止模型漂离参考模型太远、 reward hacking），所以 RLHF 的 PPO 默认带 KL-to-reference 惩罚项。

能讲清“比值与截断四象限”“min 的方向性”“K 轮复用的逻辑”后，进入正文。

（补充路线图）第09课把 PPO 搬上 LLM：策略是语言模型、回报来自奖励模型、KL 锚住参考模型；第12课 GRPO 砍掉 critic、用组间相对优势——同一骨架的两种变奏。

---

## 一、这一课解决什么问题？

在策略方法的数据用一次就过期；采样又贵。TRPO 用硬 KL 约束解，但共轭梯度太重。PPO 用一条裁剪换掉硬约束：多一行代码、十倍数据复用、无共轭梯度——九年后仍是从机器人控制到 RLHF 的默认算法。本课在玩具网格世界上从零实现它的完整训练循环与三诊断量，学完你能读懂 2026 年任何一篇 RLHF 论文的方法节。

## 二、核心概念与推导

### 2.1 重要性比值

```text
r_t(θ) = π_θ(a_t|s_t) / π_{θ_old}(a_t|s_t)
```

新策略与“采数据那个旧策略”对同一动作的似然比。r=1 没变；r=2 表示新策略做这个动作的可能性翻倍。**它是把离策略数据拉回在策略梯度的校正系数**（重要性采样的权重）。

### 2.2 截断代理目标

```text
L^CLIP(θ) = E_t[ min( r_t(θ)·A_t, clip(r_t(θ), 1−ε, 1+ε)·A_t ) ]
```

两条：①A>0 且比值想涨过 1+ε——好动作别推过头，梯度拉平；②A<0 且比值想跌破 1−ε——坏动作别踩过头，梯度拉平。**min 管另一头**：比值朝不利方向走时照常给梯度（0.5 问题 2）。把 L 画成 r 的函数：分段线性，“好侧”一个平顶、“坏侧”一个平底。ε=0.2 是典型值。

### 2.3 完整 PPO 损失

```text
L(θ, φ) = L^CLIP(θ) − c_v·(V_φ(s_t) − V_t^target)² + c_e·H(π_θ(·|s_t))
```

与 A2C 同构：截断代理＋价值回归＋熵奖励。三系数惯例 c_v=0.5、c_e=0.01、ε=0.2（课程参考）。

### 2.4 训练循环

1. N 个并行环境各采 T 步，共 N×T 转移；
2. GAE 算优势、**算完即冻结为常数**；
3. 把 π_{θ_old} 快照下来；
4. K 个 epoch，每个 minibatch (s, a, A, V_target, log π_old)：算 r=exp(logπ_θ−logπ_old)，套 L^CLIP＋价值＋熵，梯度步；
5. 丢弃 rollout，回 1。

K=10、minibatch 64 是标准超参。PPO 皮实：±50% 以内数字 rarely matter（课程参考）。

### 2.5 KL 惩罚变体

原论文的另一形态：L=L^PG−β·KL(π_θ‖π_old)，β 按观测 KL 自适应（目标 1.5 倍就翻倍、一半就减半）。裁剪版赢了主流；KL 版活在 RLHF——那里对参考模型的 KL 本来就是永恒约束（第09课）。

PPO 训练循环的图形版（Mermaid 版，支持渲染的查看器显示为图形与配色：蓝色块＝采样与冻结、黄色块＝K 轮复用、绿色块＝诊断与丢弃；实线＝数据与更新流，虚线＝回到下一轮采样；图里黄块转 K 圈＝一批数据的全部更新）：

```mermaid
flowchart TD
    subgraph ROLL["① 采样（旧策略当快照）"]
        S1["用 π_old 采 N×T 步<br/>顺手记 log π_old(a|s)"]
        S2["GAE 算优势 A_t 与 returns<br/>算完冻结成常数"]
    end
    subgraph EPO["② K 轮 epoch 复用同一批数据"]
        RA["重要性比值 r ＝ exp(log π_θ − log π_old)"]
        MN["截断代理 min(r·A, clip(r, 1±ε)·A)"]
        UP["更新 θ：带内梯度照常<br/>越带且方向有利 → 梯度置 0"]
    end
    subgraph DIAG["③ 诊断与丢弃"]
        DG["盯 mean KL（健康 0～0.02）<br/>与截断比例（健康 0.1～0.3）"]
        DR["K 轮用完 → 丢弃数据<br/>π_old ← 当前 π_θ"]
    end
    S1 --> S2
    S2 --> RA
    RA --> MN --> UP
    UP -->|"下一 epoch 重算比值"| RA
    UP --> DG
    DR -.->|"回到 ① 采新一批"| S1
    classDef rollFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef epoFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef diagFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class S1,S2 rollFill
    class RA,MN,UP epoFill
    class DG,DR diagFill
```

读图三句话：其一，蓝块只发生一次——旧策略的 log 概率与 GAE 优势在采样时就冻结，K 轮里都是常数；其二，黄块转 K 圈是 PPO 的全部“复用”动作：每圈用**当前** π_θ 重算比值、越带且有利方向的样本自动失去梯度——护栏就是这样防止策略漂离采样分布的；其三，绿块是质量闸门——KL 超 0.1 减 K 降 lr、截断比例过高说明过拟合 rollout——诊断不达标的 PPO 论文不值得信。

## 三、操作前准备

纯 Python 标准库（`math`、`random`）。课程页内嵌五段代码（`log_pi_old` 采样、GAE、截断代理更新、价值与熵、诊断），`theta`/`w` 初始化、`state_features`、环境定义页面未给，第五节补。不需要 GPU、不需要下载数据。

## 四、Build It：五步代码与中文讲解

### 4.1 第 1 步：rollout 时拍快照 `log π_old(a|s)`

课程页代码（逐字转录，仅加中文注释）：

~~~python
for step in range(T):
    probs = softmax(logits(theta, state_features(s)))
    a = sample(probs, rng)
    s_next, r, done = env.step(s, a)
    buffer.append({
        "s": s, "a": a, "r": r, "done": done,
        "v_old": value(w, state_features(s)),
        "log_pi_old": log(probs[a] + 1e-12),
    })
    s = s_next
~~~

快照只拍一次（采样瞬间），K 轮更新里不改动。

### 4.2 第 2 步：GAE 优势（第07课）

同 A2C：`compute_advantages`，算完批内标准化。

### 4.3 第 3 步：截断代理更新

课程页代码（逐字转录，仅加中文注释）：

~~~python
for _ in range(K_EPOCHS):
    for mb in minibatches(buffer, size=64):
        for rec in mb:
            x = state_features(rec["s"])
            probs = softmax(logits(theta, x))
            logp = log(probs[rec["a"]] + 1e-12)
            ratio = exp(logp - rec["log_pi_old"])
            adv = rec["advantage"]
            surrogate = min(
                ratio * adv,
                clamp(ratio, 1 - EPS, 1 + EPS) * adv,
            )
            # backprop -surrogate, add value loss, subtract entropy
            grad_logpi = onehot(rec["a"]) - probs
            if (adv > 0 and ratio >= 1 + EPS) or (adv < 0 and ratio <= 1 - EPS):
                pg_grad = 0.0  # clipped
            else:
                pg_grad = ratio * adv
            for i in range(N_ACTIONS):
                for j in range(N_FEAT):
                    theta[i][j] += LR * pg_grad * grad_logpi[i] * x[j]
~~~

**“截断→零梯度”是 PPO 的心脏**：新策略在有利方向上已漂太远，更新停止。0.3 第一步四象限就是这两行的数值化。

### 4.4 第 4 步：价值与熵

加标准 MSE 到 critic 目标、熵奖励给 actor——同 A2C（第07课 2.5）。

### 4.5 第 5 步：诊断

每次更新盯三个量：

- **mean KL** E[log π_old−log π_θ]：应在 [0, 0.02]；冲过 0.1 → 降 K 或 lr。
- **截断比例**：比值出带样本占比，应 ~0.1–0.3；≈0 → clip 从不触发，升 lr/K；≈0.5＋ → 过拟合 rollout，降之。
- **解释方差** 1−Var(V_target−V_pred)/Var(V_target)：critic 质量，应爬向 1。

## 五、把代码运行起来：补充入口与检查

（补充）补初始化、环境与完整训练循环，核对 0.3 数字（**自写代码，非课程页代码**）：

~~~python
# 本块中文说明：（补充）自写的完整 PPO，非课程页代码。
import random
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

def softmax(logits):
    m = max(logits)
    e = [exp(l - m) for l in logits]
    Z = sum(e)
    return [v / Z for v in e]

def ppo_episode(theta, w, gamma, lam, eps_clip, K, lr_a, lr_c, ent_bonus, rng):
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
        traj.append({"f": f, "a": a, "r": r, "done": done, "v": v,
                     "log_old": log(probs[a] + 1e-12)})
        s = s2
        if done:
            break
    T = len(traj)
    adv = [0.0] * T
    gae = 0.0
    vals = [rec["v"] for rec in traj] + [0.0]
    for t in reversed(range(T)):
        delta = traj[t]["r"] + gamma * vals[t + 1] * (0 if traj[t]["done"] else 1) - vals[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    rets = [adv[t] + vals[t] for t in range(T)]
    m = sum(adv) / T
    sd = (sum((a - m) ** 2 for a in adv) / T) ** 0.5 + 1e-8
    adv = [(a - m) / sd for a in adv]
    n_clip, kl = 0, 0.0
    for _ in range(K):
        for i, rec in enumerate(traj):
            f, a_idx = rec["f"], rec["a"]
            logits = [sum(t * fv for t, fv in zip(theta[a2], f)) for a2 in range(N_ACTIONS)]
            probs = softmax(logits)
            logp = log(probs[a_idx] + 1e-12)
            ratio = exp(logp - rec["log_old"])
            A = adv[i]
            if (A > 0 and ratio >= 1 + eps_clip) or (A < 0 and ratio <= 1 - eps_clip):
                n_clip += 1
                pg = 0.0                      # 截断：梯度置 0
            else:
                pg = ratio * A
            for a2 in range(N_ACTIONS):      # actor（含熵奖励梯度）
                g = (1.0 if a2 == a_idx else 0.0) - probs[a2]
                gH = -probs[a2] * (1.0 + (0.0 if probs[a2] <= 0 else log(probs[a2])))
                for j in range(16):
                    theta[a2][j] += lr_a * (pg * g + ent_bonus * gH) * f[j]
            v_pred = sum(wi * fvi for wi, fvi in zip(w, f))   # critic
            err = rets[i] - v_pred
            for j in range(16):
                w[j] += lr_c * err * f[j] / T
            kl += rec["log_old"] - logp
    return kl / T, n_clip / T

rng = random.Random(3)
theta = [[rng.uniform(-0.01, 0.01) for _ in range(16)] for _ in range(N_ACTIONS)]
w = [0.0] * 16
for ep in range(1000):
    kl, cf = ppo_episode(theta, w, 0.9, 0.95, 0.2, 4, 0.05, 0.1, 0.01, rng)

s, G, k = (0, 0), 0.0, 0
for _ in range(60):
    f = feat(s)
    logits = [sum(t * fv for t, fv in zip(theta[a], f)) for a in range(N_ACTIONS)]
    a = max(range(N_ACTIONS), key=lambda i: logits[i])
    s2, r, done = step(s, ALIST[a])
    G += (0.9 ** k) * r; k += 1; s = s2
    if done:
        break
print(f"贪心折扣回报 {G:.3f}  # 期望 ≈ -4.686（γ=0.9 最优）")
~~~

检查方法：贪心回报应爬到 −4.686 并稳住；训练末段 KL 应在 0.01 量级、截断比例低于 0.1（小环境收敛后的正常形态）；若把 K 调到 30，截断比例应显著上升、训练开始抖（第七节第 2 条）。本机结果见第十一节。

## 六、Use It：2026 年 PPO 的版图

PPO 仍是默认 RL 算法（课程页口径）：

| 用况 | PPO 变体 |
| --- | --- |
| MuJoCo / 机器人控制 | 高斯策略 PPO＋GAE(0.95) |
| Atari / 离散游戏 | 分类策略 PPO、滚动 128 步 rollout |
| LLM 的 RLHF | KL-to-reference 惩罚＋奖励模型出分（[第09课](<09：奖励建模与 RLHF.md>)） |
| 大规模游戏智能体 | IMPALA＋PPO（AlphaStar、OpenAI Five） |
| 推理 LLM | GRPO（[第12课](<12：游戏 RL——AlphaZero、MuZero 与 LLM 推理时代.md>)）——无 critic 的 PPO 变体 |
| 仅偏好数据 | DPO——PPO＋KL 的闭式坍缩、免在线采样 |

PPO 的**损失形状**（截断代理＋价值＋熵）是 DPO、GRPO 和几乎一切 RLHF 管线的脚手架。

## 七、失败模式与工程注意

1. **ε 失调**：0.2 是事实标准。0.1 更新太怯、0.3＋ 容易不稳。
2. **epoch 太多**：K>20 常态性失稳（策略离 π_old 太远）。封顶 epoch，大网络尤其。
3. **无奖励归一化**：大奖励尺度吃掉 clip 带宽。算优势前按 running std 归一化奖励。
4. **忘优势归一化**：批内零均值单位方差是标配；跳过会毁掉多数 benchmark 上的表现。
5. **lr 不衰减**：PPO 吃线性衰减到 0；常数 lr 常更差。
6. **比值数学错**：永远 `exp(log_new − log_old)`，不要 `new/old`（数值稳定）。
7. **梯度符号反**：最大化代理＝最小化 −L^CLIP。**符号写反是最常见的 PPO bug。**
8. **（补充）四象限误读**：判断“截断与否”不能只看比值出没出带，要看 min 实际取了哪个值——A<0、r>1+ε 时 min 取原始 r·A（梯度活跃，0.3 第一步第 3 行），把它误标成“截断”会让你以为 PPO 在压制纠偏，实际它在全速纠偏。

## 八、Ship It：本课可复用的中文检查模板

本课的产出物是一个技能文件（`outputs/skill-ppo-trainer.md`）：产出 PPO 配置与诊断计划。中文学习版自查模板（直接保存在本篇，不另建文件）：

~~~markdown
给定环境与训练预算：
1. rollout 规模：N 环境 × T 步。
2. 更新日程：K epoch、minibatch 大小、lr 日程（线性衰减）。
3. 代理参数：ε、c_v、c_e、优势归一化开启。
4. 优势：GAE(λ)，显式给出 γ 与 λ。
5. 诊断计划：KL、截断比例、解释方差的阈值与告警动作。
红线自查：K > 30 或 ε > 0.3 → 拒绝（信任域不安全）；无优势归一化、
无 KL/截断监控 → 拒绝；截断比例持续 > 0.4 → 标记策略漂移。
~~~

## 九、Exercises：练习与验收方法

1. **Easy**：4×4 上跑 PPO（ε=0.2、K=4），与环境步数对齐对比 A2C（K=1）的样本效率。验收标准：本机参考 PPO 回合 100 检查点 −4.686；同预算下 A2C 收敛慢一档。
2. **Medium**：扫 K∈{1, 4, 10, 30}。画回报 vs 环境步，并跟踪每次更新的 mean KL。这个任务上 K 多大时 KL 爆？验收标准：K=30 时截断比例明显上升、训练抖动加剧（0.3 第二步机理的实测版）。
3. **Hard**：把截断代理换成自适应 KL 惩罚（KL 超 2×目标 β 翻倍、低于 0.5× 减半）。对比最终回报、稳定性。验收标准：两版都能收敛到 −4.686 附近；KL 版曲线更平滑但每步更贵（要多算一次 KL）。

## 十、术语与完成标准

**关键术语对照（“人们怎么说” vs “实际是什么”）：**

| 术语 | 通俗说法 | 实际含义 |
| --- | --- | --- |
| 重要性比值 | "r_t(θ)" | π_θ(a|s)/π_old(a|s)；对采样策略的偏离度 |
| 截断代理 | "PPO 的主戏法" | min(r·A, clip(r,1−ε,1+ε)·A)；有利侧平顶、有害侧照常 |
| 信任域 | "TRPO/PPO 的意图" | 限制每步更新的 KL，保证单调改进 |
| KL 惩罚 | "软信任域" | 变体：L−β·KL(π_θ‖π_old)，β 自适应 |
| 截断比例 | "clip 多久触发一次" | 诊断量，健康 0.1–0.3；出界即失谐 |
| 多 epoch 训练 | "数据复用" | 每批 rollout K 轮；方差换样本效率 |
| mostly on-policy | "名义在策略" | PPO 名义 on-policy，K>1 时数据已轻微离策略 |
| PPO-KL | "另一个 PPO" | KL 惩罚版；RLHF 里因 KL-to-reference 而复活 |

完成检查：

- 能手算 0.3 第一步四象限表（L=[1.20, 0.90, −1.30, −0.80]，截断位＝第 1、4 行）。
- 能解释 min 的方向性（有利侧装天花板、有害侧不装刹车）。
- 能默写 PPO 损失三项与三个标准系数（c_v=0.5、c_e=0.01、ε=0.2）。
- 能说出三诊断量的健康区间与超标动作。
- 能说清 K 轮复用与策略漂移的矛盾及 clip 如何裁决。

**延伸阅读**（课程页 Further Reading 的整理）：

- Schulman et al. (2017)《Proximal Policy Optimization Algorithms》——PPO 原论文。
- Schulman et al. (2015)《Trust Region Policy Optimization》——TRPO。
- Andrychowicz et al. (2021)《What Matters In On-Policy RL?》——每个 PPO 超参的消融。
- Ouyang et al. (2022)《InstructGPT》——PPO-in-RLHF 的配方（[第09课](<09：奖励建模与 RLHF.md>)）。
- OpenAI Spinning Up 的 PPO 页——干净的 PyTorch 教学。
- CleanRL 的单文件 PPO——论文常用的参考实现。
- Engstrom et al. (2020)《Implementation Matters in Deep Policy Gradients》——37 个代码级优化哪些承重、哪些是玄学。

## 十一、验证范围与来源许可

课程页抓取成功（2026-12-15，URL 见篇首来源行；另经课程站 `.md` 尾缀接口取全文核对）。课程页内嵌代码两段——采样快照、截断代理更新——逐字转录（仅加中文注释，未改逻辑）；`theta`/`w` 初始化、`state_features`、`onehot`、环境定义页面未给，第五节以（补充）代码补齐并显式标注。

本机复核（Windows · Python 3.12 · 纯标准库，2026-12-15）：四象限手算（ε=0.2、A=±1）——(r=1.5,A=+1)→L=1.20 截断；(r=0.9,A=+1)→L=0.90；(r=1.3,A=−1)→L=−1.30（min 取原始值、梯度活跃）；(r=0.5,A=−1)→L=−0.80 截断。PPO 收敛实验（线性 softmax actor＋线性 critic、GAE(0.95)、优势标准化、K=4、ε=0.2、γ=0.9、lr_a=0.05、lr_c=0.1、熵 0.01、seed=3）：贪心折扣回报回合 0 为 −9.982、回合 100 检查点 −4.686（最优）并保持至 1100 回合；训练末段（近 300 回合）平均 KL≈0.0065、截断比例≈0.021（课程参考区间 KL [0,0.02]、截断 0.1–0.3；本机小环境收敛后低于区间，如实记录）。另注：早期复核脚本曾以“比值是否出带”为截断判据打印标签，第 3 象限（A<0、r>1+ε）的正确读法是 min 取原始值、梯度活跃，本篇四象限表已按 min 取值修正。未使用 NumPy/PyTorch、未调用外部 API。标“课程参考”的数值均来自课程页原文。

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
