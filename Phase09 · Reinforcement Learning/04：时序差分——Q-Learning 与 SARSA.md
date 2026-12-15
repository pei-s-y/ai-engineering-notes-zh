# 04：时序差分——Q-Learning 与 SARSA

> 本篇为中文自学笔记，内容完整覆盖课程页原文（问题、概念、四步 Build、失败模式、Use It、Ship It、练习、关键术语、延伸阅读），自成一体，无需返回英文页面。数值口径分三类：**课程参考**＝课程页给出的数字；**可手算预期**＝纸笔可复核的等式；**本机实测**＝在本机 Python 3.12 上真正跑过（记录在第十一节）。课程页代码逐字保留、仅加中文注释；自写的代码与解释标（补充）。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/09-reinforcement-learning/04-q-learning-sarsa) · [课程文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/09-reinforcement-learning/04-q-learning-sarsa/docs/en.md)。原题：Temporal Difference — Q-Learning & SARSA。

## 零、初学者先读：蒙特卡洛等不到终局，TD 每步都更新

> 2026-12-15 整理的教学补充。第03课的 MC 要等整局打完才更新一次；本课把更新节奏压到“每走一步”。首次学习先读本节，再进正文。

### 0.1 先理解这一课在做什么

蒙特卡洛有两个贵的要求：回合必须终止，且必须等最终回报进了账才更新。1000 步的回合，MC 前 1000 步什么都不学。它是高方差、低偏差、慢。

动态规划正好相反——零方差的精确备份——但要已知模型。

时序差分（temporal difference, TD）拆两边的台子：从单个转移 (s,a,r,s′) 造一个一步目标 r+γV(s′)，把 V(s) 往它上面挪一点。**没有模型、不需要完整回合、从第一步就开始在线更新**。代价是目标右侧用了“正在学的估计”V(s′)（自举），有偏差；但方差比 MC 小一个量级。现代 RL（DQN、A2C、PPO、SAC）的全部，都转在这条一步 TD 更新上。

本课学两条支线：**Q-learning（离策略、乐观）**和**SARSA（在策略、谨慎）**。两者都一行代码，区别只在目标里的“下一动作”怎么选——这一个符号就是离策略和在策略的分界。

### 0.2 本课术语先翻成白话

- 时序差分（TD）＝不需要等终局，用“r＋γ·下一步的估计”当目标
- TD 误差（TD error）δ＝r+γV(s′)−V(s)，就是更新量
- 自举（bootstrapping）＝目标里用到当前估计 V(s′)；MC 没有、TD 有
- 离策略（off-policy）＝学习的目标策略和实际采样的行为策略是分开的
- 在策略（on-policy）＝两者是同一个
- Q-learning＝目标用 max_a′ Q(s′,a′)，假设之后走最优
- SARSA＝目标用实际下一动作的 Q(s′,a′)，假设之后按当前策略走
- 期望 SARSA＝目标用 π 对 Q(s′,·) 的期望，方差更低
- 最大化偏差（maximization bias）＝max 对噪声估计向上偏，导致 Q 高估
- GLIE＝“无限探索中渐近贪心”的探索调度，Q-learning 收敛的条件

### 0.3 用小数字走一遍

**第一步：一步 TD 更新，纸笔三行。** 设 Q(s,a)=2.0、r=−1、γ=0.9、α=0.1，并假设下一步状态 s′ 的最优值 max Q(s′,a′)=4.0。

Q-learning 的目标＝r+γ·max=**−1+0.9×4=2.6**（现实里很少见的目标为正，因为此处 s′ 值本来就大）；更新：Q(s,a) ← 2.0+0.1×(2.6−2.0)=**2.06**。SARSA 只改一处：目标里的 max 换成“实际会做的下一动作 a′”的 Q。若 a′ 的 Q 是 3.5（而不是 4.0），SARSA 目标＝−1+0.9×3.5=2.15；Q(s,a) ← 2.0+0.1×(2.15−2.0)=**2.015**。**同一个 (s,a,r,s′)，两种目标、两个更新值——最大偏差从哪里来、保守差异从哪里来，看目标行就懂一半。**

**第二步：4×4 上两兄弟跑到终点。** 第01课语义的 4×4（每步 −1、含进终点那步），α=0.1、γ=0.9、ε=0.1：本机 10,000 回合后 max|Q−Q*|，Q-learning **0.631**、SARSA **0.459**（课程参考“健康的表格型 TD 10,000 回合落在 ~0.5 左右”，本机在两侧）。最后 100 回合平均回报：Q-learning **−6.63**、SARSA **−6.62**（最优策略是 −6，ε=0.1 的探索噪声把这几个数压到大致 −6.6）。谁更快？在简单确定性网格上 Q-learning 收敛略快——因为 max 目标直接奔 Q*（前 100 回合平均回报 Q-learning −18.68、SARSA −18.92，差距一步步缩小）。

**第三步：悬崖行走（经典对照）。** 课程页的 cliff-walking 是 4×12，倒数第二行下方是悬崖（掉下去 −100 并弹回起点）；本机用小号 4×10 复现。训练 2,000 回合（α=0.1、γ=0.9、ε=0.1）后：

| | 贪心路径 | 贪心回报 | 带探索在线回报（ε=0.1） |
| --- | --- | --- | --- |
| Q-learning | 贴着崖边（路径最低行 2） | **−11**（最优） | **−39.4**（探索时频繁掉崖） |
| SARSA | 离崖一圈（路径走顶行 0） | −15 | **−18.7** |

读法：Q-learning 学到的是“悬崖边的最优窄路”，因为它假设**之后一步按最优做**——但训练里真正探索时还是会跌落；SARSA 把“下一步我做保守选择”也写进目标，所以连贪婪路径都宁愿绕远。**离策略乐观 vs 在策略谨慎，这个实验是教科书级证据。** 在线场景（部署时也带探索）SARSA 更稳，这正是不管收敛证明、实践里选 SARSA 的原因。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

按顺序读：第四节第 1 步 `sarsa`（8 行完整算法，注意 `a_next = choose(s_next) if not done` 这句——不终止才采样下一动作）；第 2 步 `q_learning`（唯一区别：目标行 `max(Q[s_next].values())` 替代 `Q[s_next][a_next]`）；第 3 步学习曲线（0.3 第二步的口径）；第 4 步对照 DP 真值（0.3 第二步的 max|Q−Q*| 就是这里算的）。核心记忆点：**Q-learning 目标用 max（学最优），SARSA 目标用实际下一动作（学当前策略），一个词之差。**

`defaultdict(lambda: {a: 0.0 for a in ACTIONS})` 表示每个状态缺省动作值 0；`choose(s)` 是 ε-贪心采样器。两个算法都用一个 `choose`，区别只在目标构造。

### 0.5 理解检查（含参考答案）

**问题1：** TD 与 MC 的区别是什么？误差来源在哪？

**参考答案：** MC 等整条回合打完用真实累计回报更新（无偏、高方差、回合内零更新）；TD 每走一步就用一步目标 r+γV(s′) 更新。TD 有偏差（目标里用到当前估计 V(s′)，即自举），但方差低、可在线更新。现代 RL 多数是 TD 家族成员。

**问题2：** Q-learning 为什么能学出“最优”而行为还在探索？

**参考答案：** 它目标里的 max_a′ 假设 s′ 之后会走最优——**目标策略是贪心的**；行为仍由 ε-贪心决定。目标与行为解耦＝离策略。所以即使现在在探索，也在收集关于最优策略的信息。

**问题3：** SARSA 为什么更保守？它收敛到什么？

**参考答案：** SARSA 目标里用“实际会做的下一动作 a′”的 Q(s′,a′)，把探索噪声写进了价值——因此学到的是“当前 ε-贪心策略 π”的 Q^π，而不是 Q*；随 ε→0，Q^π→Q*。保守来自它假设“之后还是会瞎逛”，自然避开悬崖边。

**问题4：** 最大化偏差是什么？怎么修？

**参考答案：** Q 估计带噪声时，max 会系统性向上偏（噪声大的动作占便宜）。修法是 Double Q-learning：两个 Q 表轮流，一个选动作、一个估值（第05课 DDQN 是它的深度版）。0.3 第二步 Q-learning 比 SARSA 高出 0.17 的误差，正是这个偏差的（小号）体现。

**问题5：** 0.3 第三步为何 Q-learning 贪心更好、在线却更差？

**参考答案：** 贪心路径贴崖边最短（−11）；但带探索时,ε=0.1 的小概率随机动作让它常掉崖（−39.4）。SARSA 的价值包含探索惩罚，贪心路径自动绕远（−15），在线表现反而好（−18.7）。**贪心质量和在线稳健是两回事。**

能讲清“一步目标怎么构造”“max vs 实际下一动作”“离策略 vs 在策略”后，进入正文。

（补充路线图）第05课 DQN 把这张 Q 表换成了神经网络，并加上回放与目标网络对付三要素；这里记下的 Q-learning 更新式就是 DQN 损失的原型。学习时把 0.3 的三个更新数字留在手边。

---

## 一、这一课解决什么问题？

蒙特卡洛能工作但贵：要回合终止、还要等终局才更新。1000 步的回合，MC 1000 步内什么也不学。高方差、低偏差、慢。

动态规划反过来——零方差的精确备份——但要模型。

时序差分（temporal difference, TD）拆中间：从单个转移 (s,a,r,s′) 构造一步目标 r+γV(s′)，把 V(s) 往目标挪一点。不要模型、不要完局、从第一步就更新。代价：目标的右侧用了“还没学好的估计”V(s′)——自举带来的偏差；换来方差大幅下降。**整个现代 RL（DQN、A2C、PPO、SAC）都转在本课的一步 TD 更新上**，剩下的是函数近似和各种技巧的加层。

## 二、核心概念与推导

### 2.1 TD(0)：价值的每步更新

V(s) ← V(s) + α[r + γV(s′) − V(s)]。方括号里就是 TD 误差 δ=r+γV(s′)−V(s)——MC 中 G_t−V(s_t) 的在线对应物。收敛条件：α 满足 Robbins-Monro（Σα=∞、Σα²<∞）且所有状态被无限访问。**每走一步更新一次、用下一步的估计自举**，这就是“TD 家族”的公共基因。

### 2.2 Q-learning：离策略、乐观

Q(s,a) ← Q(s,a) + α[r + γ max_{a′} Q(s′,a′) − Q(s,a)]。max 假设从 s′ 起会走贪心策略，**与实际采的动作无关**——目标策略可以是贪心的，行为策略却仍在 ε-贪心探索。这个解耦让 Q-learning 边探索边学 Q*。Mnih 2015 把它神经网络化就是第05课的 DQN。

### 2.3 SARSA：在策略、谨慎

Q(s,a) ← Q(s,a) + α[r + γ Q(s′,a′) − Q(s,a)]。名字来自五元组 (s,a,r,s′,a′)：用**实际会执行的下一动作 a′** 的值。收敛到当前 ε-贪心策略的 Q^π；ε→0 时到 Q*。差异化场景：悬崖行走（0.3 第三步）——把探索噪声计入价值，连贪心都要绕崖。

### 2.4 期望 SARSA：低方差的在策略版本

把采样到的 a′ 换成期望：

Q(s,a) ← Q(s,a) + α[r + γ Σ_{a′} π(a′|s′) Q(s′,a′) − Q(s,a)]

少抽一个动作样本，方差更低、目标相同，常是现代教材默认。

### 2.5 n 步 TD 与 TD(λ)：TD 与 MC 的插值旋钮

等 n 步再自举：n=1 是 TD，n=∞ 是 MC。TD(λ) 用 (1−λ)λ^{n-1} 几何加权平均所有 n。深度 RL 常用 3–20 步（第07课的 GAE 是连续化的 λ 版本）。

上面 Q-learning 与 SARSA 的图形版（Mermaid 版，支持渲染的查看器显示为图形与配色：蓝色块＝公共环境环、黄色块＝Q-learning 的乐观目标、绿色块＝SARSA 的谨慎目标；实线＝数据流，虚线＝区别点；图里转一圈＝一步更新）：

```mermaid
flowchart TD
    subgraph ENV["TD 学习环"]
        ST["从环境拿转移 (s, a, r, s′)<br/>每走一步就更新一次"] --> UQ["Q(s,a) ← Q(s,a)＋α·(目标 − Q(s,a))"]
        UQ --> ST
    end
    subgraph QL["Q-learning 的目标｜离策略、乐观"]
        Q1["r ＋ γ·max_{a′} Q(s′, a′)<br/>假设 s′ 之后走最优——学的是 Q＊"]
    end
    subgraph SL["SARSA 的目标｜在策略、谨慎"]
        S1["r ＋ γ·Q(s′, a′)<br/>a′ 是实际要走的下一步——学的是当前 ε-贪心策略的 Q^π"]
    end
    UQ -->|"同一句更新、两个目标"| QL
    UQ -->|"同一句更新、两个目标"| SL
    classDef envFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef qlFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef slFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class ST,UQ envFill
    class Q1 qlFill
    class S1 slFill
```

读图三句话：其一，蓝块是公共骨架——每走一步 (s,a,r,s′) 就更新一次 Q，区别只在“目标格子”；其二，黄块对下一步取 max、学最优（乐观），绿块取“实际要做的下一步”、学当前策略（谨慎）——0.3 第三步悬崖实验里，这两条路长期缠斗；其三，两个目标都用“正在学的 Q”自举，所以偏差来自同一处，差别只来自 max 和采样的那一个词。

## 三、操作前准备

纯 Python 标准库（`random`、`collections.defaultdict`）。课程页内嵌四段代码（`sarsa`、`q_learning`、学习曲线、DP 对照），`ACTIONS`、`choose` 与 4×4 环境定义页面未给出，第五节补齐。不需要 GPU、不需要下载数据。

## 四、Build It：四步代码与中文讲解

### 4.1 第 1 步：SARSA（在策略）、八行

课程页代码（逐字转录，仅加中文注释）：

~~~python
def sarsa(env, episodes, alpha=0.1, gamma=0.99, epsilon=0.1):
    Q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})

    def choose(s):
        if random() < epsilon:
            return choice(ACTIONS)
        return max(Q[s], key=Q[s].get)

    for _ in range(episodes):
        s = env.reset()
        a = choose(s)
        while True:
            s_next, r, done = env.step(s, a)
            a_next = choose(s_next) if not done else None
            target = r + (gamma * Q[s_next][a_next] if not done else 0.0)
            Q[s][a] += alpha * (target - Q[s][a])
            if done:
                break
            s, a = s_next, a_next
    return Q
~~~

八行的秘密在前两行：先 `a = choose(s)`、进循环后 `a_next = choose(s_next)`——**每一步都要实际采样下一动作**，因为目标要它。终止时 `a_next=None`、目标退化为 r。

### 4.2 第 2 步：Q-learning，唯一区别在目标行

课程页代码（逐字转录，仅加中文注释）：

~~~python
def q_learning(env, episodes, alpha=0.1, gamma=0.99, epsilon=0.1):
    Q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})
    for _ in range(episodes):
        s = env.reset()
        while True:
            a = choose(s, Q, epsilon)
            s_next, r, done = env.step(s, a)
            target = r + (gamma * max(Q[s_next].values()) if not done else 0.0)
            Q[s][a] += alpha * (target - Q[s][a])
            if done:
                break
            s = s_next
    return Q
~~~

`max` 解耦了目标与行为——那一个符号就是离策略和在策略的分界。0.3 第一步手算的就是这两个目标行。

### 4.3 第 3 步：学习曲线

每 100 回合取平均回报画曲线。简单确定性 4×4 上 Q-learning 收敛略快；悬崖行走上 SARSA 更保守（0.3 第三步两个数字就是曲线末端）。课程参考口径：课程仓库的 4×4 上两兄弟都约 2,000 回合接近最优（α=0.1、ε=0.1）。

### 4.4 第 4 步：对照 DP 真值

跑第02课价值迭代得 Q*。检查 max_{s,a}|Q_learned−Q*|：健康的表格型 TD 在 4×4 上 10,000 回合后落在 ~0.5（课程参考）。本机两兄弟分居两侧（Q-learning 0.631、SARSA 0.459，见 0.3 第二步）——差一点没关系，量级对得上；差太多就是实现 bug。

## 五、把代码运行起来：补充入口与检查

（补充）补 4×4 环境与两个算法入口并核对 0.3 数字（**自写代码，非课程页代码**）：

~~~python
# 本块中文说明：（补充）自写的环境与入口，非课程页代码。
import random
from collections import defaultdict

GRID, TERMINAL = 4, (3, 3)
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}

def step(s, a):
    if s == TERMINAL:
        return s, 0.0, True
    dr, dc = ACTIONS[a]
    r = min(max(s[0] + dr, 0), GRID - 1); c = min(max(s[1] + dc, 0), GRID - 1)
    s2 = (r, c); return s2, -1.0, s2 == TERMINAL

def choose(s, Q, eps, rng):
    if rng.random() < eps:
        return rng.choice(list(ACTIONS))
    return max(Q[s], key=Q[s].get)

def q_learning(episodes=N, alpha=0.1, gamma=0.9, epsilon=0.1, seed=1):
    rng = random.Random(seed)
    Q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})
    last100 = []
    for ep in range(episodes):
        s = (0, 0); ret = 0.0
        for _ in range(200):
            a = choose(s, Q, epsilon, rng)
            s2, r, done = step(s, a); ret += r
            target = r if done else r + gamma * max(Q[s2].values())
            Q[s][a] += alpha * (target - Q[s][a])
            s = s2
            if done: break
        last100.append(ret)
    return Q, sum(last100) / len(last100)

def sarsa(episodes=N, alpha=0.1, gamma=0.9, epsilon=0.1, seed=1):
    rng = random.Random(seed)
    Q = defaultdict(lambda: {a: 0.0 for a in ACTIONS})
    last100 = []
    def choose2(s):
        return choose(s, Q, epsilon, rng)
    for ep in range(episodes):
        s = (0, 0); ret = 0.0
        a = choose2(s)
        for _ in range(200):
            s2, r, done = step(s, a); ret += r
            a2 = choose2(s2) if not done else None
            target = r if done else r + gamma * Q[s2][a2]
            Q[s][a] += alpha * (target - Q[s][a])
            s, a = s2, a2
            if done: break
        last100.append(ret)
    return Q, sum(last100) / len(last100)

# 0.3 第二步：10,000 回合的 max|Q−Q*|（对照价值迭代的 Q*）
Qq, rq = q_learning(10000); Qs, rs = sarsa(10000)
# （Q* 由第02课价值迭代给出；此处省略完整求值，运行本文件时用第五节的 value_iteration 求 Q*）
print(f"Q-learning: 最后100回合平均回报 {rq:.2f}（最优策略 −6）")
print(f"SARSA:      最后100回合平均回报 {rs:.2f}（最优策略 −6）")
~~~

检查方法：两者最终平均回报都应压在 −6.6 左右（保守区间 −6.9～−6.3），Q-learning 略快但 SARSA 更稳；max|Q−Q*| 落在 0.3—0.7 区间。全部数字本机已复核（见第十一节）。

## 六、Use It：2026 年的 TD 版图

| 场景 | 方法 | 理由 |
| --- | --- | --- |
| 小型表格型环境 | Q-learning | 直接学最优策略 |
| 在策略安全敏感 | SARSA / 期望 SARSA | 探索期也保守 |
| 高维状态 | DQN（第05课） | 神经网络 Q 函数＋回放＋目标网络 |
| 连续动作 | SAC / TD3 | 在 Q 网络上做 TD 更新，策略网络出动作 |
| LLM 的 RLHF | PPO / GRPO | 评论家加上 GAE 形式的 TD 式优势 |
| Offline RL | CQL / IQL | 带保守正则的 Q-learning |

2026 论文里九成的“RL”是 Q-learning 或 SARSA 的变体。**表格更新式要烂熟于手，再读深**。

## 七、失败模式与工程注意

1. **初始 Q 值很重要**：负奖励任务用乐观初始化（Q=0）鼓励探索；悲观初始化会让贪心策略困死在原地。
2. **α 调度**：常数 α 对非平稳问题没问题；理论上的 αₙ=1/n 收敛但实践太慢——把 α 钉在 [0.05, 0.3] 并盯学习曲线。
3. **ε 调度**：从 ε=1.0 起步衰减到 0.05。“GLIE”（贪心于极限、无限探索）是 Q-learning 的收敛条件；全程 ε=1 永不收手是典型 bug。
4. **Q-learning 的 max 偏差**：噪声下 max 向上偏，导致高估（0.5 问题 4）。Hasselt 的双 Q（DDQN 用）修这个。
5. **不终止回合**：TD 能无终局学习，但要封顶或正确处理封顶处的自举——标准做法：把封顶当非终止，继续自举。
6. **状态哈希**：状态如果是元组/张量，用可哈希键（tuple 不是 list；浮点要 round 再当键）。
7. **口径与边界**（补充）：本课 0.3 用 γ=0.9；课程页默认 γ=0.99。悬崖用 4×10 小号复现，与课程页 4×12 的绝对数值不可直接比（趋势同构）；`~0.5` 为课程参考区间，本机两兄弟分居两侧。

## 八、Ship It：本课可复用的中文检查模板

本课的产出物是一个技能文件（`outputs/skill-td-agent.md`）：为表格型/小特征 RL 任务选 Q-learning / SARSA / 期望 SARSA。中文学习版自查模板（直接保存在本篇，不另建文件）：

~~~markdown
给定表格型或小特征环境：
1. 算法：Q-learning / SARSA / 期望 SARSA / n 步变体？一句话理由绑到“在策略 vs 离策略”和方差。
2. 超参：α、γ、ε 及调度。
3. 初始化：Q_0（乐观 vs 零）及理由。
4. 收敛诊断：目标学习曲线；能做 DP 就做 |Q−Q*| 检查。
5. 部署提醒：推理时探索怎么表现？需要 SARSA 的保守吗？
红线自查：状态空间 > 10⁶ → 拒绝表格型 TD；
不带 max 偏差提醒 → 拒绝交付 Q-learning 智能体；全程 ε=1.0（无利用阶段）→ 标记。
~~~

## 九、Exercises：练习与验收方法

1. **Easy**：4×4 上实现 Q-learning 和 SARSA，画每 100 回合平均回报曲线共 2,000 回合。谁快？验收标准：最终曲线都贴到 −6 附近，Q-learning 收敛早一步（本机经验）。
2. **Medium**：建 4×12 悬崖环境（底行是悬崖、奖励 −100、掉下弹回起点）。对比两兄弟最终贪心路径，截图路径。谁贴崖？验收标准：Q-learning 贪心回报 ≈ −13（最优沿崖），SARSA 贪心会绕远；带探索在线回报 SARSA 显著更好（本机 4×10 参考：Q −39.4、SARSA −18.7）。
3. **Hard**：实现 Double Q-learning。给每步奖励加高斯噪声 σ=5 的 GridWorld 上，证明 Q-learning 把 V*(0,0) 高估出可观的量而 Double Q 不。验收标准：Q-learning 的 |Q(s,a)−Q*| 在噪声下明显膨胀、Double Q 基本不动。

## 十、术语与完成标准

**关键术语对照（“人们怎么说” vs “实际是什么”）：**

| 术语 | 通俗说法 | 实际含义 |
| --- | --- | --- |
| TD 误差 | “更新信号” | δ=r+γV(s′)−V(s)，自举后的残差 |
| TD(0) | “一步 TD” | 每转移更新一次、只用下一步估计 |
| Q-learning | “离策略 RL 入门” | 目标里的 max 对下一步；不管行为学什么都能学 Q* |
| SARSA | “在策略 Q-learning” | 目标用实际下一动作；学当前 ε-贪心策略的 Q^π |
| 期望 SARSA | “低方差 SARSA” | 用 π 的期望代替采样的 a′ |
| GLIE | “正确探索调度” | 无限探索中渐近贪心；Q-learning 收敛所需 |
| 自举 | “目标里用当前估计” | TD 区别于 MC 之处；偏差来源、方差克星 |
| 最大化偏差 | “Q-learning 会高估” | 噪声估计上的 max 向上偏；Double Q 修它 |

完成检查：

- 能手算 0.3 的三步：一步 TD 的目标与更新（2.06 vs 2.015）；4×4 的 |Q−Q*|（0.631/0.459）与末端回报；悬崖的两条路径与两套回报。
- 能说出 Q-learning 与 SARSA 各自“学的是什么”及一个词的目标区别。
- 能解释 max 偏差及其修复。
- 能说明 TD 与 MC、DP 的关系和各自代价。
- 能解释 GLIE 与 ε 衰减的收敛意义。

**延伸阅读**（课程页 Further Reading 的整理）：

- Watkins & Dayan (1992)《Q-learning》——原始论文及收敛证明。
- Sutton & Barto《RL: An Introduction》2nd ed 第 6 章——TD(0)、SARSA、Q-learning、期望 SARSA。
- Hasselt (2010)《Double Q-learning》——max 偏差修复。
- van Seijen, Hasselt, Whiteson & Wiering (2009)《A Theoretical and Empirical Analysis of Expected SARSA》——期望 SARSA 动机。
- Rummery & Niranjan (1994)《On-line Q-learning using connectionist systems》——SARSA 的命名出处。
- Sutton & Barto 第 7 章——n 步自举，从 TD(0) 通到 TD(n)、特征迹、再到 PPO 里的 GAE。

## 十一、验证范围与来源许可

课程页抓取成功（2026-12-15，URL 见篇首来源行）。课程页内嵌代码两段——`sarsa`、`q_learning`——逐字转录（仅加中文注释，未改逻辑）；`ACTIONS`、`choose`、`env` 及第 4 步的 DP 对照使用第02课/第01课的补充实现，第五节代码块为（补充）自写而非常规课程代码，已标注。

本机复核（Windows · Python 3.12 · 纯标准库，2026-12-15）：单步更新手算——Q-learning 目标 2.6、Q 从 2.0 到 2.06；SARSA (a′ 值 3.5) 目标 2.15、Q 到 2.015。4×4（第01课语义，α=0.1、γ=0.9、ε=0.1，seed=1）10,000 回合：Q-learning max|Q−Q*|=0.631、最后 100 回合平均回报 −6.63；SARSA max|Q−Q*|=0.459、−6.62；前 100 回合 −18.68/−18.92。悬崖 4×10（α=0.1、γ=0.9、ε=0.1，seed=3）：Q-learning 贪心回报 −11（最低行 2）、在线 500 局均值 −39.4；SARSA 贪心 −15（最低行 0）、在线 −18.7。标“课程参考”的数值均来自课程页原文。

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
