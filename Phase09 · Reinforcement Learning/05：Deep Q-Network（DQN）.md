# 05：Deep Q-Network（DQN）

> 本篇为中文自学笔记，内容完整覆盖课程页原文（问题、概念、五步 Build、失败模式、Use It、Ship It、练习、关键术语、延伸阅读），自成一体，无需返回英文页面。数值口径分三类：**课程参考**＝课程页给出的数字；**可手算预期**＝纸笔可复核的等式；**本机实测**＝在本机 Python 3.12 上真正跑过（记录在第十一节）。课程页代码逐字保留、仅加中文注释；自写的代码与解释标（补充）。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/09-reinforcement-learning/05-dqn) · [课程文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/09-reinforcement-learning/05-dqn/docs/en.md)。原题：Deep Q-Networks (DQN)。

## 零、初学者先读：把 Q 表换成神经网络，再加两个“稳定器”

> 2026-12-15 整理的教学补充。第04课的 Q 表每个格子存一个数；本课把这张表换成一个小网络。首次学习先读本节，再进正文。

### 0.1 先理解这一课在做什么

表格型 Q-learning 要为**每个** (s,a) 对单独存一个 Q 值。棋盘游戏约 10⁴³ 个状态（课程参考）；一帧 Atari 图像是 210×160×3＝100,800 个特征（课程参考）。表格型 RL 在几千个状态就死掉，遑论百亿。

解法事后看很显然：把 Q 表换成神经网络 Q(s,a;θ)。但“事后显然”花了几十年——朴素的函数近似＋Q-learning 会发散，原因是**死亡三要素**（deadly triad）：函数近似＋自举＋离策略学习，三者叠加没有任何收敛保证。Mnih 等（2013、2015）给出三个工程技巧让学习稳定下来：

1. **经验回放**（experience replay）打散转移之间的相关性；
2. **目标网络**（target network）冻结自举目标；
3. **奖励裁剪**（reward clipping）归一化梯度幅度。

DQN 在 Atari 上是第一次用单一架构、单一超参数组从原始像素解决几十个控制问题。此后所有“深度 RL”——DDQN、Rainbow、Dueling、Distributional、R2D2、Agent57——都叠在这个三件套地基上。

### 0.2 本课术语先翻成白话

- 函数近似（function approximation）＝用带参数 θ 的函数（这里是小网络）代替表格去表示 Q
- 死亡三要素（deadly triad）＝函数近似＋自举＋离策略；同时出现时训练可能发散
- 经验回放（experience replay）＝把转移存进环形缓冲、每次训练随机抽一小批，打破时间相关性
- 目标网络（target network）＝第二份网络 θ⁻，只 periodic 从 θ 整体复制，专门负责 Bellman 目标右侧
- 奖励裁剪（reward clipping）＝把奖励压到 {−1, 0, +1}，防止某个游戏的巨大奖励主导梯度
- 自举（bootstrapping）＝目标里用“当前估计”（第04课的 γ·max Q 项），三要素之一
- 双 Q（Double DQN）＝在线网络选动作、目标网络估值，修 max 的向上偏差
- 优先回放（PER）＝按 TD 误差大小加权采样回放缓冲
- warmup＝缓冲攒够一定量之前不开始训练

### 0.3 用小数字走一遍

**第一步：一个网络前向，把状态变成每个动作一个分数。** 网格状态 (2,1) 变成 16 维 one-hot 向量（第 2×4＋1＝9 位是 1，其余 0）——“状态”对网络只是一串数。用一个两状态的迷你版手算前向（输入 2 维、隐层 2 个、输出 2 个动作）：x=[1,0]，第一层权重 W1=[[0.5,−0.2],[0.3,0.4]]，偏置全 0 → 隐层输入 z=[0.5,0.3]，ReLU 后 h=[0.5,0.3]；第二层 W2=[[0.2,0.1],[−0.3,0.4]] → **Q(s,A)=[0.13,−0.03]**（可手算预期，本机逐位一致）。读法：**网络就是“状态进、每个动作一个分数出”的打分器**，DQN 的“表”被压进了权重里。

**第二步：TD 目标与一步更新。** 沿用第04课的一步目标，但两边都来自网络：设 r=−1、目标网络对下一状态的 max Q(s′)=0.4，则目标 **y=−1+0.9×0.4=−0.64**；若刚才选的动作是 a=0，TD 误差＝Q(s,a)−y=0.13−(−0.64)=**0.77**，平方损失 **0.5929**。一步 SGD（lr=0.1，只算输出层回传）后 Q(s,a=0) 从 0.13 挪到 **0.1038**，朝 −0.64 方向走了一小步（本机复核）。读法：**DQN 每步训练就是“让打分器对 (s,a) 的分数逼近 r＋γ·max Q(s′)”**——第04课的更新式原封不动，只是“查表”换成了“过网络”。

**第三步：整套在 4×4 上跑起来。** 本机实现（16 维 one-hot 输入、16→8→4 的 ReLU 网络、回放 2000、批 32、warmup 64、目标网络每 100 训练步同步、ε 从 1.0 每回合 ×0.995 衰减到 0.05、lr 0.01、γ=0.9）：回合 0 的贪心折扣回报 **−9.98**（随机网络的贪心卡在“撞墙”循环）；到回合 50 的检查点已达 **−4.686**（γ=0.9 的最优值，第02课口径），此后一直稳住。课程参考是“玩具环境约 500 回合近最优”——本机小环境上更快（one-hot 特征把问题变简单了），两者口径都记录在案。另有一条**本机踩坑**：第一版实现把“未选动作”的目标也写成 0，网络于是把所有 Q 都往 0 拉，贪心永远卡在 −9.98 不动；改成“目标向量保留未选动作的当前预测、只把选中项写成 TD 目标”后立刻学会。这个坑值得刻进肌肉记忆（第七节展开）。

以上是用于理解的算例，不是新增的训练或性能实测（第三步为教学验证的实测，配置与结果如实记录在第十一节）。

### 0.4 怎样连接到正文代码

按顺序读：第四节第 1 步 `ReplayBuffer`（“攒数据、随机抽”的环形缓冲）；第 2 步 `QNet`（手写单隐层 MLP：线性→ReLU→线性，第 1 步手算的完整版）；第 3 步 `train_step`（第 2 步手算的机器版：算 TD 误差、累积梯度、应用 SGD）；第 4 步外层循环（ε-贪心交互→存缓冲→抽样→训练→periodic 同步目标网络，0.3 第三步就是它跑出来的）；第 5 步对照实验。核心记忆点：**第04课的更新式不动，表换成网络，再加回放＋目标网络两个稳定器。** 注意课程页的 `train_step` 调用了 `zeros_like`、`accumulate_grads`、`apply_sgd` 三个页面未定义的辅助函数（完整版在仓库 `code/main.py`），第五节提供（补充）实现。

### 0.5 理解检查（含参考答案）

**问题1：** “死亡三要素”是哪三个？DQN 分别用什么对策？

**参考答案：** 函数近似（网络表示 Q）＋自举（目标用 γ·max Q）＋离策略（max 目标与行为策略解耦）。三者叠加时 Bellman 目标随参数抖动、数据强相关，理论上无收敛保证。DQN 用目标网络稳住自举目标、用经验回放打散数据相关性；这两招不“治好”三要素，只是让发散概率大幅下降。

**问题2：** 为什么需要目标网络？没有会怎样？

**参考答案：** 若 Bellman 目标两侧用同一份 θ，每更新一次 θ、目标就跟着变——“追自己的尾巴”，回归问题没有稳定靶子。目标网络 θ⁻ 冻结若干步、只出目标 y=r＋γ·max Q(s′;θ⁻)，让靶子在几千步内保持稳定。本机（补充）对照实验见第九节练习 2。

**问题3：** 经验回放解决了哪两件事？

**参考答案：** ① 打破时间相关性：连续帧几乎一样，逐个更新等于反复用同一样本；随机抽样让批内样本近似独立。② 提高数据效率：一次昂贵的交互可以多次被训练用到；罕见的奖励转移也能被反复学习。

**问题4：** 奖励裁剪为什么对 Atari 对、对别的任务可能错？

**参考答案：** Atari 的多数游戏只关心得分“正负”不关心幅度；压到 {−1,0,+1} 防止单个游戏的巨奖主导梯度、让一套超参跨游戏通用。但若任务本身奖励幅度有含义（赚 100 元 vs 赚 1 元），裁剪就抹掉了信息——此时应改为按量纲归一化。

**问题5：** 0.3 第三步的踩坑（未选动作目标设 0）错在哪？

**参考答案：** DQN 的损失只该对**选中的动作**生效。若把目标向量里未选动作的位置写成 0，等于强行命令网络“其他动作的 Q 也要逼近 0”，与它们本该有的负值（−1～−6）冲突，网络被拉向全 0、贪心策略退化成撞墙循环。正确做法：目标向量＝网络当前预测的副本、只把选中下标替换成 TD 目标（或等价地，只对选中下标回传梯度）。

**问题6：** Double DQN 修的是什么？怎么修？

**参考答案：** max 对带噪声的 Q 估计系统性向上偏（第04课 0.5 问题 4）。Double DQN 把“选”与“估”分开：在线网络选 argmax a′、目标网络给这个动作估值——r＋γ·Q(s′, argmax Q(s′;θ); θ⁻)。一行改动、稳定更好，生产默认开。

能讲清“三要素与两稳定器”“目标网络为什么冻结”“一步 TD 损失”后，进入正文。

（补充路线图）第06课换赛道：不再估价值、直接参数化策略；第08课 PPO 的 KL 约束是另一条稳定化路线；第09课 RLHF 的 PPO 把“奖励来自奖励模型”接进来。本课的回放＋目标网络在 SAC/TD3/offline RL 里反复出现。

---

## 一、这一课解决什么问题？

表格型 Q-learning 为每个 (s,a) 存一个数，状态一多就破产。换成神经网络 Q(s,a;θ) 的想法很直接，但朴素组合会踩“死亡三要素”发散。本课在玩具网格世界上从零搭一个 DQN：手写 MLP、手写回放、手写目标网络——**算法与 Atari 版本完全相同，只是规模**。学完你能在读任何深度 RL 论文时认出这三件套。

## 二、核心概念与推导

### 2.1 目标函数：一步 TD 损失

```text
L(θ) = E_{(s,a,r,s′) ~ D}[ ( r + γ·max_{a′} Q(s′, a′; θ⁻) − Q(s, a; θ) )² ]
```

θ＝在线网络，每步被梯度下降更新；θ⁻＝目标网络，每 ~10,000 步从 θ 整体复制一次（Atari 口径，课程参考）；D＝回放缓冲。和第04课 Q-learning 的更新式逐项对应：`max` 还在（离策略），只是“查表”变成“过网络”、目标右侧用的是冻结的 θ⁻。

### 2.2 三个技巧，按重要性排序

**经验回放。** 环形缓冲存 ~10⁶ 条转移（Atari 口径；原版 DQN 先攒 50,000 条再开始学习，课程参考；玩具环境 5,000 就够）。每次训练均匀随机抽一个 minibatch。作用三条：打破时间相关（连续帧几乎相同）、让昂贵交互被反复利用、让罕见奖励转移被多次学习。没有它，带神经网络的在策略 TD 在 Atari 上直接发散。

**目标网络。** 目标两侧同网络＝“追自己尾巴”。解法：第二份网络 θ⁻ 权重冻结，每 C 步复制 θ→θ⁻，让回归靶子一次稳定几千步。软更新 θ⁻←τθ+(1−τ)θ⁻（DDPG、SAC 用）是平滑版。

**奖励裁剪。** Atari 奖励幅度从 1 到 1000＋，裁到 {−1,0,+1} 防止单游戏主导梯度。奖励幅度有含义时不要用（改归一化）。

### 2.3 Double DQN 与 Rainbow 家族

Double DQN（Hasselt 2016）修最大化偏差：在线网选动作、目标网估值（0.5 问题 6）。一行替换、一致更好，**默认开**。Rainbow（2017）把已知的改进叠满：优先回放（按 TD 误差加权采样）、Dueling 架构（V 与优势分头）、噪声网络（学出来的探索）、n 步回报、分布型 Q（C51/QR-DQN）。每项加几个百分点、收益大致可加。

DQN 训练循环的图形版（Mermaid 版，支持渲染的查看器显示为图形与配色：蓝色块＝环境与数据、黄色块＝在线网络、绿色块＝目标网络；实线＝数据与更新流，虚线＝更新后的 θ 回到交互；图里一圈＝一次环境步＋一次训练步）：

```mermaid
flowchart TD
    subgraph DATA["环境与数据（replay 在此攒样本）"]
        S["状态 s"] --> ACT["ε-贪心选动作 a<br/>ε 从 1.0 衰减到 0.05"]
        ACT --> STEP["环境返回 r′ 与 s′"]
        STEP --> BUF["回放缓冲存 (s, a, r′, s′)<br/>容量 2000，满后滚动覆盖"]
    end
    subgraph ONLINE["在线网络 Q(·; θ)（每步都更新）"]
        LOSS["损失 (y − Q(s,a; θ))²<br/>batch 32 均匀随机抽样"]
        GRAD["梯度下降更新 θ"]
    end
    subgraph TARGET["目标网络 Q(·; θ⁻)（权重冻结）"]
        YT["自举目标 y = r′ ＋ γ·max Q(s′; θ⁻)"]
    end
    BUF -->|"采样 minibatch"| LOSS
    YT -->|"提供稳定靶子 y"| LOSS
    LOSS --> GRAD
    GRAD -->|"每 C 步整体复制 θ → θ⁻"| YT
    GRAD -.->|"更新后的 θ 继续用于 ε-贪心"| ACT
    classDef dataFill fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    classDef onFill fill:#fef7e0,stroke:#f9ab00,stroke-width:2px
    classDef tgFill fill:#e6f4ea,stroke:#34a853,stroke-width:2px
    class S,ACT,STEP,BUF dataFill
    class LOSS,GRAD onFill
    class YT tgFill
```

读图三句话：其一，蓝块转一圈是“攒数据”——状态、动作、奖励进缓冲，回放随机抽样把相关样本打散；其二，黄块每步都更新 θ、绿块权重冻结只出目标 y，“每 C 步复制”是从黄到绿的单向阀——没有这个阀，靶子跟着 θ 每步抖，就是“追自己尾巴”；其三，虚线是“更新后的 θ 回到交互”，黄绿两块的分工正是拆解死亡三要素的那两刀：回放拆“数据相关”、目标网络拆“自举抖动”。

## 三、操作前准备

本课代码是**标准库、无 NumPy** 的手写实现（单隐层 MLP＋微型网格世界，每个训练步微秒级），算法与 Atari 版一致。课程页内嵌四段代码（`ReplayBuffer`、`QNet`、`train_step`、外层循环伪码），其中 `train_step` 用到的 `zeros_like`、`accumulate_grads`、`apply_sgd` 页面未定义，第五节给（补充）实现。不需要 GPU、不需要下载数据。

## 四、Build It：五步代码与中文讲解

### 4.1 第 1 步：回放缓冲

课程页代码（逐字转录，仅加中文注释）：

~~~python
class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = []
        self.capacity = capacity
    def push(self, s, a, r, s_next, done):
        if len(self.buf) == self.capacity:
            self.buf.pop(0)
        self.buf.append((s, a, r, s_next, done))
    def sample(self, batch, rng):
        return rng.sample(self.buf, batch)
~~~

环形缓冲：满了就弹出最老的。`sample` 用 `rng.sample` 均匀抽样。Atari 容量 ~10⁶、先攒 50,000 再学；玩具环境 5,000 足够（课程参考；本机用 2,000 也稳）。

### 4.2 第 2 步：一个微型 Q 网络（手写 MLP）

课程页代码（逐字转录，仅加中文注释）：

~~~python
class QNet:
    def __init__(self, n_in, n_hidden, n_actions, rng):
        self.W1 = [[rng.gauss(0, 0.3) for _ in range(n_in)] for _ in range(n_hidden)]
        self.b1 = [0.0] * n_hidden
        self.W2 = [[rng.gauss(0, 0.3) for _ in range(n_hidden)] for _ in range(n_actions)]
        self.b2 = [0.0] * n_actions
    def forward(self, x):
        h = [max(0.0, sum(w * xi for w, xi in zip(row, x)) + b) for row, b in zip(self.W1, self.b1)]
        q = [sum(w * hi for w, hi in zip(row, h)) + b for row, b in zip(self.W2, self.b2)]
        return q, h
~~~

前向就是线性→ReLU→线性，整个网络到此为止。0.3 第一步的手算就是它的两维版本。

### 4.3 第 3 步：DQN 更新

课程页代码（逐字转录，仅加中文注释）：

~~~python
def train_step(online, target, batch, gamma, lr):
    grads = zeros_like(online)
    for s, a, r, s_next, done in batch:
        q, h = online.forward(s)
        if done:
            y = r
        else:
            q_next, _ = target.forward(s_next)
            y = r + gamma * max(q_next)
        td_error = q[a] - y
        accumulate_grads(grads, online, s, h, a, td_error)
    apply_sgd(online, grads, lr / len(batch))
~~~

形状就是第04课的 Q-learning，两处不同：①对可微的 Q(·;θ) 反向传播，而不是改表格里的一格；②目标用的是目标网络的 Q(·;θ⁻)。`zeros_like`（按网络形状建零梯度）、`accumulate_grads`（把单样本的梯度累进 grads）、`apply_sgd`（按学习率走一步）页面未给定义——它们就是普通的手写反向传播，第五节（补充）实现。**注意 `td_error = q[a] − y` 只对选中动作 a 生效**——0.3 第三步的踩坑正是违反了这一点。

### 4.4 第 4 步：外层循环

课程页伪码（逐字转录，仅加中文注释）：

~~~python
for episode in range(N):
    s = env.reset()
    while not done:
        a = epsilon_greedy(online, s, epsilon)
        s_next, r, done = env.step(s, a)
        buffer.push(s, a, r, s_next, done)
        if len(buffer) >= batch:
            train_step(online, target, buffer.sample(batch), gamma, lr)
        if steps % sync_every == 0:
            target = copy(online)
        s = s_next
~~~

每回合：ε-贪心交互、转移进缓冲、抽批训练、periodic 同步目标网络。在 16 维 one-hot 状态的玩具网格世界上约 500 回合学到近最优策略（课程参考）；本机 50 回合检查点即达最优（见 0.3 第三步与第十一节）。Atari 版本把它放大到 2 亿帧、特征提取器换成 CNN。

### 4.5 第 5 步：对照与消融

跑通基线后做两个消融（第九节练习 2、3）：去掉目标网络看训练抖动；加 Double DQN 看高估偏差。这两组对照能让你亲手“看见”两个稳定器的用处。

## 五、把代码运行起来：补充入口与检查

（补充）课程页代码缺 `zeros_like`/`accumulate_grads`/`apply_sgd` 与环境定义，下面给出完整可跑版并核对 0.3 数字（**自写代码，非课程页代码**）：

~~~python
# 本块中文说明：（补充）自写的完整 DQN 与入口，非课程页代码。
import random, math

GRID, TERMINAL = 4, (3, 3)
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
ALIST = list(ACTIONS)

def step(state, action):
    if state == TERMINAL:
        return state, 0.0, True
    dr, dc = ACTIONS[action]
    r = min(max(state[0] + dr, 0), GRID - 1)
    c = min(max(state[1] + dc, 0), GRID - 1)
    s2 = (r, c)
    return s2, -1.0, s2 == TERMINAL

def feat(s):
    v = [0.0] * 16
    v[s[0] * 4 + s[1]] = 1.0
    return v

class QNet:
    def __init__(self, n_in, n_hidden, n_actions, seed=0):
        rng = random.Random(seed)
        self.W1 = [[rng.uniform(-0.1, 0.1) for _ in range(n_in)] for _ in range(n_hidden)]
        self.b1 = [0.0] * n_hidden
        self.W2 = [[rng.uniform(-0.1, 0.1) for _ in range(n_hidden)] for _ in range(n_actions)]
        self.b2 = [0.0] * n_actions
    def forward(self, x):
        h = [max(0.0, sum(w * xi for w, xi in zip(row, x)) + b)
             for row, b in zip(self.W1, self.b1)]
        q = [sum(w * hi for w, hi in zip(row, h)) + b
             for row, b in zip(self.W2, self.b2)]
        return q, h

def sgd_step(net, x, a, td_error, lr):
    # accumulate_grads + apply_sgd 的合并版：只对选中动作 a 的输出回传梯度
    q, h = net.forward(x)
    d_out = [0.0] * len(q)
    d_out[a] = td_error            # 损失 = td_error²，对 q[a] 的梯度方向
    for j in range(len(net.W2)):
        for i in range(len(net.W2[j])):
            net.W2[j][i] -= lr * d_out[j] * h[i]
        net.b2[j] -= lr * d_out[j]
    d_h = [0.0] * len(h)
    for i in range(len(h)):
        if h[i] > 0:
            d_h[i] = sum(net.W2[j][i] * d_out[j] for j in range(len(net.W2)))
    for i in range(len(net.W1)):
        for k in range(len(net.W1[i])):
            net.W1[i][k] -= lr * d_h[i] * x[k]
        net.b1[i] -= lr * d_h[i]

def run_dqn(episodes=700, gamma=0.9, lr=0.01, seed=5):
    rng = random.Random(seed)
    online = QNet(16, 8, 4, seed=seed)
    target = QNet(16, 8, 4, seed=seed)
    for i in range(8):
        target.W1[i] = online.W1[i][:]; target.b1[i] = online.b1[i]
    for j in range(4):
        target.W2[j] = online.W2[j][:]; target.b2[j] = online.b2[j]
    buf, eps, sync_cnt = [], 1.0, 0
    for ep in range(episodes):
        s = (0, 0)
        for _ in range(50):
            if rng.random() < eps:
                a = rng.randrange(4)
            else:
                qv = online.forward(feat(s))[0]
                a = max(range(4), key=lambda i: qv[i])
            s2, r, done = step(s, ALIST[a])
            buf.append((feat(s), a, r, feat(s2), done))
            if len(buf) > 2000:
                buf.pop(0)
            if len(buf) >= 64:
                batch = rng.sample(buf, 32)
                for x, a_i, r_i, x2, d_i in batch:
                    if d_i:
                        y = r_i
                    else:
                        q2 = target.forward(x2)[0]
                        y = r_i + gamma * max(q2)
                    q_cur, _ = online.forward(x)
                    sgd_step(online, x, a_i, q_cur[a_i] - y, lr)
                sync_cnt += 1
                if sync_cnt >= 100:
                    for i in range(8):
                        target.W1[i] = online.W1[i][:]; target.b1[i] = online.b1[i]
                    for j in range(4):
                        target.W2[j] = online.W2[j][:]; target.b2[j] = online.b2[j]
                    sync_cnt = 0
            s = s2
            if done:
                break
        eps = max(0.05, eps * 0.995)
    return online

online = run_dqn()
# 贪心评估（折扣回报）
s, G, k = (0, 0), 0.0, 0
for _ in range(60):
    qv = online.forward(feat(s))[0]
    a = max(range(4), key=lambda i: qv[i])
    s2, r, done = step(s, ALIST[a])
    G += (0.9 ** k) * r; k += 1; s = s2
    if done:
        break
print(f"贪心折扣回报 {G:.3f}  # 期望 ≈ -4.686（γ=0.9 最优）")
~~~

检查方法：训练早期贪心回报应从 −10 附近（随机网络撞墙循环）爬到 −5 以内；训练全程不应出现“回报突然跳水到 −50”这类发散迹象。本机结果见第十一节。

## 六、Use It：2026 年 DQN 的角色

DQN 很少再是-state-of-the-art，但仍是参考的离策略算法（课程页口径）：

| 任务 | 2026 年的选择 | 为什么不用 DQN |
| --- | --- | --- |
| 离散动作 Atari 类 | Rainbow DQN / Muesli | 同框架、更多技巧 |
| 连续控制 | SAC / TD3 | DQN 没有策略网络 |
| 在策略/高吞吐 | PPO（[第08课](<08：PPO——近端策略优化.md>)） | 无回放、更易扩展 |
| 离线 RL | CQL / IQL / Decision Transformer | 保守 Q 目标、防自举爆炸 |
| 大离散动作空间（推荐） | 动作嵌入 DQN / IMPALA | 可用，工程细节为主 |
| LLM 的 RL | PPO / GRPO | 序列级而非步级，损失不同 |

但课程沉淀在三处一直传承：**回放与目标网络**出现在 SAC、TD3、DDPG、AlphaZero 自对弈缓冲、所有 offline RL；**奖励裁剪**化身 PPO 的优势归一化；**“打分器＋一步 TD”骨架**是半个行业的默认起点。

## 七、失败模式与工程注意

1. **死亡三要素**：函数近似＋离策略＋自举可发散。DQN 用目标网络＋回放缓解；**任何一个都不要拆**。
2. **探索不足**：ε 必须衰减，典型从 1.0 降到 0.01、衰减期约占训练前 10%（课程参考）。早期探索不够，Q 网络收敛进局部盆地。本机 4×4 用 ×0.995/回合衰减到 0.05 即可（补充配置）。
3. **高估**：max 对噪声向上偏，生产永远默认 Double DQN。
4. **奖励尺度**：裁剪或归一化，梯度幅度与奖励幅度成正比。
5. **回放冷启动**：缓冲没攒几千条之前别训练，二十来条样本上的早期梯度会过拟合（课程参考：先攒 50,000；玩具环境几十步即可）。
6. **目标同步频率**：太频繁≈没有目标网络；太稀疏≈靶子陈旧。Atari 用 10,000 步；经验法则“训练视野的约 1/100”（课程参考）。
7. **观测预处理**：Atari DQN 叠 4 帧让状态马尔可夫；任何含速度信息的环境都需要帧叠加或循环状态。
8. **（补充·本机踩坑）目标向量写错未选动作**：把未选动作的目标设 0（而不是保留当前预测），等于命令网络把所有 Q 拉向 0，训练完全不学、贪心卡死在撞墙循环（本机实测 −9.98 不动）。正确做法：只对选中动作回传梯度，或目标向量＝当前预测副本＋选中项替换。**这是本机复现时真实踩过并修正的坑。**

## 八、Ship It：本课可复用的中文检查模板

本课的产出物是一个技能文件（`outputs/skill-dqn-trainer.md`）：为离散动作任务产出 DQN 训练配置。中文学习版自查模板（直接保存在本篇，不另建文件）：

~~~markdown
给定离散动作环境（观测形状、动作数、水平长度、奖励尺度）：
1. 网络：MLP / CNN / Transformer，特征维度与深度。
2. 回放缓冲：容量、minibatch 大小、warmup 规模。
3. 目标网络：硬同步（每 C 步）或软更新（τ）。
4. 探索：ε 起点 / 终点 / 衰减日程。
5. 损失：Huber 还是 MSE、梯度裁剪值、奖励裁剪规则。
6. Double DQN：默认开，除非有明确理由关。
红线自查：没有目标网络 → 拒绝交付；没有回放缓冲 → 拒绝交付；ε 恒为 1 → 拒绝交付；
连续动作任务 → 改路由 SAC/TD3；奖励幅度超过逐步均值 10 倍 → 标记需要裁剪或归一化。
~~~

## 九、Exercises：练习与验收方法

1. **Easy**：跑通本课实现，画每回合回报曲线。多少回合后滑动均值超过 −10？验收标准：本机参考 50 回合检查点即达 −4.686（γ=0.9）。
2. **Medium**：去掉目标网络（Bellman 目标两侧都用在线网络）。观察训练不稳：回报是否振荡、发散？验收标准：能看到明显抖动或收敛变慢，并用自己的话解释“追尾巴”。
3. **Hard**：加 Double DQN（在线网选 argmax、目标网估值）。在奖励加噪声的网格世界上对比 1,000 回合后 Q(s₀, 最好动作) 与真实 V*(s₀) 的偏差。验收标准：普通 DQN 系统性高估、Double DQN 明显更接近。

## 十、术语与完成标准

**关键术语对照（“人们怎么说” vs “实际是什么”）：**

| 术语 | 通俗说法 | 实际含义 |
| --- | --- | --- |
| DQN | “深度 Q-learning” | Q-learning＋神经网络 Q＋回放缓冲＋目标网络 |
| 经验回放 | “打散的转移” | 环形缓冲、每步均匀抽样；让数据去相关 |
| 目标网络 | “冻结的自举” | 周期性复制的 Q，只用于 Bellman 目标；稳住训练 |
| 死亡三要素 | “RL 为什么发散” | 函数近似＋自举＋离策略＝无收敛保证 |
| Double DQN | “修高估” | 在线网选动作、目标网估值 |
| Dueling DQN | “V 与 A 分头” | 分解 Q=V＋A−mean(A)；输出同、梯度流更好 |
| Rainbow | “全家桶” | DDQN＋PER＋Dueling＋n 步＋噪声网络＋分布型 |
| PER | “优先回放” | 按 TD 误差幅度比例采样转移 |

完成检查：

- 能手算 0.3 的三步：one-hot 与 MLP 前向（[0.13,−0.03]）；TD 目标 −0.64、误差 0.77、损失 0.5929、一步更新 0.1038；本机收敛轨迹（−9.98 → −4.686）。
- 能说出死亡三要素与 DQN 的两刀（回放、目标网络）各拆哪一要素。
- 能解释 Double DQN 为什么修高估、怎么一行实现。
- 能复述“目标向量只改选中动作”的坑及其症状。
- 能说出三件套在 2026 年算法里的传承（SAC/TD3/offline RL 的回放、PPO 的归一化）。

**延伸阅读**（课程页 Further Reading 的整理）：

- Mnih et al. (2013)《Playing Atari with Deep Reinforcement Learning》——开启深度 RL 的 2013 NeurIPS workshop 论文。
- Mnih et al. (2015)《Human-level control through deep reinforcement learning》——Nature 论文，49 个游戏的 DQN。
- Hasselt, Guez & Silver (2016)《Deep RL with Double Q-learning》——DDQN。
- Wang et al. (2016)《Dueling Network Architectures》——Dueling DQN。
- Hessel et al. (2018)《Rainbow: Combining Improvements in Deep RL》——叠满技巧的一篇。
- Sutton & Barto (2018) 第 9 章——函数近似下的预测，死亡三要素的教科书处理。
- CleanRL 的 DQN 单文件实现——与本课从零版对照阅读。

## 十一、验证范围与来源许可

课程页抓取成功（2026-12-15，URL 见篇首来源行；另经课程站 `.md` 尾缀接口取全文核对）。课程页内嵌代码四段——`ReplayBuffer`、`QNet`、`train_step`、外层循环伪码——逐字转录（仅加中文注释，未改逻辑）；`zeros_like`、`accumulate_grads`、`apply_sgd`、`epsilon_greedy`、`copy` 及环境定义页面未给，第五节以（补充）代码补齐并显式标注。

本机复核（Windows · Python 3.12 · 纯标准库，2026-12-15）：手算例——两维 MLP 前向 h=[0.5,0.3]、Q=[0.13,−0.03]；TD 目标 −0.64、td_error 0.77、损失 0.5929、一步 SGD 后 Q(a=0)=0.1038。DQN 收敛实验（16→8→4 ReLU、回放 2000、batch 32、warmup 64、目标网络每 100 训练步同步、ε 1.0→0.05 每回合 ×0.995、lr 0.01、γ=0.9、seed=5）：回合 0 贪心折扣回报 −9.982（随机网络贪心撞墙循环），回合 50 检查点 −4.686 并此后稳定至回合 650；课程参考“约 500 回合近最优”为课程配置口径，本机小环境更快，两者均如实记录。踩坑记录：一版实现将未选动作目标设 0，训练不收敛（贪心回报恒 −9.982）；修正为“保留未选动作当前预测”后按上述配置收敛。未使用 NumPy/PyTorch、未调用外部 API。标“课程参考”的数值均来自课程页原文。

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
