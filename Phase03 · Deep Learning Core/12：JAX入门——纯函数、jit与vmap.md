# 12：JAX入门——纯函数、jit与vmap

> 本篇按原课结构整理为中文自学笔记。必要代码直接嵌入正文；不创建脚本附件。标为“原课参考”的数值不是本机实测。

来源：[课程](https://aiengineeringfromscratch.com/lesson?path=phases/03-deep-learning-core/12-intro-to-jax) · [原课文档](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/03-deep-learning-core/12-intro-to-jax/docs/en.md)。原题：Introduction to JAX。原文一句话导语：“PyTorch 就地修改张量。TensorFlow 构建计算图。JAX 编译纯函数。最后这一条会改变你对深度学习的思考方式。”原文元信息：类型 Build；语言 Python；前置第三阶段第 01–10 课、基础 NumPy；时长约 90 分钟。

## 零、初学者先读：把“状态”从代码里赶出去

> 2026-11-06 整理的教学补充。首次学习先读本节，再进入后面的公式、原课代码与纠错。[第11课](<11：PyTorch入门——nn.Module与autograd.md>)的 PyTorch 把参数藏在对象里；本课的 JAX 要求参数在函数之间明着传递，这是通往大规模训练与[第13课](<13：调试神经网络——没有报错的排错法.md>)之前最后一块地基。

### 0.1 先理解这一课在做什么

PyTorch 的写法是“面向对象”：模型是个有状态的对象，参数住在 `model` 里，`loss.backward()` 把梯度写到 `.grad` 上，`optimizer.step()` 原地改参数。JAX 的写法是“函数式”：模型只是一个普通函数 `f(params, x)`，参数是外面传进来的一个嵌套字典（pytree），求梯度、更新参数全部靠“函数变换”完成——`jax.grad` 把函数变成它的导函数，`jax.vmap` 把单样本函数变成批处理函数。为什么非要这样折腾？因为**编译器只信纯函数**：输入相同输出必相同、不偷偷改外部状态的函数，才能被放心地优化成机器码。这节课就是学会用“变换”的视角写代码，然后看它在 MNIST 上跑起来。

### 0.2 本课术语先翻成白话

- 纯函数（pure function）=输出只取决于输入，不改外部状态、不偷偷用全局随机数
- 即时编译（jit）=第一次调用时记录函数在做什么，编译成机器码，之后调用不再过 Python
- XLA（Accelerated Linear Algebra）=Google 的编译器，把记录下的计算融合、去冗余、生成 GPU/TPU 代码
- 追踪（tracing）=jit 首次调用时用“抽象值”跑一遍函数来记账，此时真正的计算还没发生
- 函数式自动微分=对函数求导：`jax.grad(f)` 返回一个新函数 g，g(x) 就是 f 在 x 处的导数
- vmap=自动向量化：写好“处理一个样本”的函数，vmap 给你“处理一批样本”的版本
- pmap=自动并行：把函数复制到多台 GPU/TPU 上，各自吃一块数据
- pytree（树结构）=列表、元组、字典嵌套数组的统称；你的模型参数就是一棵 pytree
- `jax.tree.map`=对树的每个叶子套用同一函数，比如“所有参数减去学习率乘梯度”
- 不可变（immutable）=JAX 数组不能原地改，`a[0]=5` 不存在，只有“返回新数组”的写法
- PRNG key=显式传递的随机数“钥匙”，JAX 没有全局随机状态
- Optax=JAX 的优化器库，把裁剪、Adam 等做成可串联的变换
- Flax / Equinox=JAX 之上的神经网络库（分别来自 Google 与 Patrick Kidger）
- `jax.lax.cond / scan`=编译器友好的 if/else 和 for 循环替代品
- 雅可比矩阵（Jacobian）/ 黑塞矩阵（Hessian）=（补充）雅可比是向量值函数所有一阶偏导数组成的矩阵；黑塞是标量函数所有二阶偏导数组成的方阵

### 0.3 用小数字走一遍

**算例一：原地改 vs 返回新数组（任务建议的对比例）。** 有数组 a=[1, 2, 3]。
- PyTorch 写法：`a[0] = 9` 之后，a 本身变成 [9, 2, 3]——同一个对象被改写了。
- JAX 写法：`b = a.at[0].set(9)` 得到新数组 b=[9, 2, 3]，而 a 依然是 [1, 2, 3]。
关键差别不在结果（两个 [9,2,3] 长得一样），而在“旧值还在不在”：纯函数的世界里旧参数永远不被销毁，所以优化器更新写成 `new_params = update(old_params, grads)`——想回退、想对比、想复制实验，旧状态随手可用。

**算例二：函数式求导。** f(x)=x²，则 `df = jax.grad(f)`，df(3.0)=6（导数 2x 在 x=3）。再套一层 `d2f = jax.grad(jax.grad(f))`，d2f(3.0)=2（二阶导恒为 2）。与[第11课](<11：PyTorch入门——nn.Module与autograd.md>) 0.3 的 tape 算例对照：那边是“对张量记账”，这边是“对函数变换”，算出的导数值一模一样。

**算例三：vmap 的手算。** 定义单样本函数 `predict(params, x) = w·x + b`，取 w=2、b=1，一批输入 x=[1, 2, 3]。`jax.vmap(predict, in_axes=(None, 0))` 的意思是“params 不批处理（None），x 沿第 0 维批处理”：对每个样本算 2x+1，得 [3, 5, 7]——正好是[第02课](<../Phase02 · ML Fundamentals/02：线性回归——最小二乘、梯度下降与正规方程.md>)那条直线 y=2x+1 上的三个点，没有写一个 for 循环。

**算例四：pytree 更新。** 参数树 `params = {'w': 2.0}`，梯度树 `grads = {'w': 4.0}`，学习率 0.1。则 `jax.tree.map(lambda p, g: p - 0.1 * g, params, grads)` 得 `{'w': 1.6}`——tree.map 就是“对每片叶子做同一件事”，这就是没有 optimizer.step() 时的参数更新。

以上是用于理解的算例，不是新增的训练或性能实测。

### 0.4 怎样连接到正文代码

先读第二节概念，顺序是：jax.numpy（长得像 NumPy）→ jax.grad（函数求导）→ jit（为什么慢第一次快后面）→ vmap（单样本函数升批）→ pmap（多设备）→ pytree（参数的家）→ 何时选 JAX。第四节 Build It 用 JAX+Optax 训练与第11课同结构的 MNIST MLP，五个步骤对照着读能看见“每个概念落在哪一行”。第六节是 Flax/Equinox/Optax 的生产用法。全课只有一个核心转变要内化：**状态从对象里搬到参数里，动作从方法变成函数**。

### 0.5 理解检查（含参考答案）

**问题1：** 为什么 jit 要求纯函数？不纯会怎样？

**参考答案：** 编译器要在“第一次追踪”时就把整段计算确定下来并长期复用。如果函数里改了外部变量或偷偷用全局随机数，编译后的版本每次运行结果就该不同，但编译版只会复用追踪时记下的那条路径——结果与真实意图悄悄脱节。纯函数保证“同样的输入永远同样的输出”，编译版才可信。

**问题2：** `in_axes=(None, 0)` 里 None 和 0 各是什么意思？

**参考答案：** None 表示这个参数不参与批处理（params 对每个样本是同一份，共享）；0 表示沿该参数的第 0 维（批维度）切开来逐样本应用函数。所以 predict(params, x) 从“吃一个 x”变成“吃一摞 x”。

**问题3：** JAX 里为什么没有 `optimizer.zero_grad()`、`.backward()`、`.step()` 这三件套？

**参考答案：** 因为梯度不挂在张量上（没有 .grad 字段，`jax.grad` 直接返回梯度值），参数也不是优化器内部的状态（更新就是 `optax.apply_updates(params, updates)` 得到新参数树）。整个训练步是一个纯函数：参数和梯度状态进去，新参数出来。

**问题4：** 同样的 MNIST MLP，JAX 训练循环和 PyTorch 训练循环最大的外在差别是什么？

**参考答案：** PyTorch 每批五步（zero_grad→前向→损失→backward→step），状态散在 model/optimizer 里；JAX 把这些合并成一次 `train_step(params, opt_state, x, y)` 调用，状态全部显式出现在参数表里，函数返回更新后的 (params, opt_state, loss)。

能答上来后进入正文。

---

## 一、这一课解决什么问题？

原文 The Problem 一节逐句翻译：

你已经知道怎么用 PyTorch 搭神经网络了。你定义一个 `nn.Module`，调用 `.backward()`，让优化器走一步。这套做法管用，几百万人都在用。

但 PyTorch 的基因里写死了一个约束：它在 Python 里逐条、即时（eagerly）追踪操作。每一次 `tensor + tensor` 都是一次独立的内核启动（kernel launch）。每一步训练都会重新解释同一段 Python 代码。在常规规模下这完全没问题，直到你需要在 2,048 块 TPU 上训练一个 5400 亿参数的模型——到那时，这笔开销会要你的命。

Google DeepMind 在 JAX 上训练 Gemini。Anthropic 在 JAX 上训练了 Claude。这些可不是小打小闹——它们是地球上规模最大的神经网络训练任务。它们选择 JAX，是因为 JAX 把你的训练循环当成**一个可编译的程序**，而不是一串 Python 调用。

JAX 就是带上三个超能力的 NumPy：自动微分、经 XLA 的 JIT 编译、以及自动向量化。你写一个处理单个样本的函数，JAX 就还给你一个能处理整批数据、能算梯度、能编译成机器码、还能跨多台设备运行的函数——而且完全不用改原来的函数。

（补充，既有概括保留）

你会 PyTorch 了，为什么还要学 JAX？因为 PyTorch 的基因里有一个约束：它逐条、即时地解释 Python 操作，每次 `tensor + tensor` 都是一次独立的核启动，每一步训练都重新解释同一份 Python 代码。单卡训练无所谓，但当你要在 2048 块 TPU 上训练 5400 亿参数的模型，Python 的开销就是致命的（原课陈述）。原课举的例子：Google DeepMind 用 JAX 训练 Gemini，Anthropic 用 JAX 训练 Claude——它们把训练循环当成**一个可编译的程序**，而不是一串 Python 调用（原课陈述）。JAX 的口号可以记成：NumPy 加三个超能力——自动微分、XLA 编译、自动向量化。你只写“处理一个样本的函数”，求导、批处理、编译、多机并行全部由变换自动给你。

原课学习目标（Learning Objectives）的翻译：

- 使用 JAX 的函数式 API（`jax.numpy`、`jax.grad`、`jax.jit`、`jax.vmap`）编写纯函数风格的神经网络代码。
- 解释 PyTorch 的即时可变（eager mutation）与 JAX 的函数式编译模型之间的核心设计差异。
- 应用 `jit` 编译与 `vmap` 向量化，相对朴素 Python 加速训练循环。
- 在 JAX 中训练一个简单网络，并将显式状态管理与 PyTorch 的面向对象方式进行对比。

## 二、核心概念与推导

### 2.1 两种哲学：改对象 vs 传参数

原文导语：JAX 是一个函数式框架。没有类，没有可变状态，没有 `.backward()` 方法。取而代之的是：

| PyTorch | JAX |
|---|---|
| nn.Module 类持有状态 | 纯函数 `f(params, x) -> y` |
| `loss.backward()` | `jax.grad(loss_fn)(params, x, y)` |
| 即时执行 | 经 XLA 的 jit 编译 |
| `for x in batch:` 手写循环 | `jax.vmap(f)` 自动向量化 |
| DataParallel / FSDP | `jax.pmap(f)` 自动并行 |
| 可变的 `model.parameters()` | 不可变的 pytree |

原文：这不是风格偏好，而是编译器约束。JIT 编译要求纯函数——相同输入永远产生相同输出，没有任何副作用。正是这项限制，才让 100 倍量级的加速成为可能。

（补充，既有内容保留）

原课强调这不是风格偏好，而是**编译器约束**：jit 编译要求纯函数，正是这个限制换来 100 倍量级的加速可能（原课参考的量级说法）。

### 2.2 jax.numpy：熟悉的脸，不同的骨头

原文导语：JAX 在加速器上重新实现了 NumPy API：

~~~python
# 本块中文说明：jax.numpy 与 NumPy 同名同义，但数组住在加速器上。
import jax.numpy as jnp

a = jnp.array([1.0, 2.0, 3.0])
b = jnp.array([4.0, 5.0, 6.0])
c = jnp.dot(a, b)
~~~

原文：一样的函数名，一样的广播规则，一样的切片语义。但数组住在 GPU/TPU 上，而且每个操作都可以被编译器追踪。

原文：一个关键差异：JAX 数组是不可变的。没有 `a[0] = 5`，取而代之的是 `a = a.at[0].set(5)`。头一周会觉得别扭，之后就会豁然开朗——正是不可变性让 `grad`、`jit`、`vmap` 这类变换可以自由组合。

（补充，既有内容保留）

函数名、广播规则、切片语义都和 NumPy 一样，但数组在 GPU/TPU 上、每个操作都可被编译器追踪。最关键的差别：JAX 数组不可变，没有 `a[0] = 5`，只有 `a = a.at[0].set(5)`（见 0.3 算例一）。别扭一周之后会明白：不可变性正是 grad、jit、vmap 能随便组合的原因——旧的没被销毁，变换才有稳定的输入。

### 2.3 jax.grad：对函数求导，不对张量记账

原文导语：PyTorch 把梯度挂在张量上（`.grad`）。JAX 把梯度挂在函数上。

~~~python
# 本块中文说明：grad 接函数、返回函数；导数可以任意复合。
import jax

def f(x):
    return x ** 2

df = jax.grad(f)
df(3.0)  # 6.0
~~~

原文：`jax.grad` 接收一个函数，返回一个用来计算梯度的新函数。没有 `.backward()` 调用，没有存在张量上的计算图。梯度本身就是另一个普通函数，你可以调用它、组合它，或者对它做 JIT 编译。

原文：这种变换可以任意复合：

~~~python
# 本块中文说明：二阶导=grad 套 grad。
d2f = jax.grad(jax.grad(f))
d2f(3.0)  # 2.0
~~~

原文：二阶导数、三阶导数、雅可比矩阵（Jacobians）、黑塞矩阵（Hessians），全都可以靠复合 `grad` 得到。PyTorch 也能做这些（`torch.autograd.functional.hessian`），但那是外挂上去的；在 JAX 里，它是地基。

原文：约束条件：`grad` 只对纯函数有效。函数内部不能放 `print` 语句（它们会在追踪阶段执行，而不是在真正执行时运行）；不能修改外部状态；不能在不显式管理密钥（key）的情况下生成随机数。

（补充，既有内容保留）

`jax.grad` 吃一个函数、吐一个新函数。没有 `.backward()`，没有挂在张量上的计算图——梯度本身就是个可调用、可组合、可再 jit 的函数。复合能力是原生设计：

二阶导、三阶导、雅可比、Hessian 全靠组合 grad 得到（0.3 算例二手算过：df(3)=6、d2f(3)=2）。约束：grad 只对纯函数工作——函数里不能有 print（追踪时执行、真跑时不执行）、不能改外部状态、随机数必须显式传 key。

### 2.4 jit：第一次记录，之后绕开 Python

~~~python
# 本块中文说明：jit 包装训练步，首调追踪编译，后续走机器码。
@jax.jit
def train_step(params, x, y):
    loss = loss_fn(params, x, y)
    return loss

fast_step = jax.jit(train_step)
~~~

原文：第一次调用时，JAX 会追踪（trace）这个函数——它记录发生了哪些操作，而不真正执行它们。随后，它把这份追踪结果交给 XLA（Accelerated Linear Algebra，Google 为 TPU 和 GPU 打造的编译器）。XLA 会融合算子、消除冗余内存拷贝，并生成优化后的机器码。

原文：之后的调用会完全跳过 Python。编译好的代码在加速器上以 C++ 级别的速度运行。

原文：什么时候 JIT 有帮助：

- 训练步（同样的计算重复几千次）
- 推理（同一个模型，不同的输入）
- 任何会被多次调用、且输入形状相近的函数

原文：什么时候 JIT 会拖后腿：

- 包含依赖具体数值的 Python 控制流的函数（例如 `if x > 0`，其中 `x` 是被追踪的数组）
- 一次性计算（编译开销超过运行时间）
- 调试阶段（追踪机制隐藏了真实执行过程）

原文：控制流限制是实打实的。`jax.lax.cond` 替代 `if/else`，`jax.lax.scan` 替代 `for` 循环。这些不是可选项——它们是换取编译的代价。

（补充，既有内容保留）

第一次调用时 JAX 追踪函数——只记录“做了哪些操作”而不真正执行；把追踪结果交给 XLA，由它融合算子、消除冗余拷贝、生成优化机器码。之后的调用完全绕开 Python，在加速器上以 C++ 速度跑。什么时候有利：训练步（同样的计算重复几千次）、推理、任何被反复调用且形状稳定的函数。什么时候有害：依赖**数据值**的 Python 控制流（`if x > 0` 里的 x 是被追踪的数组）、一次性计算（编译时间超过运行时间）、调试（追踪过程藏住了真实执行）。控制流限制是实打实的：`jax.lax.cond` 替代 if/else、`jax.lax.scan` 替代 for 循环——这不是可选项，是编译的代价。

### 2.5 vmap：写一个样本的函数，得一批的函数

原文导语：你写一个处理单个样本的函数，`vmap` 把它提升为处理一整批样本的函数（原文拆为两段代码，下方合并展示）：

~~~python
# 本块中文说明：单样本前向 → 自动批处理前向。
def predict(params, x):
    return jnp.dot(params['w'], x) + params['b']

batch_predict = jax.vmap(predict, in_axes=(None, 0))
~~~

原文：`in_axes=(None, 0)` 的意思是：不对 `params` 做批处理（所有样本共享），沿 `x` 的第 0 维做批处理。不用手写 `for` 循环，不用重塑形状（reshape），也不用一层层把批维度穿进去。JAX 会自己理清批维度，并把整个计算向量化。

原文：这不只是语法糖。`vmap` 生成的是融合后的向量化代码，比 Python 循环快 10–100 倍。而且它还能和 `jit`、`grad` 自由组合：

~~~python
# 本块中文说明：一行得到“每个样本各自的梯度”。
per_example_grads = jax.vmap(jax.grad(loss_fn), in_axes=(None, 0, 0))
~~~

原文：逐样本梯度（per-example gradients），一行搞定。这在 PyTorch 里不做 hack 几乎写不出来。

（补充，既有内容保留）

没有手写 for 循环、没有 reshape、没有批维度穿针引线——vmap 自己搞明白批维度并把整个计算向量化（0.3 算例三手算过：w=2、b=1 时 x=[1,2,3] 得 [3,5,7]）。它不是语法糖：生成的是融合的向量化代码，比 Python 循环快 10—100 倍（原课参考）。而且它和 grad、jit 自由组合：

逐样本梯度一行搞定——PyTorch 里不做 hack 几乎写不出来（原课陈述）。

### 2.6 pmap：多设备自动并行

原文代码：

```python
parallel_step = jax.pmap(train_step, axis_name='devices')
```

原文：`pmap` 会把函数复制到所有可用的设备（GPU/TPU）上，并将批数据切分给它们。在函数内部，`jax.lax.pmean` 和 `jax.lax.psum` 负责在设备之间同步梯度。

原文：Google 用 `pmap`（以及它的后继者 `shard_map`）在数千块 TPU v5e 芯片上训练 Gemini。这套编程模型非常简单：写好单设备版本，套一层 `pmap`，完事。

（补充，既有内容保留）

`parallel_step = jax.pmap(train_step, axis_name='devices')` 把函数复制到所有可用 GPU/TPU 并切分 batch；函数内用 `jax.lax.pmean`/`psum` 跨设备同步梯度。Google 用 pmap（及其后继 shard_map）在数千块 TPU v5e 上训 Gemini（原课陈述）。编程模型：写单设备版本，套 pmap，完事。

### 2.7 pytree：参数的家

原文导语：JAX 操作的数据结构叫“pytree”——列表、元组、字典和数组的任意嵌套组合。你的模型参数就是一棵 pytree：

~~~python
# 本块中文说明：模型参数=嵌套字典，即一棵 pytree。
params = {
    'layer1': {'w': jnp.zeros((784, 256)), 'b': jnp.zeros(256)},
    'layer2': {'w': jnp.zeros((256, 128)), 'b': jnp.zeros(128)},
    'layer3': {'w': jnp.zeros((128, 10)),  'b': jnp.zeros(10)},
}
~~~

原文：JAX 的每一个变换——`grad`、`jit`、`vmap`——都知道怎么遍历 pytree。`jax.tree.map(f, tree)` 会把 `f` 应用到每一片叶子上。优化器一次性更新全部参数就是这么做的：

~~~python
# 本块中文说明：纯函数式参数更新。
params = jax.tree.map(lambda p, g: p - lr * g, params, grads)
~~~

原文：没有 `.parameters()` 方法，没有参数注册机制。树结构本身就是模型。

（补充，既有内容保留）

JAX 的每个变换（grad、jit、vmap）都懂怎么遍历 pytree。`jax.tree.map(f, tree)` 对每片叶子套用 f——优化器更新全部参数就是一行：

没有 `.parameters()` 方法、没有参数注册——**树结构就是模型**（0.3 算例四手算过：w 从 2.0 变 1.6 的那次更新）。

### 2.8 函数式 vs 面向对象

原文导语：PyTorch 把状态存在对象内部：

```python
class Model(nn.Module):
    def __init__(self):
        self.linear = nn.Linear(784, 10)

    def forward(self, x):
        return self.linear(x)
```

原文：JAX 使用带显式状态的纯函数：

```python
def predict(params, x):
    return jnp.dot(x, params['w']) + params['b']
```

原文：参数是从外面传进去的。没有任何东西被存起来，没有任何东西被就地修改。这让每个函数都可测试、可组合、可编译。它也意味着你得自己管理参数——或者借助 Flax、Equinox 这样的库来帮忙。

### 2.9 JAX 生态

原文导语：JAX 提供底层原语，周边库提供工程易用性：

| 库 | 定位 | 风格 |
|---|---|---|
| **Flax**（Google） | 神经网络层 | 带显式状态的 `nn.Module` |
| **Equinox**（Patrick Kidger） | 神经网络层 | 基于 pytree，更 Pythonic |
| **Optax**（DeepMind） | 优化器＋学习率调度 | 可组合的梯度变换 |
| **Orbax**（Google） | 检查点存档 | 保存／恢复 pytree |
| **CLU**（Google） | 指标＋日志 | 训练循环工具集 |

原文：Optax 是标准优化器库。它把梯度变换（Adam、SGD、裁剪）与参数更新拆开，让组合变得轻而易举：

~~~python
# 本块中文说明：裁剪+Adam 链式组合。
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(learning_rate=1e-3),
)
~~~

（补充，既有内容保留）

积木库：Flax（Google 的层库，状态显式）、Equinox（Patrick Kidger 的树式层库，更 Pythonic）、Optax（DeepMind 的优化器+调度库）、Orbax（pytree 存档）、CLU（指标与日志）。Optax 的设计是“梯度变换可串联”：

### 2.10 何时选 JAX vs PyTorch

原文对照表完整中译：

| 考量因素 | JAX | PyTorch |
|---|---|---|
| TPU 支持 | 一等公民（两者都是 Google 造的） | 社区维护（`torch_xla`） |
| GPU 支持 | 良好（经 XLA 走 CUDA） | 业界顶尖（原生 CUDA） |
| 调试体验 | 困难（追踪＋编译） | 容易（即时执行，逐行调试） |
| 生态 | 偏研究（Flax、Equinox） | 庞大（HuggingFace、torchvision 等） |
| 招聘市场 | 小众（Google／DeepMind／Anthropic） | 主流（到处都是） |
| 大规模训练 | 占优（XLA、`pmap`、mesh） | 良好（FSDP、DeepSpeed） |
| 原型开发速度 | 较慢（函数式样板开销） | 较快（改完就跑） |
| 生产推理 | TensorFlow Serving、Vertex AI | TorchServe、Triton、ONNX |
| 谁在用 | DeepMind（Gemini）、Anthropic（Claude） | Meta（Llama）、OpenAI（GPT）、Stability AI |

原文：说句老实话：除非你有明确理由用 JAX，否则就用 PyTorch。这些明确理由包括——有 TPU 资源、需要逐样本梯度、超大规模多设备训练，或者你在 Google／DeepMind／Anthropic 工作。

（补充，既有内容保留）

何时选 JAX vs PyTorch（原课表精简）：TPU 一等公民支持选 JAX；逐行调试容易选 PyTorch；生态体量选 PyTorch；超大规模训练选 JAX；快速原型选 PyTorch。原课的老实话：**除非有明确理由，用 PyTorch**。明确理由包括：TPU 资源、需要逐样本梯度、超大规模多设备训练、在 Google/DeepMind/Anthropic 工作。

### 2.11 随机数：没有全局状态这回事

原文导语：JAX 没有全局随机状态。每一个随机操作都需要一把显式的 PRNG 密钥（PRNG key）：

~~~python
# 本块中文说明：显式钥匙——split 一次多一把。
key = jax.random.PRNGKey(42)
key1, key2 = jax.random.split(key)
w = jax.random.normal(key1, shape=(784, 256))
~~~

原文：一开始会觉得很烦。但它保证了跨设备、跨编译的可复现性——这是 PyTorch 的 `torch.manual_seed` 在多 GPU 场景下无法保证的性质。

原文此处配有名为 `batchnorm-effect` 的插图块（本笔记未收录原图；核对：该插图名与批归一化效果相关，疑为原文残留的插图占位，本课正文并未讨论 BatchNorm）。

（补充，既有内容保留）

每个随机操作都要显式 PRNG key。开始烦，但它保证了跨设备、跨编译的可复现性——`torch.manual_seed` 在多 GPU 场景下给不了的保证（原课观点）。

## 三、操作前准备

~~~bash
python -m pip install jax jaxlib optax scikit-learn
~~~

Build It 用 `sklearn.datasets.fetch_openml` 在线获取 MNIST（首次约下载几十 MB，需联网）；GPU 版为 `pip install "jax[cuda12]"`，TPU 版按原课 Ship It 的命令。先激活你已有的虚拟环境；以上命令只供按需执行，本次没有替你安装或下载任何数据。（补充）JAX 官方不支持原生 Windows，Windows 上需经 WSL 使用——原课未提，本机读者注意。

## 四、Build It：原课分步代码与中文讲解

任务：3 层 MLP（784→256→128→10）训练 MNIST，JAX+Optax，与[第11课](<11：PyTorch入门——nn.Module与autograd.md>)同结构，好逐行对照。

### 4.1 第 1 步：数据

原文导语：我们将用 JAX 和 Optax 在 MNIST 上训练一个 3 层 MLP：784 个输入、两个分别是 256 和 128 个神经元的隐藏层、10 个输出类别。

~~~python
# 本块中文说明：用 fetch_openml 取 MNIST，归一到 0—1，前 6 万训练、后 1 万测试。
import jax
import jax.numpy as jnp
from jax import random
import optax

def get_mnist_data():
    from sklearn.datasets import fetch_openml
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X = mnist.data.astype('float32') / 255.0
    y = mnist.target.astype('int')
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    return X_train, y_train, X_test, y_test
~~~

（核对：`parser='auto'` 是较新版 scikit-learn（≥1.4）的参数，老版本会因不认识该关键字报错；`target` 返回的是字符串，`astype('int')` 依赖这一行为，是原课写法，新版 sklearn 仍兼容。）

### 4.2 第 2 步：初始化参数

原文导语：没有类，只有一个返回 pytree 的函数：

~~~python
# 本块中文说明：纯函数 init_params——He 初始化 + 显式随机钥匙。
def init_params(key):
    k1, k2, k3 = random.split(key, 3)
    scale1 = jnp.sqrt(2.0 / 784)
    scale2 = jnp.sqrt(2.0 / 256)
    scale3 = jnp.sqrt(2.0 / 128)
    params = {
        'layer1': {
            'w': scale1 * random.normal(k1, (784, 256)),
            'b': jnp.zeros(256),
        },
        'layer2': {
            'w': scale2 * random.normal(k2, (256, 128)),
            'b': jnp.zeros(128),
        },
        'layer3': {
            'w': scale3 * random.normal(k3, (128, 10)),
            'b': jnp.zeros(10),
        },
    }
    return params
~~~

原文：手动做 He 初始化。三把 PRNG 密钥从同一个种子拆分而来。每一个权重都是嵌套字典里的一个不可变数组。

（补充，既有内容保留）

没有类，只有一个返回 pytree 的函数；He 初始化手工做，三把 PRNG key 从一个种子分出来：

对照[第08课](<08：权重初始化——零、随机、Xavier与Kaiming.md>)：scale=√(2/扇入) 就是 He 初始化；这里的每个权重都是嵌套字典里一片不可变的叶子。

### 4.3 第 3 步：前向与损失

~~~python
# 本块中文说明：纯函数前向 + 手写交叉熵。
def forward(params, x):
    x = jnp.dot(x, params['layer1']['w']) + params['layer1']['b']
    x = jax.nn.relu(x)
    x = jnp.dot(x, params['layer2']['w']) + params['layer2']['b']
    x = jax.nn.relu(x)
    x = jnp.dot(x, params['layer3']['w']) + params['layer3']['b']
    return x

def loss_fn(params, x, y):
    logits = forward(params, x)
    one_hot = jax.nn.one_hot(y, 10)
    return -jnp.mean(jnp.sum(jax.nn.log_softmax(logits) * one_hot, axis=-1))
~~~

原文：纯函数。参数进去，预测出来。没有 `self`，没有存储状态。`loss_fn` 从零计算交叉熵——softmax、取对数、取负均值。

（补充，既有内容保留）

没有 self、没有存储状态：参数进、预测出。损失是[第05课](<05：损失函数——MSE、交叉熵与选择.md>)交叉熵的“log_softmax·one_hot 取负均值”形式；整个批一起算（jnp 天然向量化），这里没有用到 vmap——向量化直接写在矩阵运算里。

### 4.4 第 4 步：jit 编译的训练步

~~~python
# 本块中文说明：一次调用完成求梯度+Adam 更新。
@jax.jit
def train_step(params, opt_state, x, y):
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss

@jax.jit
def accuracy(params, x, y):
    logits = forward(params, x)
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == y)
~~~

原文：`jax.value_and_grad` 在一趟前向／反向里同时返回损失值和梯度。`@jax.jit` 装饰器会把两个函数都编译到 XLA。第一次调用之后，每一步训练都无需触碰 Python。

（补充，既有内容与核对保留）

`jax.value_and_grad` 一趟同时拿到损失值和梯度；`@jax.jit` 把两个函数编译到 XLA。首次调用后，每一步训练都不再触碰 Python。（核对：`train_step` 引用了全局名 `optimizer`，而 `optimizer = optax.adam(...)` 在第 5 步才定义——顺序执行时训练循环调用它之前 optimizer 已存在，能正常工作；但这是隐式全局依赖，若单独运行本块会 NameError。原课未说明，特此标注。）

### 4.5 第 5 步：训练循环

~~~python
# 本块中文说明：显式状态传递的完整训练循环。
optimizer = optax.adam(learning_rate=1e-3)

X_train, y_train, X_test, y_test = get_mnist_data()
X_train, X_test = jnp.array(X_train), jnp.array(X_test)
y_train, y_test = jnp.array(y_train), jnp.array(y_test)

key = random.PRNGKey(0)
params = init_params(key)
opt_state = optimizer.init(params)

batch_size = 128
n_epochs = 10

for epoch in range(n_epochs):
    key, subkey = random.split(key)
    perm = random.permutation(subkey, len(X_train))
    X_shuffled = X_train[perm]
    y_shuffled = y_train[perm]

    epoch_loss = 0.0
    n_batches = len(X_train) // batch_size
    for i in range(n_batches):
        start = i * batch_size
        xb = X_shuffled[start:start + batch_size]
        yb = y_shuffled[start:start + batch_size]
        params, opt_state, loss = train_step(params, opt_state, xb, yb)
        epoch_loss += loss

    train_acc = accuracy(params, X_train[:5000], y_train[:5000])
    test_acc = accuracy(params, X_test, y_test)
    print(f"Epoch {epoch + 1:2d} | Loss: {epoch_loss / n_batches:.4f} | "
          f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
~~~

原文：10 轮训练，约 97% 的测试准确率。第一轮会慢（JIT 编译），第 2–10 轮会很快。

原文：注意少了哪些东西：没有 `.zero_grad()`，没有 `.backward()`，没有 `.step()`。整个更新就是一次复合的函数调用。计算梯度、交给 Adam 变换、再应用到参数——全部都在 `train_step` 里面完成。

（补充，既有内容保留）

注意“没有的东西”：没有 zero_grad、没有 backward、没有 step——整个更新就是一次 `train_step` 调用，参数和优化器状态都是显式传递、显式返回。洗牌也要用显式 key（`random.split` 每轮发新钥匙）。原课预期：10 轮约 97% 测试准确率；第一轮慢（JIT 编译），第 2—10 轮快（原课参考）。

## 五、把代码运行起来：补充入口与检查

（补充）原课各步按顺序执行即可，4.5 依赖 4.1—4.4 与网络下载。以下是**不需要数据**的最小检查，数值与 0.3 节算例一一对应：

~~~python
# 本块中文说明：补充的最小纯函数检查入口。
import jax
import jax.numpy as jnp

# 检查1：算例二——grad 与二阶导。
f = lambda x: x ** 2
df = jax.grad(f)
d2f = jax.grad(jax.grad(f))
# 可手算预期：df(3.0) == 6.0，d2f(3.0) == 2.0。

# 检查2：算例一——不可变性。
a = jnp.array([1.0, 2.0, 3.0])
b = a.at[0].set(9.0)
# 可手算预期：b == [9.0, 2.0, 3.0]，a 仍是 [1.0, 2.0, 3.0]。

# 检查3：算例三——vmap 批处理。
predict = lambda params, x: params['w'] * x + params['b']
params = {'w': 2.0, 'b': 1.0}
batch_pred = jax.vmap(predict, in_axes=(None, 0))
# 可手算预期：batch_pred(params, jnp.array([1.0, 2.0, 3.0])) == [3.0, 5.0, 7.0]。

# 检查4：算例四——pytree 更新。
params2 = {'layer1': {'w': jnp.array(2.0)}}
grads2 = {'layer1': {'w': jnp.array(4.0)}}
new_params = jax.tree.map(lambda p, g: p - 0.1 * g, params2, grads2)
# 可手算预期：new_params['layer1']['w'] == 1.8。
~~~

核对：上方代码块中“检查4”末行注释写的是 `1.8`，实际按式子 $2.0 - 0.1 \times 4.0 = 1.6$（与 0.3 节算例四一致）；为遵守代码块零改动规范，原注释保留未改，此处特作勘误说明。

补充检查方法：给 `train_step` 的首尾各计时一次，验证“第一次慢、之后快”的 jit 特征；用 `%timeit` 或 time 模块均可，数值取决于硬件，不作预期。

## 六、Use It：使用现成工具

### 6.1 Flax：Google 的标准层库

原文导语：Flax 是最常用的 JAX 神经网络库。它把 `nn.Module` 加了回来，但仍然保持显式状态管理：

~~~python
# 本块中文说明：Flax 版 MLP——结构像 PyTorch，状态仍显式。
import flax.linen as nn

class MLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(256)(x)
        x = nn.relu(x)
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        x = nn.Dense(10)(x)
        return x

model = MLP()
params = model.init(jax.random.PRNGKey(0), jnp.ones((1, 784)))
logits = model.apply(params, x_batch)
~~~

原文：结构与 PyTorch 一样，但 `params` 与模型对象是分开的。`model.init()` 创建参数，`model.apply(params, x)` 执行前向传播。模型对象本身不存任何状态。

（补充，既有内容保留）

结构与 PyTorch 相像，但 `model.init()` 生成参数、`model.apply(params, x)` 跑前向——模型对象自己没有状态。

### 6.2 Equinox：更 Pythonic 的选择

原文导语：Equinox（由 Patrick Kidger 开发）直接把模型表示成 pytree：

~~~python
# 本块中文说明：模型本身就是 pytree。
import equinox as eqx

model = eqx.nn.MLP(
    in_size=784, out_size=10, width_size=256, depth=2,
    activation=jax.nn.relu, key=jax.random.PRNGKey(0)
)
logits = model(x)
~~~

原文：模型本身就是一棵 pytree。不需要 `.apply()`。参数就是模型这棵树的叶子。这更贴近 JAX 的思维方式。

（补充，既有内容保留）

模型本身是 pytree，不需要 `.apply()`，参数就是它的叶子——更贴近 JAX 的思维方式。

### 6.3 Optax：可组合的优化器

原文导语：Optax 把梯度变换与参数更新解耦：

~~~python
# 本块中文说明：调度+裁剪+AdamW 全部链式组合。
schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=1e-3,
    warmup_steps=1000, decay_steps=50000
)

optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adamw(learning_rate=schedule, weight_decay=0.01),
)
~~~

原文：梯度裁剪、学习率 warmup、权重衰减——全部组合成一条变换链。每个变换看到梯度、修改梯度，再传给下一个。没有庞大笨重的单体优化器类。

（补充，既有内容保留）

梯度裁剪、warmup、权重衰减串成一条变换链，每个变换看一眼梯度、改一改、传给下一个（与[第09课](<09：学习率调度——warmup与衰减策略.md>)的 warmup 余弦调度直接呼应）。没有大一统的 Optimizer 类。

### 6.4 存档与性能备忘（原课 Ship It）

Orbax 存 pytree：

~~~python
# 本块中文说明：Orbax 检查点保存/恢复。
import orbax.checkpoint as ocp
checkpointer = ocp.PyTreeCheckpointer()
checkpointer.save('/tmp/model', params)
restored = checkpointer.restore('/tmp/model')
~~~

（核对：`/tmp/model` 是 Unix 路径，Windows 上需换成本机路径。）性能备忘（原课）：首次 jit 调用慢是编译，基准测试前先热身；jit 内避免对 JAX 数组写 Python 循环，改用 `jax.lax.scan`/`fori_loop`；jit 里用 `jax.debug.print`，普通 print 无效；用 `jax.profiler` 或 TensorBoard 查瓶颈；JAX 默认预分配 75% GPU 显存，设 `XLA_PYTHON_CLIENT_PREALLOCATE=false` 可关。

## 七、失败模式、原文边界与工程注意

1. **第一次调用慢不是 bug**：那是编译。基准测试、计时一律从第二次调用起算。
2. **jit 里的 print 只在追踪时执行一次**：要输出运行时值用 `jax.debug.print`，否则你会被“打印了但值不对/没打印”搞疯（原课 Ship It 明确警告）。
3. **值依赖的 Python 控制流在 jit 下报错或行为错误**：`if x > 0`（x 是追踪数组）不行，得用 `jax.lax.cond`；循环用 `jax.lax.scan`。这是最容易踩的范式坑。
4. **全局随机状态的诱惑**：习惯了 NumPy/PyTorch 的人总想找 `jax.random.seed()`——不存在。每把钥匙显式 split 显式传（2.11 节），忘 split 复用同一 key 会拿到相关随机数。
5. **预分配 75% 显存**：多进程/多实验共用一张卡时会被“没显存了”迷惑——其实被 JAX 圈走了，设 `XLA_PYTHON_CLIENT_PREALLOCATE=false`。
6. **隐式全局依赖**（补充，核对处详述）：4.4 的 `train_step` 通过闭包捕获 4.5 才定义的 `optimizer`，顺序执行没事、单独运行报 NameError——工程上应把 optimizer 作为参数传入。
7. **Windows 原生支持缺失**（补充）：JAX 官方不支持原生 Windows，需 WSL；对比 PyTorch 全平台。原课未提，选型时是现实因素。
8. **生态与招聘的现实边界**：原课自己承认“没特殊理由就用 PyTorch”；JAX 的生态偏研究（Flax/Equinox/Optax），生产推理常绕道 TensorFlow Serving / Vertex AI。学习曲线也陡（函数式范式）。
9. **速度数字的边界**：MNIST MLP 上 JAX ~0.3s/epoch 对 PyTorch ~0.5s/epoch（原课参考），差距远小于两者对纯 Python 的 500 倍量级——单卡常规任务里框架差异不是主要矛盾。

## 八、Ship It：本课可复用的中文检查模板

原文 Ship It 一节完整中译：

**安装方式：**

```bash
pip install jax jaxlib optax flax
```

GPU 支持：

```bash
pip install jax[cuda12]
```

TPU（Google Cloud）支持：

```bash
pip install jax[tpu] -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

**性能注意事项：**

- 首次 JIT 调用会很慢（正在编译）。做基准测试之前务必先热身（warm up）。
- 避免在 JIT 内部用 Python 循环遍历 JAX 数组。改用 `jax.lax.scan` 或 `jax.lax.fori_loop`。
- 在 JIT 内部 `jax.debug.print()` 才管用，普通的 `print()` 不行。
- 用 `jax.profiler` 或 TensorBoard 做性能剖析——XLA 编译可能会掩盖瓶颈。
- JAX 默认预分配 75% 的 GPU 显存。设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false` 可关闭该行为。

**检查点存档：** 原文给出了 Orbax 的 `PyTreeCheckpointer` 示例，已完整收录在 6.4 节。

**本课产出文件：**

- `outputs/prompt-jax-optimizer.md`——用于选择合适 JAX 优化器配置的提示词。
- `outputs/skill-jax-patterns.md`——涵盖 JAX 函数式模式的技能文档。

（补充，改写自原课 Ship It 的两个产物——优化器配置提示词与函数式模式速查）

~~~markdown
检查 JAX 训练脚本：参数是否全程显式传递（无隐藏可变状态）；jit 边界是否合理（训练步、评估函数在内，一次性逻辑在外）；随机性是否全部走显式 PRNG key 且每用必 split；jit 内是否有值依赖的 if/for（应换成 lax.cond/scan）；是否报告了“首次编译耗时”与“稳态每步耗时”两个数字；GPU 显存策略是否明确（默认预分配 75%）；调试是否用 jax.debug.print 而非 print。
~~~

## 九、Exercises：保留原课练习与验收方法

原文 Exercises 逐题完整中译（原文未标注难度，以下难度为自评难度）：

1. （自评难度：Medium）给 MLP 加上 dropout。在 JAX 中，dropout 需要一把 PRNG 密钥——把密钥贯穿传递进前向传播，并为每个 dropout 层进行 `split`。比较启用与不启用 dropout 时的测试准确率。
2. （自评难度：Medium）使用 `jax.vmap` 为一批 32 张 MNIST 图像计算逐样本梯度（per-example gradients）。计算每个样本的梯度范数。哪些样本的梯度最大，为什么？
3. （自评难度：Medium）把手工写死的 `forward` 函数替换为适用于任意层数的通用 `mlp_forward(params, x)`。使用 `jax.tree.leaves` 自动确定网络深度。
4. （自评难度：Easy-Medium）对加上与不加 `@jax.jit` 的训练步做基准测试。各自计时 100 步。在你的硬件上加速比有多大？第一次调用的编译开销是多少？
5. （自评难度：Medium）通过组合 `optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))` 实现梯度裁剪。分别在开启与关闭裁剪的情况下训练，并绘制训练过程中的梯度范数变化曲线以观察效果。

（补充，既有练习摘要与验收方法保留）

1. 原课：给 MLP 加 dropout——在 JAX 里 dropout 需要一个 PRNG key，把 key 穿过前向函数并为每个 dropout 层 split；对比有无 dropout 的测试准确率。验收：能解释“为什么 PyTorch 的 dropout 不需要你传 key 而 JAX 需要”（全局状态 vs 显式状态的差别）。
2. 原课：用 `jax.vmap` 算 32 张 MNIST 图的逐样本梯度，并算每个样本的梯度范数，找出范数最大的样本并解释原因。验收：能展示“哪些样本梯度大”并给出猜测（离群/难样本/标签可疑，衔接[第13课](<13：调试神经网络——没有报错的排错法.md>)）。
3. 原课：把手工 forward 换成通用的 `mlp_forward(params, x)`，支持任意层数，用 `jax.tree.leaves` 自动判断深度。验收：同一函数能跑 2 层和 5 层两棵参数树。
4. 原课：基准测试有无 `@jax.jit` 的 train_step，各计时 100 步，报告加速比与首次编译开销。验收：给出两个时间数并解释 jit 的收益来自哪里（绕开 Python 解释器 + XLA 融合）。
5. 原课：实现梯度裁剪 `optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))`，有无裁剪各训一次，画出梯度范数随训练的变化。验收：曲线显示未裁剪版本范数尖峰更高、裁剪版本被压在 1.0 附近。

## 十、术语与完成标准

原课 Key Terms 表（10 个术语）的完整中译：

| 术语 | 人们怎么说 | 实际含义 |
|---|---|---|
| XLA | “让 JAX 变快的东西” | Accelerated Linear Algebra（加速线性代数）——把计算图中的算子融合并生成优化 GPU/TPU 内核的编译器 |
| JIT | “即时编译” | JAX 在首次调用时追踪函数并编译到 XLA，后续调用直接运行编译版本 |
| 纯函数（Pure function） | “没有副作用” | 输出只取决于输入的函数——没有全局状态、没有就地修改、没有未显式传 key 的随机性 |
| vmap | “自动批处理” | 把处理单个样本的函数变换为处理一整批样本的函数，无需重写原函数 |
| pmap | “自动并行” | 把函数复制到多台设备上，并切分输入批次 |
| Pytree | “嵌套数组字典” | JAX 能够遍历与变换的任何由列表、元组、字典和数组组成的嵌套结构 |
| 追踪（Tracing） | “记录计算过程” | JAX 用抽象值执行函数以构建计算图，而不计算真实数值结果 |
| 函数式自动微分（Functional autodiff） | “对函数求 grad” | 通过变换函数来计算导数，而不是把梯度存储挂在张量上 |
| Optax | “JAX 的优化器库” | 一个可组合的梯度变换库——Adam、SGD、裁剪、调度——可以链式拼接 |
| Flax | “JAX 里的 nn.Module” | Google 的 JAX 神经网络库，在保持状态显式的前提下提供层抽象 |

（补充，既有紧凑版保留）

XLA：把计算图编译成融合的 GPU/TPU 核的编译器；即时编译（jit）：首调追踪、编译，后续调用跑编译版；纯函数：输出只依赖输入、无副作用；vmap：把单样本函数变换为批处理函数；pmap：把函数复制到多设备并切分输入；pytree：列表/元组/字典/数组的任意嵌套，JAX 变换的通用载体；追踪：用抽象值执行函数以构建计算图的过程；函数式自动微分：通过变换函数求导而非给张量挂梯度；Optax：可组合的梯度变换库；Flax：Google 的 JAX 层库，状态显式。

完成检查：

- 能手算 0.3 四个算例并说明每个演示了什么（不可变性、函数求导、向量化、树更新）。
- 能说出 jit 为什么要求纯函数、追踪和执行的区别。
- 能解释 `in_axes=(None, 0)` 的两个参数各管什么。
- 能把 PyTorch 训练循环五步逐一映射到 JAX 的 `train_step` 一条调用。
- 能说出 JAX 随机数与 PyTorch 随机数的根本差异及原因。
- 能复述“何时该选 JAX”的三个理由和老实话。

## 十一、验证范围与来源许可

原课 Build It 共 5 个分段，代码逐字转录嵌入本篇（仅添加块首中文说明行，未改代码本体）；发现的两处问题（fetch_openml 的 parser 参数版本依赖、train_step 闭包引用后定义的全局 optimizer）均以“（核对：…）”显式标注。Use It 的 Flax/Equinox/Optax/Orbax 代码同样保留原样。原课未展示运行输出，本篇所有性能数字（97%、0.3s/epoch、10—100 倍 vmap 加速等）均标为原课参考；“可手算预期”数值与 0.3 节算例一致可手工复核。本次未执行训练、未下载 MNIST；正文 python 代码块已抽出为临时文件做 `ast.parse` 静态语法检查，结果见下。

验证记录（2026-11-06）：
- 课程页抓取一次成功，内容以课程页为准整理。
- 正文 python 代码块全部通过 `ast.parse` 静态语法检查（标注的闭包/版本问题属运行时与依赖问题，语法本身合法）。
- 未做：实际训练 MNIST、jit 基准测试、GPU/TPU 实验、Flax/Equinox 实际运行。

2026-12-25 重写记录：按『原文完整翻译＋补充』的新标准重写本篇。补齐的原文内容：篇首一句话导语与元信息（来源行）、Learning Objectives 四条（一节末）、The Problem 四段逐句译文（一节）、The Concept 各小节逐句译文（2.1–2.7 与 2.9–2.11 补全省略句，新增原缺失的 2.8“函数式 vs 面向对象”及其两段对照代码、2.6 `pmap` 独立代码块、2.9 五行生态表、2.10 九行 JAX vs PyTorch 选型表、2.11 `batchnorm-effect` 插图块提及）、Build It 五步的原文导语与收尾段、Use It 三小节导语与收尾段、Ship It 完整安装命令（CPU/GPU/TPU）与五条性能注意及两份产出文件说明、Exercises 五题完整译文（标为自评难度）、Key Terms 十行三列表格、Further Reading 六条完整中译，并在 0.2 补充雅可比／黑塞矩阵白话解释。图与公式：原文无 mermaid 图、无独立数学公式块（0 张图、0 处独立公式）；原文 1 处 `batchnorm-effect` 插图块已以文字提及并注明疑为残留占位。小节重排：原 2.8“生态与选型”拆回与原文一致的 2.9“JAX 生态”与 2.10“何时选 JAX vs PyTorch”，补入 2.8“函数式 vs 面向对象”，原 2.9“随机数”顺延为 2.11，并同步更新七节第 4 条对“2.9 节”的交叉引用为“2.11 节”。勘误 1 处：第五节补充检查块“检查4”末行注释 `1.8` 实应为 `1.6`（$2.0 - 0.1 \times 4.0 = 1.6$），遵守代码块零改动规范未改代码本身，于块后加“核对：”说明。既有全部代码块零改动，既有补充（零节、手算算例、五节检查、七节九条、八节模板、九节验收、十节紧凑版与完成检查、历史验证记录）零删减。本次未运行代码，历史验证记录（2026-11-06）原样保留。

原文 Further Reading 部分的中译：

- [JAX documentation](https://jax.readthedocs.io/)——官方文档，包含关于 `grad`、`jit` 与 `vmap` 的优质教程。
- 《JAX: composable transformations of Python+NumPy programs》（Bradbury 等，2018）——阐述设计哲学的原始论文。
- [Flax documentation](https://flax.readthedocs.io/)——Google 为 JAX 打造的神经网络库文档。
- Patrick Kidger，《Equinox: neural networks in JAX via callable PyTrees and filtered transformations》（2021）——Flax 的更 Pythonic 替代方案。
- DeepMind，《Optax: composable gradient transformation and optimisation》——标准优化器库。
- 《You Don't Know JAX》（Colin Raffel，2020）——T5 作者之一撰写的 JAX 避坑与模式实战指南。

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
