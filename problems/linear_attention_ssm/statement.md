为因果 linear attention 和对角线性状态空间模型（SSM）各写出并行形式和递推形式，并验证两种形式的输出一致。并行形式一次处理整个序列。递推形式每步只更新一个固定大小的状态，状态大小与已处理的序列长度无关。

**因果 linear attention。** 特征映射取 $\phi(u) = \mathrm{elu}(u) + 1$。位置 $t$ 的输出为

$$
o_t = \frac{\sum_{s\le t} \big(\phi(q_t)\cdot\phi(k_s)\big)\, v_s}{\sum_{s\le t} \phi(q_t)\cdot\phi(k_s) + \epsilon}
$$

其中 $q_t$、$k_s$ 是长度为 $d_k$ 的查询和键向量，$v_s$ 是长度为 $d_v$ 的值向量，$\epsilon$ 是加在分母上的小常数。递推形式的状态为一对张量 `(S, z)`，`S` 的形状为 $(d_k, d_v)$，`z` 的形状为 $(d_k,)$（另加批和头两个维度），初始状态为零。

**对角线性 SSM。** 输入 $x_t$ 长度为 $d_{in}$，隐藏状态 $h_t$ 长度为 $N$，输出 $y_t$ 长度为 $d_{out}$：

$$
h_t = a\odot h_{t-1} + B x_t,\qquad y_t = C h_t,\qquad h_{-1} = 0
$$

其中 $a$ 是长度为 $N$ 的衰减系数（每个分量在 0 和 1 之间），$\odot$ 是逐元素乘法，$B$ 的形状为 $(N, d_{in})$，$C$ 的形状为 $(d_{out}, N)$，$t$ 从 0 开始。

## 接口

```python
def feature_map(x) -> Tensor

def linear_attention_parallel(q, k, v, eps=1e-6) -> Tensor
# q, k: (B, H, T, d_k)，v: (B, H, T, d_v)；返回 (B, H, T, d_v)

def linear_attention_step(q_t, k_t, v_t, state=None, eps=1e-6) -> tuple[Tensor, tuple[Tensor, Tensor]]
# q_t, k_t: (B, H, d_k)，v_t: (B, H, d_v)；state = (S, z)，S: (B, H, d_k, d_v)，z: (B, H, d_k)，None 表示零状态
# 返回 (o_t (B, H, d_v), 新状态)

def linear_attention_recurrent(q, k, v, state=None, eps=1e-6) -> tuple[Tensor, tuple[Tensor, Tensor]]
# 从 state 出发逐步处理整个序列；返回 (B, H, T, d_v) 的输出和最后的状态

def ssm_parallel(x, a, B, C) -> Tensor
# x: (batch, T, d_in)，a: (N,)，B: (N, d_in)，C: (d_out, N)；返回 (batch, T, d_out)

def ssm_step(x_t, h, a, B, C) -> tuple[Tensor, Tensor]
# x_t: (batch, d_in)，h: (batch, N) 或 None（零状态）；返回 (y_t (batch, d_out), 新的 h)

def ssm_recurrent(x, a, B, C, h=None) -> tuple[Tensor, Tensor]
# 从 h 出发逐步处理整个序列；返回 (batch, T, d_out) 的输出和最后的隐藏状态
```

## 要求

- `feature_map` 等于 $\mathrm{elu}(x)+1$。
- `linear_attention_parallel` 与按定义逐项求和的结果一致，修改未来位置不影响过去位置的输出。
- `linear_attention_recurrent` 与 `linear_attention_parallel` 的输出一致，状态形状为 $(B, H, d_k, d_v)$ 和 $(B, H, d_k)$，`z` 等于 $\sum_s \phi(k_s)$。
- 先用 `linear_attention_recurrent` 处理前缀，再从所得状态逐步调用 `linear_attention_step`，结果等于完整序列的并行形式。
- `ssm_parallel` 与 `ssm_recurrent` 的输出一致。从前缀的最后状态继续调用 `ssm_recurrent` 或 `ssm_step`，结果与完整序列一致。
- 输入只在第 0 步取单位向量 $e_i$ 时，`ssm_parallel` 的输出为 $y_t = C\,(a^t\odot B e_i)$，$a^t$ 逐分量取幂。
- `linear_attention_parallel` 和 `ssm_parallel` 的函数体不含 `for`、`while` 和推导式。
