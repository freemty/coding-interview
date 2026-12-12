实现旋转位置编码（rotary position embedding，RoPE）。用实数的 cos/sin 公式和 `torch.view_as_complex` 复数乘法各写一遍，并实现两种维度配对约定。

RoPE 把查询或键的 $D$ 维特征分成 $D/2$ 对，每一对看作一个二维向量。位置 $m$ 上的第 $i$ 对旋转角度 $m\theta_i$：

$$
\theta_i = \text{base}^{-2i/D},\qquad i = 0, 1, \dots, D/2 - 1
$$

`base` 默认为 10000。设一对分量为 $(a, b)$，旋转后为

$$
\begin{pmatrix} a' \\ b' \end{pmatrix} =
\begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}
\begin{pmatrix} a \\ b \end{pmatrix}
$$

把 $(a, b)$ 看作复数 $a + b\,\mathrm{i}$ 时，旋转等价于乘以 $e^{\mathrm{i}m\theta_i}$。

第 $i$ 对由哪两个维度组成，有两种约定：

- 相邻维度配对：第 $i$ 对是第 $2i$ 维和第 $2i+1$ 维。RoPE 原论文和 Meta 发布的 LLaMA 代码采用这种约定。
- 前后两半配对：第 $i$ 对是第 $i$ 维和第 $i + D/2$ 维。GPT-NeoX 和 HuggingFace 的 LLaMA 实现采用这种约定。

`x` 的形状为 $(\dots, T, D)$，最后两维是序列和特征。`cos`、`sin`、`freqs_cis` 的形状为 $(T, D/2)$，第 $t$ 行对应 `x` 的第 $t$ 个位置，并广播到 `x` 的前置维度。

## 接口

```python
def rope_angles(head_dim, seq_len, base=10000.0) -> torch.Tensor        # (seq_len, head_dim // 2)
def rope_cos_sin(head_dim, seq_len, base=10000.0) -> tuple[torch.Tensor, torch.Tensor]  # cos、sin
def apply_rope_interleaved(x, cos, sin) -> torch.Tensor                  # 相邻维度配对
def apply_rope_half(x, cos, sin) -> torch.Tensor                         # 前后两半配对
def rope_freqs_cis(head_dim, seq_len, base=10000.0) -> torch.Tensor      # 复数 (seq_len, head_dim // 2)
def apply_rope_complex(x, freqs_cis) -> torch.Tensor                     # 相邻维度配对，复数乘法
def interleaved_to_half_perm(head_dim) -> torch.Tensor                   # LongTensor (head_dim,)
```

## 要求

- `rope_angles` 第 $m$ 行第 $i$ 列等于 $m \cdot \text{base}^{-2i/D}$，`rope_cos_sin` 返回它的 cos 和 sin。
- `rope_freqs_cis` 返回模为 1、辐角等于旋转角的复数张量，实部等于 cos，虚部等于 sin。
- `apply_rope_interleaved` 与逐对旋转的参考实现一致。
- `apply_rope_half` 与 HuggingFace LLaMA 的 `x * cos + rotate_half(x) * sin` 写法一致。
- `apply_rope_complex` 调用 `torch.view_as_complex`，结果与 `apply_rope_interleaved` 一致，输出的形状和 dtype 与输入相同。
- `interleaved_to_half_perm(D)` 返回 `[0, 2, 4, …, D-2, 1, 3, …, D-1]`，并满足 `apply_rope_half(x[..., perm], cos, sin) == apply_rope_interleaved(x, cos, sin)[..., perm]`。
- 三种实现都满足：查询和键的位置同时平移时内积不变；位置 0 的向量不变；旋转不改变向量的模长。单测用 `cos[start:]`、`sin[start:]` 和 `freqs_cis[start:]` 表示从 `start` 开始的位置。
