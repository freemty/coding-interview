用张量运算实现三种循环单元（RNN、LSTM、GRU）的单步计算，再把 LSTM 单元按时间步展开，处理整段序列。不能调用 `nn.RNNCell`、`nn.LSTMCell`、`nn.GRUCell`、`nn.LSTM` 或 `torch.lstm_cell` 等内置实现。

权重的形状和门的排列顺序与 PyTorch 内置模块相同。下文中 $x$ 是当前时间步的输入，形状为 $(B, I)$；$h$ 是上一步的隐状态，形状为 $(B, H)$。$B$ 是 batch 大小，$I$ 是输入维度，$H$ 是隐状态维度。$\sigma$ 表示 sigmoid 函数，$\odot$ 表示逐元素乘法。

**RNN 单元。** 权重 `w_ih` 形状为 $(H, I)$，`w_hh` 形状为 $(H, H)$，偏置 `b_ih`、`b_hh` 形状都是 $(H,)$。非线性函数 $f$ 取 tanh 或 ReLU：

$$
h' = f\big(x W_{ih}^\top + b_{ih} + h W_{hh}^\top + b_{hh}\big)
$$

**LSTM 单元。** LSTM 除隐状态 $h$ 外还有单元状态 $c$，形状同为 $(B, H)$。`w_ih` 形状为 $(4H, I)$，`w_hh` 形状为 $(4H, H)$，偏置形状为 $(4H,)$。$z = x W_{ih}^\top + b_{ih} + h W_{hh}^\top + b_{hh}$ 的形状为 $(B, 4H)$，沿最后一维按顺序分成四段，依次是输入门 $i$、遗忘门 $f$、候选值 $g$、输出门 $o$ 的输入：

$$
i = \sigma(z_i),\quad f = \sigma(z_f),\quad g = \tanh(z_g),\quad o = \sigma(z_o)
$$

$$
c' = f\odot c + i\odot g,\qquad h' = o\odot\tanh(c')
$$

**GRU 单元。** `w_ih` 形状为 $(3H, I)$，`w_hh` 形状为 $(3H, H)$，偏置形状为 $(3H,)$。输入部分 $a = x W_{ih}^\top + b_{ih}$ 和隐状态部分 $b = h W_{hh}^\top + b_{hh}$ 各自沿最后一维按顺序分成重置门 $r$、更新门 $z$、候选值 $n$ 对应的三段：

$$
r = \sigma(a_r + b_r),\quad z = \sigma(a_z + b_z),\quad n = \tanh\big(a_n + r\odot b_n\big)
$$

$$
h' = (1 - z)\odot n + z\odot h
$$

**按时间步展开。** `lstm_forward` 接收整段序列 `xs`，形状为 $(T, B, I)$，$T$ 是时间步数。从初始状态 $(h_0, c_0)$ 出发，依次对 $t = 0, 1, \dots, T-1$ 做一步 LSTM。输出是每一步的 $h$ 组成的张量，形状为 $(T, B, H)$，同时返回最后一步的 $(h_T, c_T)$。

## 接口

```python
def rnn_cell(x, h, w_ih, w_hh, b_ih, b_hh, nonlinearity="tanh") -> torch.Tensor
# x: (B, I)；h: (B, H)；w_ih: (H, I)；w_hh: (H, H)；b_ih、b_hh: (H,)
# nonlinearity 取 "tanh" 或 "relu"；返回新的隐状态 (B, H)

def lstm_cell(x, state, w_ih, w_hh, b_ih, b_hh) -> tuple[torch.Tensor, torch.Tensor]
# x: (B, I)；state = (h, c)，各为 (B, H)；w_ih: (4H, I)；w_hh: (4H, H)；b_ih、b_hh: (4H,)
# 返回 (h_new, c_new)，各为 (B, H)

def gru_cell(x, h, w_ih, w_hh, b_ih, b_hh) -> torch.Tensor
# x: (B, I)；h: (B, H)；w_ih: (3H, I)；w_hh: (3H, H)；b_ih、b_hh: (3H,)
# 返回新的隐状态 (B, H)

def lstm_forward(xs, state, w_ih, w_hh, b_ih, b_hh) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
# xs: (T, B, I)；state = (h0, c0)，各为 (B, H)；权重形状同 lstm_cell
# 返回 (outputs, (h_T, c_T))，outputs: (T, B, H)，h_T、c_T: (B, H)
```

## 要求

- `rnn_cell` 在 `nonlinearity` 取 `"tanh"` 和 `"relu"` 时都与 `nn.RNNCell` 一致。
- `lstm_cell` 与 `nn.LSTMCell` 一致，返回新的 $(h', c')$。
- `gru_cell` 与 `nn.GRUCell` 一致，`bias_hh` 取非零随机值。
- `lstm_forward` 的每一步输出和最终状态与逐步调用 `nn.LSTMCell` 的结果一致，整段输出和最终状态与单层 `nn.LSTM` 一致。
- 不调用内置的循环单元模块或函数。
