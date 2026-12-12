实现完整的 GPT-2 结构语言模型，包括 token embedding、位置 embedding、多层 decoder block、最后的 LayerNorm、输出头，以及下一个 token 预测的 loss。

`GPTBlock` 与 GPT decoder block 一题相同，采用 Pre-LN 残差结构：

$$
h = x + \mathrm{Attn}\big(\mathrm{LN}_1(x)\big),\qquad
y = h + \mathrm{MLP}\big(\mathrm{LN}_2(h)\big)
$$

注意力子层是带 causal mask 的多头自注意力，$q$、$k$、$v$ 由 $d \to 3d$ 的线性层 `attn.c_attn` 一次算出，输出依次是 $q$、$k$、$v$，合并 head 后经过输出投影 `attn.c_proj`。前馈网络为 `mlp.c_proj(GELU_tanh(mlp.c_fc(x)))`，隐藏维度默认 $4d$。

模型输入是 token id，形状为 $(B, T)$，$T \le \text{block\_size}$。前向计算为

$$
\begin{aligned}
h^{(0)}_t &= E_{\text{tok}}[x_t] + E_{\text{pos}}[t]\\
h^{(l)} &= \mathrm{Block}_l\big(h^{(l-1)}\big),\quad l = 1, \dots, N\\
\text{logits}_t &= \mathrm{LN}_f\big(h^{(N)}_t\big)\, E_{\text{tok}}^\top
\end{aligned}
$$

其中 $E_{\text{tok}}$ 是形状 $(V, d)$ 的 token embedding 矩阵，$V$ 是词表大小，$d$ 是隐藏维度。$E_{\text{pos}}$ 是形状 $(\text{block\_size}, d)$ 的可学习位置 embedding，$N$ 是 block 层数。输出头 `lm_head` 是 $d \to V$ 的无 bias 线性层，它的权重与 $E_{\text{tok}}$ 是同一个参数（weight tying）。

`labels` 与输入对齐传入，通常等于 `idx`。第 $t$ 个位置的 logits 预测第 $t+1$ 个 token，loss 为

$$
\mathcal{L} = \frac{1}{|\mathcal{K}|}\sum_{(b,t)\in\mathcal{K}} -\log \mathrm{softmax}(\text{logits}_{b,t})\big[\text{labels}_{b,t+1}\big]
$$

其中 $t$ 取 $0$ 到 $T-2$，集合 $\mathcal{K}$ 由 $\text{labels}_{b,t+1} \neq -100$ 的位置组成。

## 接口

```python
class GPTBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None): ...
    # 属性 ln_1、ln_2: nn.LayerNorm(d_model)
    #      attn.c_attn: nn.Linear(d_model, 3 * d_model)；attn.c_proj: nn.Linear(d_model, d_model)
    #      mlp.c_fc: nn.Linear(d_model, d_ff)；mlp.c_proj: nn.Linear(d_ff, d_model)
    def forward(self, x) -> torch.Tensor          # (B, T, d_model) -> (B, T, d_model)

class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, d_model, n_layers, n_heads): ...
    # 属性 wte: nn.Embedding(vocab_size, d_model)；wpe: nn.Embedding(block_size, d_model)
    #      blocks: nn.ModuleList，含 n_layers 个 GPTBlock(d_model, n_heads)
    #      ln_f: nn.LayerNorm(d_model)；lm_head: nn.Linear(d_model, vocab_size, bias=False)
    def forward(self, idx, labels=None) -> tuple[torch.Tensor, torch.Tensor | None]
    # idx、labels: (B, T)；返回 logits: (B, T, vocab_size) 和 loss
```

## 要求

- 子模块的名称、类型和形状与接口一致，`lm_head` 没有 bias。
- `model.lm_head.weight is model.wte.weight` 为 True，`model.parameters()` 的总元素数不重复计算共享权重。
- `labels` 为 `None` 时 `loss` 为 `None`。
- 单测逐层用 `nn.TransformerEncoderLayer(norm_first=True)` 重新计算 logits，要求与模型输出一致。
- `loss` 等于 `F.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)`。
- 改动第 $t$ 个及之后的 token，不影响第 $t$ 个之前位置的 logits。
- `nn.Linear` 和 `nn.Embedding` 的权重按均值 0、标准差 0.02 的正态分布初始化，`nn.Linear` 的 bias 置 0，LayerNorm 保持默认初始化。初始 loss 与 $\ln V$ 的差小于 0.15。
