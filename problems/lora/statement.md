实现 LoRA（Low-Rank Adaptation）线性层，以及把模型中指定线性层替换为 LoRA 层的函数。

LoRA 冻结预训练权重 $W_0\in\mathbb{R}^{d_{out}\times d_{in}}$ 和偏置 $b$，只训练低秩增量 $BA$，其中 $A\in\mathbb{R}^{r\times d_{in}}$，$B\in\mathbb{R}^{d_{out}\times r}$，$r$ 是秩。前向计算为

$$
h = xW_0^\top + b + \frac{\alpha}{r}\, x A^\top B^\top
$$

其中 $x$ 的最后一维为 $d_{in}$，$\alpha$ 是缩放系数，$\alpha/r$ 记为 `scaling`。$A$ 用 `nn.init.kaiming_uniform_(A, a=math.sqrt(5))` 初始化，$B$ 初始化为零。

`merge` 把增量合并进原权重，$W \leftarrow W_0 + \frac{\alpha}{r}BA$，合并状态下前向只使用合并后的权重。`unmerge` 恢复 $W_0$。已合并时再调用 `merge`、未合并时再调用 `unmerge`，都不改变状态。

## 接口

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float = 1.0): ...
    # 属性：self.base（传入的 nn.Linear）
    #       self.lora_A: nn.Parameter (r, in_features)，self.lora_B: nn.Parameter (out_features, r)
    #       self.scaling = alpha / r，self.merged: bool
    def delta_weight(self) -> torch.Tensor: ...   # (out_features, in_features)
    def merge(self) -> None: ...
    def unmerge(self) -> None: ...
    def forward(self, x) -> torch.Tensor: ...     # (..., in_features) -> (..., out_features)

def apply_lora(model: nn.Module, target_modules: list[str], r: int, alpha: float = 1.0) -> nn.Module
```

`apply_lora` 原地替换 `model` 中属性名属于 `target_modules` 的每个 `nn.Linear` 子模块（例如 `target_modules=["q_proj", "v_proj"]` 匹配 `layers.0.attn.q_proj`），冻结除 `lora_A` 和 `lora_B` 以外的所有参数，返回 `model`。

## 要求

- 初始化：`lora_B` 全为零，`lora_A` 非零，初始输出与原线性层一致。原线性层的权重和偏置 `requires_grad=False`。
- 前向：随机设置 $A$、$B$ 后输出等于上面的公式，支持任意前导维度。`delta_weight()` 等于 $\frac{\alpha}{r}BA$。
- `merge` 后 `base.weight` 等于 $W_0 + \frac{\alpha}{r}BA$，输出不变。`unmerge` 后恢复 $W_0$。重复调用不改变结果。
- `apply_lora` 只替换指定名字的线性层，可训练参数只剩 LoRA 参数，数量等于各层 $r(d_{in}+d_{out})$ 之和，替换后初始输出不变。
