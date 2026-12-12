实现 RMSNorm 层。RMSNorm 写成 `nn.Module` 子类，和 `nn.RMSNorm` 一样自己持有可学习参数。

RMSNorm 是 LLaMA 等大模型使用的归一化层。它沿最后一维计算均方根，再用均方根去除输入。它不减均值，也没有偏置项。输入 $x$ 的形状为 $(\dots, D)$，其中 $D$ 是构造时给定的 `dim`：

$$
\mathrm{rms} = \sqrt{\frac{1}{D}\sum_{i=1}^{D} x_i^2 + \epsilon},\qquad
y_i = \gamma_i\,\frac{x_i}{\mathrm{rms}}
$$

公式中 $x_i$ 是最后一维的第 $i$ 个元素，$\gamma_i$ 是可学习参数 `weight` 的第 $i$ 个元素，$\epsilon$ 是构造时给定的 `eps`。$\epsilon$ 加在根号内部。`weight` 的形状为 $(D,)$，构造时初始化为全 1。

## 接口

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6)      # 创建可学习参数 weight，形状 (dim,)，初始值全 1
    def forward(self, x) -> torch.Tensor   # x: (..., dim)；输出形状与 x 相同
```

## 要求

- `RMSNorm` 继承 `nn.Module`。构造后只有一个参数 `weight`，类型为 `nn.Parameter`，形状为 `(dim,)`，初始值全 1。
- 复制同一组 `weight` 后，输出与 `nn.RMSNorm(dim, eps=1e-6)` 一致。`x` 可以是任意维数，只在最后一维上归一化。
- 不减均值。所有元素都等于同一正数的行，在 `eps=0` 时输出等于 `weight`。
- `eps` 加在根号内部，默认值为 1e-6。`eps` 取 0.5 和取默认值时，输出都与相同 `eps` 的 `nn.RMSNorm` 一致。单测用 `.double()` 把模块转为 float64 后对照。
- float32 输入的输出仍为 float32。
- 不调用 `F.rms_norm`、`torch.rms_norm`、`nn.RMSNorm`，也不继承 PyTorch 内置的归一化模块。
