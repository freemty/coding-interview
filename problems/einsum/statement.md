用 `torch.einsum` 改写三种张量运算：缩放点积注意力、批量矩阵乘法和双线性变换。

**缩放点积注意力**。查询张量 $Q$ 的形状为 $(B, H, L_q, D)$，其中 $B$ 是 batch 大小，$H$ 是头数，$L_q$ 是查询长度，$D$ 是每个头的维度。键张量 $K$ 的形状为 $(B, H, L_k, D)$，值张量 $V$ 的形状为 $(B, H, L_k, D_v)$，其中 $L_k$ 是键的长度，$D_v$ 是值的维度。输出形状为 $(B, H, L_q, D_v)$：

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{D}}\right)V .
$$

softmax 沿 $L_k$ 维计算。可选参数 `mask` 是布尔张量，能广播到 $(B, H, L_q, L_k)$。`mask` 为 True 的位置参与注意力，为 False 的位置注意力权重为 0。

**批量矩阵乘法**。输入 $A$ 的形状为 $(\dots, N, K)$，输入 $B$ 的形状为 $(\dots, K, M)$，两者的批量维形状相同，批量维可以有零个、一个或多个。输出形状为 $(\dots, N, M)$，$C_{\dots nm} = \sum_k A_{\dots nk} B_{\dots km}$。

**双线性变换**。输入 $x_1$ 的形状为 $(\dots, \text{in}_1)$，$x_2$ 的形状为 $(\dots, \text{in}_2)$，两者的前导维形状相同。权重 $W$ 的形状为 $(\text{out}, \text{in}_1, \text{in}_2)$，可选偏置 $b$ 的形状为 $(\text{out},)$。输出形状为 $(\dots, \text{out})$，第 $o$ 个输出为

$$
y_o = \sum_{i}\sum_{j} x_{1,i}\, W_{oij}\, x_{2,j} + b_o .
$$

这一定义与 `torch.nn.functional.bilinear` 相同。

## 接口

```python
def attention(q, k, v, mask=None) -> torch.Tensor          # (B, H, Lq, Dv)
def batched_matmul(a, b) -> torch.Tensor                   # (..., N, M)
def bilinear(x1, x2, weight, bias=None) -> torch.Tensor    # (..., out)
```

## 要求

- `attention` 的输出与 `F.scaled_dot_product_attention` 一致，覆盖 $L_q \ne L_k$、$D_v \ne D$、因果 mask 和按 batch 的 padding mask。
- `batched_matmul` 的输出与 `torch.matmul` 一致，覆盖三维、四维输入和没有批量维的二维输入。
- `bilinear` 的输出与 `F.bilinear` 一致，覆盖带偏置、不带偏置和多个前导维。
- 源码检查：每个函数都调用 `torch.einsum`。函数体里不出现 `@` 运算符，也不调用 `matmul`、`bmm`、`mm`、`baddbmm`、`tensordot`、`F.linear`、`F.bilinear`、`F.scaled_dot_product_attention` 等现成的乘法算子。
- 源码检查：函数体里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`reduce` 或递归代替循环。被测函数调用的同文件辅助函数一并检查。
