实现 CTC（Connectionist Temporal Classification）损失。

CTC 用于输入序列长、目标序列短、两者之间没有逐帧对齐标注的任务，例如语音识别。模型在每一帧输出 $C$ 个类别上的对数概率，其中一个类别是 blank，表示这一帧不输出字符。一条对齐路径 $\pi = (\pi_1, \dots, \pi_T)$ 为每一帧指定一个类别。映射 $\mathcal{B}$ 先合并路径中相邻的重复类别，再删掉所有 blank。例如 blank 记作 `-` 时，$\mathcal{B}(\texttt{a a - a b b}) = \texttt{a a b}$。目标序列 $y$ 的似然是所有满足 $\mathcal{B}(\pi) = y$ 的路径概率之和，损失是它的负对数：

$$
\ell = -\log \sum_{\pi:\ \mathcal{B}(\pi) = y}\ \prod_{t=1}^{T} p_t(\pi_t),
$$

其中 $T$ 是该样本的有效输入长度，$p_t(c)$ 是第 $t$ 帧类别 $c$ 的概率。路径数随 $T$ 指数增长，实现必须使用动态规划：在目标序列的首尾和相邻标签之间插入 blank，得到长度为 $2S+1$ 的扩展序列（$S$ 是目标长度），在扩展序列的状态上逐帧递推，所有计算在 log 空间进行。

没有任何合法路径时（例如输入长度小于目标长度加上相邻重复标签的个数），损失为 $+\infty$。目标长度为 0 时，唯一合法的路径是全 blank。

## 接口

```python
def ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, reduction="mean") -> torch.Tensor
```

- `log_probs`：形状 $(T, N, C)$，每一帧已经做过 `log_softmax`，$T$ 是最大输入长度，$N$ 是 batch 大小。
- `targets`：形状 $(N, S_{\max})$ 的 int64 张量，第 $n$ 行的前 `target_lengths[n]` 个元素是目标标签，其余位置是补齐值，取值任意。目标标签不等于 `blank`。
- `input_lengths`、`target_lengths`：形状 $(N,)$ 的 int64 张量，第 $n$ 个样本只使用前 `input_lengths[n]` 帧。
- 返回值：`reduction="none"` 时形状为 $(N,)$ 的逐样本损失。`"sum"` 时为总和。`"mean"` 时先把每个样本的损失除以 `max(target_lengths[n], 1)`，再对 batch 取平均。后两者是标量。

## 要求

- 三种 reduction 的损失与 `F.ctc_loss` 一致。测试的 batch 中输入长度和目标长度各不相同，包含连续重复标签和长度为 0 的目标。
- 在 $T=5$、$C=3$ 的小问题上，与枚举全部 $3^5$ 条路径求和的结果一致，目标包括 $[1]$、$[1,2]$、$[1,1]$、$[2,1,2]$。
- 输入只有 2 帧时，目标 $[1,1]$ 的损失为 $+\infty$，目标 $[1,2]$ 和 $[1]$ 的损失有限且与内置实现一致。
- `blank` 取最后一个类别时，结果与 `F.ctc_loss(blank=C-1)` 一致。
- 运行时不调用 `F.ctc_loss` 和 `torch.ctc_loss`。
