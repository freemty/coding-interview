训练语料中的文档长短不一。把每条文档单独补齐到固定长度会在填充位置上浪费计算。Sequence packing 把多条短序列拼进同一行，每行长度固定为 `max_len`。拼接后每条序列的位置编号从 0 重新开始，注意力只在同一序列内部按因果顺序可见。

`first_fit_decreasing(lengths, max_len)` 用 first-fit decreasing 装箱算法决定每行放哪些序列。序列按长度降序依次处理，长度相同时下标小的先处理。每条序列放进第一个剩余容量足够的行，行按创建顺序排列。没有这样的行时新建一行。返回每行中的序列下标，行内下标按放入顺序排列。长度不在 $[1, \text{max\_len}]$ 范围内的序列抛出 `ValueError`。

`pack_sequences(seqs, max_len, pad_id=0)` 对 `seqs` 中各序列的长度调用 `first_fit_decreasing`，把每行的序列按行内顺序首尾相接，然后返回一个字典。设行数为 $B$，字典包含以下内容：

- `bins`：`first_fit_decreasing` 的结果。
- `input_ids`：形状为 $(B, \text{max\_len})$ 的 `torch.long` 张量，空位填 `pad_id`。
- `position_ids`：形状为 $(B, \text{max\_len})$ 的 `torch.long` 张量，每条序列内从 0 开始递增，空位为 0。
- `seq_index`：形状为 $(B, \text{max\_len})$ 的 `torch.long` 张量，每个位置所属序列在 `seqs` 中的下标，空位为 $-1$。
- `attention_mask`：形状为 $(B, \text{max\_len}, \text{max\_len})$ 的 `torch.bool` 张量。第 $b$ 行中位置 $i$ 能看到位置 $j$（值为 `True`），当且仅当两个位置属于同一条序列并且 $j \le i$。空位所在的行和列全为 `False`。

## 接口

```python
def first_fit_decreasing(lengths: list[int], max_len: int) -> list[list[int]]: ...
def pack_sequences(seqs: list[list[int]], max_len: int, pad_id: int = 0) -> dict: ...
```

## 要求

- `first_fit_decreasing([5, 3, 7, 2, 4, 6, 1], 10) == [[2, 1], [5, 4], [0, 3, 6]]`，空输入返回空列表。
- 长度 `[2, 2, 2, 8, 8, 8]`、`max_len=10` 时只用 3 行。
- 随机长度下每条序列恰好出现一次，每行总长不超过 `max_len`，结果与上述放置规则一致。超长序列抛出 `ValueError`。
- `input_ids`、`position_ids`、`seq_index` 的形状、类型和内容与定义一致。
- `attention_mask` 等于逐序列的块对角因果掩码。
- 用 `attention_mask` 对打包结果做一次 `F.scaled_dot_product_attention`，每条序列位置上的输出与该序列单独做因果注意力的结果一致。
