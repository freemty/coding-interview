import torch


def first_fit_decreasing(lengths, max_len):
    """按长度降序（长度相同按下标升序）依次放入第一个放得下的箱子，返回每个箱子里的序列下标。"""
    for n in lengths:
        if n <= 0 or n > max_len:
            raise ValueError(f"序列长度 {n} 不在 [1, {max_len}] 范围内")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    bins, remaining = [], []
    for i in order:
        for b in range(len(bins)):
            if remaining[b] >= lengths[i]:
                bins[b].append(i)
                remaining[b] -= lengths[i]
                break
        else:
            bins.append([i])
            remaining.append(max_len - lengths[i])
    return bins


def pack_sequences(seqs, max_len, pad_id=0):
    """把若干 token 序列装进长度为 max_len 的行。

    返回字典：
      bins: first_fit_decreasing 的结果
      input_ids: (num_bins, max_len) int64，空位填 pad_id
      position_ids: (num_bins, max_len) int64，每条序列从 0 开始，空位为 0
      seq_index: (num_bins, max_len) int64，每个位置所属原序列的下标，空位为 -1
      attention_mask: (num_bins, max_len, max_len) bool，同一序列内的因果掩码，True 表示可见
    """
    bins = first_fit_decreasing([len(s) for s in seqs], max_len)
    B = len(bins)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    position_ids = torch.zeros(B, max_len, dtype=torch.long)
    seq_index = torch.full((B, max_len), -1, dtype=torch.long)
    attention_mask = torch.zeros(B, max_len, max_len, dtype=torch.bool)
    for b, idxs in enumerate(bins):
        off = 0
        for i in idxs:
            n = len(seqs[i])
            input_ids[b, off : off + n] = torch.tensor(seqs[i], dtype=torch.long)
            position_ids[b, off : off + n] = torch.arange(n)
            seq_index[b, off : off + n] = i
            attention_mask[b, off : off + n, off : off + n] = torch.ones(n, n, dtype=torch.bool).tril()
            off += n
    return {
        "bins": bins,
        "input_ids": input_ids,
        "position_ids": position_ids,
        "seq_index": seq_index,
        "attention_mask": attention_mask,
    }


if __name__ == "__main__":
    print(first_fit_decreasing([5, 3, 7, 2, 4, 6, 1], 10))  # [[2, 1], [5, 4], [0, 3, 6]]
    seqs = [[11, 12, 13], [21, 22], [31, 32, 33, 34]]
    out = pack_sequences(seqs, max_len=6, pad_id=0)
    print("bins:", out["bins"])
    print("input_ids:\n", out["input_ids"])
    print("position_ids:\n", out["position_ids"])
    print("第 0 行的 attention mask:\n", out["attention_mask"][0].int())
