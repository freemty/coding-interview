import random

import pytest
import torch
import torch.nn.functional as F

from solution import first_fit_decreasing, pack_sequences


def _ref_ffd(lengths, max_len):
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    bins, rem = [], []
    for i in order:
        for b in range(len(bins)):
            if rem[b] >= lengths[i]:
                bins[b].append(i)
                rem[b] -= lengths[i]
                break
        else:
            bins.append([i])
            rem.append(max_len - lengths[i])
    return bins


def _random_seqs(rng, count, max_len):
    return [[rng.randrange(1, 1000) for _ in range(rng.randrange(1, max_len + 1))] for _ in range(count)]


def test_ffd_known_case():
    """first-fit decreasing：按长度降序、相同长度按下标升序，放进第一个放得下的箱子"""
    assert first_fit_decreasing([5, 3, 7, 2, 4, 6, 1], 10) == [[2, 1], [5, 4], [0, 3, 6]]
    assert first_fit_decreasing([4, 4, 4], 4) == [[0], [1], [2]]
    assert first_fit_decreasing([], 8) == []


def test_ffd_beats_arrival_order():
    """按长度降序装箱比按到达顺序 first-fit 用的箱子少"""
    bins = first_fit_decreasing([2, 2, 2, 8, 8, 8], 10)
    assert len(bins) == 3
    assert sorted(sorted(b) for b in bins) == [[0, 3], [1, 4], [2, 5]]


def test_ffd_random_valid_and_deterministic():
    """随机长度：每条序列恰好出现一次，每个箱子不超过 max_len，结果与规定的放置规则一致"""
    rng = random.Random(0)
    for _ in range(50):
        max_len = rng.choice([16, 32, 64])
        lengths = [rng.randrange(1, max_len + 1) for _ in range(rng.randrange(1, 40))]
        bins = first_fit_decreasing(lengths, max_len)
        assert sorted(i for b in bins for i in b) == list(range(len(lengths)))
        assert all(sum(lengths[i] for i in b) <= max_len for b in bins)
        assert bins == _ref_ffd(lengths, max_len)
    with pytest.raises(ValueError):
        first_fit_decreasing([3, 9], 8)


def test_packed_tensors():
    """input_ids 按箱内顺序拼接并用 pad_id 补齐，position_ids 在每条序列开头归零"""
    seqs = [[11, 12, 13], [21, 22], [31, 32, 33, 34]]
    out = pack_sequences(seqs, max_len=6, pad_id=-1)
    assert out["bins"] == [[2, 1], [0]]
    for name in ["input_ids", "position_ids", "seq_index"]:
        assert out[name].dtype == torch.long and out[name].shape == (2, 6), name
    assert out["input_ids"].tolist() == [[31, 32, 33, 34, 21, 22], [11, 12, 13, -1, -1, -1]]
    assert out["position_ids"].tolist() == [[0, 1, 2, 3, 0, 1], [0, 1, 2, 0, 0, 0]]
    assert out["seq_index"].tolist() == [[2, 2, 2, 2, 1, 1], [0, 0, 0, -1, -1, -1]]


def test_attention_mask_block_causal():
    """attention_mask 是逐序列的块对角因果掩码，跨序列和填充位置不可见"""
    rng = random.Random(1)
    seqs = _random_seqs(rng, 20, 12)
    out = pack_sequences(seqs, max_len=24)
    mask, sid = out["attention_mask"], out["seq_index"]
    assert mask.dtype == torch.bool and mask.shape == (len(out["bins"]), 24, 24)
    L = 24
    i = torch.arange(L).view(L, 1)
    j = torch.arange(L).view(1, L)
    same = (sid.unsqueeze(2) == sid.unsqueeze(1)) & (sid.unsqueeze(2) >= 0)
    expected = same & (j <= i)
    assert torch.equal(mask, expected)
    for b, idxs in enumerate(out["bins"]):
        flat = [t for k in idxs for t in seqs[k]]
        assert out["input_ids"][b, : len(flat)].tolist() == flat


def test_packed_attention_equals_separate():
    """打包后做一次带掩码的注意力，结果与每条序列单独做因果注意力一致"""
    torch.manual_seed(0)
    rng = random.Random(2)
    seqs = _random_seqs(rng, 9, 10)
    out = pack_sequences(seqs, max_len=16)
    d = 8
    tok_emb = torch.randn(1000, d, dtype=torch.float64)
    pos_emb = torch.randn(16, d, dtype=torch.float64)
    wq, wk, wv = (torch.randn(d, d, dtype=torch.float64) for _ in range(3))

    def attend(x, mask=None, causal=False):
        return F.scaled_dot_product_attention(x @ wq, x @ wk, x @ wv, attn_mask=mask, is_causal=causal)

    x = tok_emb[out["input_ids"]] + pos_emb[out["position_ids"]]
    packed = attend(x, mask=out["attention_mask"])
    for k, s in enumerate(seqs):
        xs = tok_emb[torch.tensor(s)] + pos_emb[torch.arange(len(s))]
        ref = attend(xs.unsqueeze(0), causal=True)[0]
        b = next(b for b, idxs in enumerate(out["bins"]) if k in idxs)
        pos = (out["seq_index"][b] == k).nonzero().flatten()
        torch.testing.assert_close(packed[b, pos], ref)
