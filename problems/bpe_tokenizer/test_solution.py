from pathlib import Path

import pytest

from solution import BPETokenizer

CORPUS = (Path(__file__).parent / "fixture_corpus.txt").read_text(encoding="utf-8")

# 参考答案在 fixture_corpus.txt 上训练得到的前 10 条 merge
CORPUS_FIRST_MERGES = [
    (101, 32), (32, 116), (104, 256), (115, 32), (101, 110),
    (101, 114), (257, 258), (116, 32), (105, 110), (101, 115),
]


def test_train_small_example():
    """在 "aaabdaaabac" 上训练：merge 顺序、新编号和同频对的取舍规则"""
    tok = BPETokenizer()
    tok.train("aaabdaaabac", 259)
    # (a, a) 出现 4 次；之后 (256, a) 和 (a, b) 都出现 2 次，取较小的对 (97, 98)
    assert tok.merges == [(97, 97), (97, 98), (256, 257)]
    assert tok.vocab_size == 259
    assert tok.vocab[256] == b"aa" and tok.vocab[257] == b"ab" and tok.vocab[258] == b"aaab"
    assert tok.encode("aaabdaaabac") == [258, 100, 258, 97, 99]


def test_train_overlap_and_early_stop():
    """重叠位置计数、从左到右不重叠替换；最高频次小于 2 时提前停止"""
    tok = BPETokenizer()
    tok.train("aaaaa", 300)
    # "aaaaa" 中 (a, a) 计 4 次 -> [256, 256, a]；(256, 256) 计 1 次，停止
    assert tok.merges == [(97, 97)]
    assert tok.encode("aaaaa") == [256, 256, 97]
    tok.train("abcd", 300)
    assert tok.merges == []
    assert tok.encode("abcd") == [97, 98, 99, 100]


def test_train_on_corpus():
    """在训练语料上训练：merge 序列确定，词表条目等于两个子 token 的字节拼接"""
    tok = BPETokenizer()
    tok.train(CORPUS, 320)
    assert len(tok.merges) == 64
    assert tok.vocab_size == 320
    assert tok.merges[:10] == CORPUS_FIRST_MERGES
    for i, (a, b) in enumerate(tok.merges):
        assert a < 256 + i and b < 256 + i, "merge 只能引用已存在的 token"
        assert tok.vocab[256 + i] == tok.vocab[a] + tok.vocab[b]
    ids = tok.encode(CORPUS)
    assert len(ids) < 0.65 * len(CORPUS.encode("utf-8")), "训练语料编码后应明显变短"
    assert tok.decode(ids) == CORPUS


def test_encode_applies_merges_by_rank():
    """encode 按 merge 的学习顺序（rank 从小到大）合并，与从左到右贪心不同"""
    tok = BPETokenizer(merges=[(98, 99), (97, 98)])  # "bc" -> 256, "ab" -> 257
    assert tok.encode("abc") == [97, 256]
    assert tok.encode("abab") == [257, 257]
    chain = BPETokenizer(merges=[(97, 97), (256, 256), (257, 97)])
    assert chain.encode("aaaa") == [257]
    assert chain.encode("aaaaa") == [258]
    assert chain.encode("aaaaaa") == [257, 256]
    assert chain.decode([257, 256]) == "aaaaaa"


@pytest.mark.parametrize("text", ["", "the server", "你好，世界", "emoji 🙂🚀 and café", "\x00\t\n"])
def test_byte_level_fallback_roundtrip(text):
    """byte-level 回退：训练语料没出现过的字符按 UTF-8 字节编码，decode(encode(s)) == s"""
    tok = BPETokenizer()
    tok.train(CORPUS, 300)
    ids = tok.encode(text)
    assert all(isinstance(i, int) and 0 <= i < tok.vocab_size for i in ids)
    assert tok.decode(ids) == text


def test_untrained_tokenizer_is_raw_bytes():
    """没有 merge 时 encode 返回 UTF-8 字节；非法字节序列 decode 成替换字符"""
    tok = BPETokenizer()
    assert tok.vocab_size == 256
    assert tok.encode("é🙂") == list("é🙂".encode("utf-8"))
    assert tok.decode([0xE4, 0xBD]) == "�"
    assert tok.decode(list("好".encode("utf-8"))) == "好"
