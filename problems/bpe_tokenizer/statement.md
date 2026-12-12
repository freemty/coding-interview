实现一个 byte-level 的 BPE（byte pair encoding）分词器，包括训练 merge 规则、编码和解码。

基础词表有 256 个 token，编号 $0$ 到 $255$ 的 token 对应同值的单个字节。第 $i$ 条 merge 规则 `merges[i] = (a, b)` 表示把相邻的 token `a` 和 token `b` 合并成编号为 $256 + i$ 的新 token，新 token 的字节串等于两个子 token 字节串的拼接。

训练过程如下。训练文本先转成 UTF-8 字节序列，每个字节是一个 token。每一轮统计当前序列中所有相邻 token 对的出现次数，重叠的位置也计数，例如 `"aaa"` 中的 `(a, a)` 计 2 次。出现次数最多的对成为新的 merge 规则。次数相同时取元组 `(a, b)` 较小的对。然后从左到右扫描序列，把这个对的所有不重叠出现替换成新 token。词表大小达到 `vocab_size`，或者出现次数最多的对不足 2 次时，训练停止。

编码把文本转成 UTF-8 字节序列，然后按 merge 规则的学习顺序合并：每一轮在当前序列的相邻对中找出学习顺序最早的 merge 规则，把它的所有不重叠出现从左到右替换成新 token，直到没有相邻对对应任何规则。训练文本中没有出现过的字符保持为原始字节，所以任何字符串都能编码。解码把各 token 的字节串拼接起来，按 UTF-8 转回字符串，非法的字节序列转成替换字符 `U+FFFD`。

训练语料是同目录下的 `fixture_corpus.txt`。

## 接口

```python
class BPETokenizer:
    merges: list[tuple[int, int]]  # merges[i] 合并成 token 256 + i
    vocab: dict[int, bytes]         # token 编号 -> 字节串，包含 0..255 和所有 merge 出的 token

    def __init__(self, merges=None): ...  # 用给定的 merge 规则构造，None 表示没有 merge
    @property
    def vocab_size(self) -> int: ...      # 256 + len(merges)
    def train(self, text: str, vocab_size: int) -> None: ...  # 覆盖已有的 merges 和 vocab
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...
```

## 要求

- 在 `"aaabdaaabac"` 上训练出的 merge 规则、词表和编码结果与上述定义一致，包括同频对的取舍规则。
- 训练时重叠的位置计数，替换时从左到右不重叠。最高频次小于 2 时提前停止。
- 在训练语料上训练到 320 个 token，merge 序列确定，`vocab[256 + i] == vocab[a] + vocab[b]`，编码后的长度小于原始字节数的 65%。
- `encode` 按 merge 规则的学习顺序合并，结果可能与从左到右贪心合并不同。多级 merge 能逐级合并。
- byte-level 回退：中文、emoji、控制字符和空串都满足 `decode(encode(s)) == s`，编码结果的每个编号都小于 `vocab_size`。
- 没有 merge 时 `encode` 返回 UTF-8 字节。`decode` 把非法字节序列转成替换字符。
