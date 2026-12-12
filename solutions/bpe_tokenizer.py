from collections import Counter


def get_pair_counts(ids):
    """统计相邻 token 对的出现次数，重叠的位置也计数（"aaa" 中 (a, a) 计 2 次）。"""
    return Counter(zip(ids, ids[1:]))


def merge_pair(ids, pair, new_id):
    """从左到右扫描，把不重叠出现的 pair 替换成 new_id。"""
    out = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges=None):
        """merges[i] = (a, b) 表示 token a 和 token b 合并成编号 256 + i 的新 token。"""
        self._set_merges(merges or [])

    def _set_merges(self, merges):
        self.merges = [tuple(p) for p in merges]
        self.ranks = {p: i for i, p in enumerate(self.merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    def train(self, text, vocab_size):
        if vocab_size < 256:
            raise ValueError("vocab_size 不能小于 256")
        ids = list(text.encode("utf-8"))
        merges = []
        while 256 + len(merges) < vocab_size:
            counts = get_pair_counts(ids)
            if not counts:
                break
            best = min(counts, key=lambda p: (-counts[p], p))
            if counts[best] < 2:
                break
            ids = merge_pair(ids, best, 256 + len(merges))
            merges.append(best)
        self._set_merges(merges)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            best = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            ids = merge_pair(ids, best, 256 + self.ranks[best])
        return ids

    def decode(self, ids):
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")


if __name__ == "__main__":
    tok = BPETokenizer()
    tok.train("aaabdaaabac", 259)
    print("merges:", tok.merges)
    print("encode:", tok.encode("aaabdaaabac"))
    text = "low lower lowest 你好 🙂"
    tok.train("low lower lowest newer wider " * 20, 300)
    ids = tok.encode(text)
    print("词表大小:", tok.vocab_size, "编码:", ids)
    print("解码往返一致:", tok.decode(ids) == text)
