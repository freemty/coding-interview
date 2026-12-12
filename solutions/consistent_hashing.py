import bisect
import hashlib


def hash64(data: bytes) -> int:
    """MD5 摘要的前 8 个字节按大端序解释成无符号整数。"""
    return int.from_bytes(hashlib.md5(data).digest()[:8], "big")


class ConsistentHashRouter:
    def __init__(self, nodes=(), vnodes=100, prefix_len=32):
        """nodes: 推理实例名；vnodes: 每个实例在环上的虚拟节点数；prefix_len: 路由时取的前缀 token 数。"""
        self.vnodes = vnodes
        self.prefix_len = prefix_len
        self._ring = []  # 按 (哈希值, 实例名) 升序排列
        self._nodes = set()
        for name in nodes:
            self.add_node(name)

    @property
    def nodes(self):
        return set(self._nodes)

    def add_node(self, name):
        if name in self._nodes:
            raise ValueError(f"实例 {name} 已存在")
        self._nodes.add(name)
        for i in range(self.vnodes):
            bisect.insort(self._ring, (hash64(f"{name}#{i}".encode()), name))

    def remove_node(self, name):
        if name not in self._nodes:
            raise KeyError(name)
        self._nodes.remove(name)
        self._ring = [p for p in self._ring if p[1] != name]

    def get_node(self, key: bytes) -> str:
        if not self._ring:
            raise RuntimeError("环上没有实例")
        h = hash64(key)
        idx = bisect.bisect_left(self._ring, (h, ""))
        if idx == len(self._ring):
            idx = 0
        return self._ring[idx][1]

    def route(self, tokens) -> str:
        key = ",".join(str(t) for t in tokens[: self.prefix_len]).encode()
        return self.get_node(key)


if __name__ == "__main__":
    router = ConsistentHashRouter(["gpu-0", "gpu-1", "gpu-2"], vnodes=100, prefix_len=4)
    system_prompt = [1, 15, 27, 99]
    print(router.route(system_prompt + [5, 6]), router.route(system_prompt + [7, 8, 9]))
    keys = [[i, i * 7 % 13, i % 5] for i in range(1000)]
    before = [router.route(k) for k in keys]
    router.add_node("gpu-3")
    after = [router.route(k) for k in keys]
    moved = sum(b != a for b, a in zip(before, after))
    print(f"新增实例后迁移比例 {moved / len(keys):.3f}，全部迁到 gpu-3:", all(a == "gpu-3" for b, a in zip(before, after) if b != a))
