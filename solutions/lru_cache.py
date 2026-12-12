class Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    def __init__(self, capacity):
        """capacity: 最多容纳的键值对个数，必须为正整数。"""
        if capacity <= 0:
            raise ValueError("capacity 必须为正整数")
        self.capacity = capacity
        self.map = {}
        # head 和 tail 是哨兵节点；head.next 是最近使用的节点，tail.prev 是最久未使用的节点
        self.head = Node()
        self.tail = Node()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _unlink(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node):
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node

    def get(self, key):
        node = self.map.get(key)
        if node is None:
            return -1
        self._unlink(node)
        self._push_front(node)
        return node.value

    def put(self, key, value):
        """写入键值对，返回被淘汰的键；没有淘汰时返回 None。"""
        node = self.map.get(key)
        if node is not None:
            node.value = value
            self._unlink(node)
            self._push_front(node)
            return None
        evicted = None
        if len(self.map) == self.capacity:
            lru = self.tail.prev
            self._unlink(lru)
            del self.map[lru.key]
            evicted = lru.key
        node = Node(key, value)
        self.map[key] = node
        self._push_front(node)
        return evicted

    def __len__(self):
        return len(self.map)

    def keys(self):
        """从最近使用到最久未使用的键列表。"""
        out = []
        node = self.head.next
        while node is not self.tail:
            out.append(node.key)
            node = node.next
        return out


if __name__ == "__main__":
    cache = LRUCache(2)
    cache.put(1, "a")
    cache.put(2, "b")
    print(cache.get(1))  # a
    print("淘汰:", cache.put(3, "c"))  # 淘汰 2
    print(cache.get(2))  # -1
    print("顺序:", cache.keys())  # [3, 1]
