import heapq


class TrieNode:
    __slots__ = ("children",)

    def __init__(self):
        self.children = {}


class Trie:
    """每个节点存一个 token 的前缀树。"""

    def __init__(self):
        self.root = TrieNode()
        self._num_nodes = 0

    def insert(self, tokens):
        """插入 token 序列，返回新建的节点数。"""
        node = self.root
        created = 0
        for t in tokens:
            child = node.children.get(t)
            if child is None:
                child = TrieNode()
                node.children[t] = child
                created += 1
            node = child
        self._num_nodes += created
        return created

    def match_prefix(self, tokens):
        """返回 tokens 与已插入序列的最长公共前缀长度。"""
        node = self.root
        n = 0
        for t in tokens:
            node = node.children.get(t)
            if node is None:
                break
            n += 1
        return n

    def num_nodes(self):
        return self._num_nodes


class RadixNode:
    __slots__ = ("key", "children", "parent", "last_access")

    def __init__(self, key, parent, last_access):
        self.key = key  # 边上的 token 元组
        self.children = {}  # 子节点首个 token -> 子节点
        self.parent = parent
        self.last_access = last_access


def _common_prefix(key, tokens, start):
    n = min(len(key), len(tokens) - start)
    i = 0
    while i < n and key[i] == tokens[start + i]:
        i += 1
    return i


class RadixTree:
    """压缩前缀树：一条边存一段 token，用于 prefix cache。"""

    def __init__(self):
        self.root = RadixNode((), None, 0)
        self.clock = 0
        self._total = 0

    def _split(self, node, k):
        """把 node 的边在第 k 个 token 处切开，返回新建的上半段节点。"""
        parent = node.parent
        upper = RadixNode(node.key[:k], parent, node.last_access)
        parent.children[upper.key[0]] = upper
        node.key = node.key[k:]
        node.parent = upper
        upper.children[node.key[0]] = node
        return upper

    def insert(self, tokens):
        """插入 token 序列，返回此前未缓存的 token 数。"""
        self.clock += 1
        node = self.root
        i = 0
        while i < len(tokens):
            child = node.children.get(tokens[i])
            if child is None:
                new = RadixNode(tuple(tokens[i:]), node, self.clock)
                node.children[tokens[i]] = new
                added = len(tokens) - i
                self._total += added
                return added
            k = _common_prefix(child.key, tokens, i)
            if k < len(child.key):
                child = self._split(child, k)
            child.last_access = self.clock
            node = child
            i += k
        return 0

    def match_prefix(self, tokens):
        """返回最长已缓存前缀的长度，并刷新路径上节点的访问时间。"""
        self.clock += 1
        node = self.root
        i = 0
        while i < len(tokens):
            child = node.children.get(tokens[i])
            if child is None:
                break
            k = _common_prefix(child.key, tokens, i)
            child.last_access = self.clock
            i += k
            if k < len(child.key):
                break
            node = child
        return i

    def evict(self, num_tokens):
        """按最久未访问优先淘汰叶子，直到释放至少 num_tokens 个 token 或树为空，返回释放数。"""
        heap = []
        seq = 0
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node is not self.root and not node.children:
                heap.append((node.last_access, seq, node))
                seq += 1
            stack.extend(node.children.values())
        heapq.heapify(heap)
        freed = 0
        while freed < num_tokens and heap:
            _, _, leaf = heapq.heappop(heap)
            parent = leaf.parent
            del parent.children[leaf.key[0]]
            freed += len(leaf.key)
            if parent is not self.root and not parent.children:
                heapq.heappush(heap, (parent.last_access, seq, parent))
                seq += 1
        self._total -= freed
        return freed

    def total_tokens(self):
        return self._total

    def num_nodes(self):
        count = 0
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            count += 1
            stack.extend(node.children.values())
        return count


if __name__ == "__main__":
    tree = RadixTree()
    print("新增:", tree.insert([1, 2, 3, 4]))  # 4
    print("新增:", tree.insert([1, 2, 5, 6]))  # 2
    print("新增:", tree.insert([7, 8, 9]))  # 3
    print("节点数:", tree.num_nodes())  # 4
    print("最长前缀:", tree.match_prefix([1, 2, 3, 4, 10]))  # 4
    print("释放:", tree.evict(1))  # 淘汰 [5, 6]，释放 2
    print("剩余 token:", tree.total_tokens())  # 7
    trie = Trie()
    trie.insert([1, 2, 3, 4])
    trie.insert([1, 2, 5, 6])
    print("Trie 节点数:", trie.num_nodes())  # 6
