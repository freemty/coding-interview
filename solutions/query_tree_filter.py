import numpy as np

_CMP = {"==": np.equal, "!=": np.not_equal, "<": np.less, "<=": np.less_equal,
        ">": np.greater, ">=": np.greater_equal}


def _eval_leaf(node, table):
    col = table[node["col"]]
    cmp = node["cmp"]
    if cmp == "in":
        return np.isin(col, node["value"])
    if cmp not in _CMP:
        raise ValueError(f"未知比较符 {cmp!r}")
    return _CMP[cmp](col, node["value"])


def filter_rows(tree: dict, table: dict) -> np.ndarray:
    """显式栈后序遍历：结点第一次出栈时压回自己并压入子结点，第二次出栈时子结点的结果都已在值栈上。"""
    n = len(next(iter(table.values())))
    stack = [(tree, False)]
    values = []
    while stack:
        node, expanded = stack.pop()
        op = node["op"]
        if op == "cmp":
            values.append(_eval_leaf(node, table))
            continue
        if op not in ("and", "or", "not"):
            raise ValueError(f"未知结点类型 {op!r}")
        children = node["children"]
        if not expanded:
            stack.append((node, True))
            stack.extend((c, False) for c in reversed(children))
            continue
        k = len(children)
        args = values[len(values) - k:] if k else []
        del values[len(values) - k:]
        if op == "not":
            values.append(~args[0])
        elif op == "and":
            values.append(np.logical_and.reduce(args) if args else np.ones(n, dtype=bool))
        else:
            values.append(np.logical_or.reduce(args) if args else np.zeros(n, dtype=bool))
    return np.asarray(values[0], dtype=bool)


if __name__ == "__main__":
    table = {"a": np.array([1, 3, 5, 7]), "c": np.array([0, 1, 0, 1])}
    tree = {"op": "and", "children": [{"op": "cmp", "col": "a", "cmp": ">=", "value": 3},
                                      {"op": "not", "children": [{"op": "cmp", "col": "c", "cmp": "==", "value": 1}]}]}
    print(filter_rows(tree, table))
