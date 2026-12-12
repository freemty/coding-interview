import random
from collections import Counter

import pytest

from solution import Request, Scheduler


def _run(sched, limit=10_000):
    trace = []
    while sched.has_unfinished():
        trace.append(sched.step())
        assert len(trace) < limit, "调度没有进展"
    return trace


def test_request_context_len():
    """Request 的 context_len 等于 prompt 长度加已生成的 token 数"""
    r = Request(rid=7, prompt_len=5, max_new_tokens=3)
    assert r.generated == 0 and r.context_len == 5
    r.generated = 2
    assert r.context_len == 7
    sched = Scheduler(kv_budget=8, max_batch_size=2)
    with pytest.raises(ValueError):
        sched.add_request(Request(0, prompt_len=6, max_new_tokens=3))
    assert sched.step() == []


def test_fcfs_admission_and_batch_limit():
    """按到达顺序准入，不越过队头请求；同时运行的请求数不超过 max_batch_size"""
    sched = Scheduler(kv_budget=100, max_batch_size=2)
    for rid in range(4):
        sched.add_request(Request(rid, prompt_len=2, max_new_tokens=2))
    assert sched.step() == [0, 1]
    assert sched.waiting_ids() == [2, 3]
    assert sched.step() == [0, 1]
    assert sched.finished == [0, 1]
    assert sched.step() == [2, 3]
    blocked = Scheduler(kv_budget=10, max_batch_size=8)
    blocked.add_request(Request(0, prompt_len=4, max_new_tokens=2))
    blocked.add_request(Request(1, prompt_len=6, max_new_tokens=1))  # 放不下，挡住后面的请求
    blocked.add_request(Request(2, prompt_len=1, max_new_tokens=1))
    assert blocked.step() == [0]
    assert blocked.waiting_ids() == [1, 2]


def test_kv_budget_accounting():
    """准入时为本步要生成的 token 预留一个槽位；完成的请求立即释放显存"""
    sched = Scheduler(kv_budget=10, max_batch_size=4)
    sched.add_request(Request(0, prompt_len=4, max_new_tokens=3))
    sched.add_request(Request(1, prompt_len=4, max_new_tokens=1))
    sched.add_request(Request(2, prompt_len=1, max_new_tokens=1))
    assert sched.step() == [0, 1]  # 5 + 5 = 10 个槽位，请求 2 需要 2 个，放不下
    assert sched.kv_used() == 5  # 请求 1 完成后释放
    assert sched.finished == [1]
    assert sched.step() == [0, 2]
    assert sched.kv_used() == 6
    assert sched.step() == [0]
    assert sched.kv_used() == 0 and sched.finished == [1, 2, 0]


def test_preemption_trace():
    """显存不够时抢占最晚加入的请求，放回队头，重新准入时按 prompt 加已生成 token 重算"""
    sched = Scheduler(kv_budget=10, max_batch_size=4)
    for rid, (p, n) in enumerate([(3, 4), (3, 4), (2, 2)]):
        sched.add_request(Request(rid, p, n))
    trace = []
    used = []
    while sched.has_unfinished():
        trace.append(sched.step())
        used.append(sched.kv_used())
    assert trace == [[0, 1], [0, 1], [0], [0], [1, 2], [1], [2]]
    assert used == [8, 10, 6, 0, 9, 0, 0]
    assert sched.finished == [0, 1, 2]
    assert sched.num_preemptions == 2


def test_no_admission_in_preemption_step():
    """发生抢占的那一步不准入新请求，被抢占的请求排在原有等待请求之前"""
    sched = Scheduler(kv_budget=6, max_batch_size=4)
    sched.add_request(Request(0, prompt_len=2, max_new_tokens=4))
    sched.add_request(Request(1, prompt_len=2, max_new_tokens=4))
    assert sched.step() == [0, 1]
    sched.add_request(Request(2, prompt_len=1, max_new_tokens=1))
    assert sched.step() == [0]  # 3 + 3 + 2 > 6，抢占请求 1
    assert sched.waiting_ids() == [1, 2]
    assert sched.num_preemptions == 1


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_workload_invariants(seed):
    """随机到达的负载：显存和 batch 上限始终满足，每个请求恰好生成 max_new_tokens 个 token"""
    rng = random.Random(seed)
    budget, max_bs = 64, 6
    sched = Scheduler(kv_budget=budget, max_batch_size=max_bs)
    reqs = [Request(i, rng.randrange(1, 30), rng.randrange(1, 30)) for i in range(40)]
    reqs = [r for r in reqs if r.prompt_len + r.max_new_tokens <= budget]
    pending = list(reqs)
    counts = Counter()
    steps = 0
    while pending or sched.has_unfinished():
        for _ in range(rng.randrange(0, 3)):
            if pending:
                sched.add_request(pending.pop(0))
        ran = sched.step()
        steps += 1
        assert steps < 5000
        assert len(ran) <= max_bs
        assert len(set(ran)) == len(ran)
        assert sched.kv_used() <= budget
        assert len(sched.running_ids()) <= max_bs
        counts.update(ran)
    assert sorted(sched.finished) == [r.rid for r in reqs]
    for r in reqs:
        assert counts[r.rid] == r.max_new_tokens
        assert r.generated == r.max_new_tokens
