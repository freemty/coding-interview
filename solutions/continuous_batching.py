from collections import deque
from dataclasses import dataclass


@dataclass
class Request:
    rid: int
    prompt_len: int
    max_new_tokens: int
    generated: int = 0

    @property
    def context_len(self):
        """当前占用的 KV 槽位数：prompt 加上已生成的 token。"""
        return self.prompt_len + self.generated


class Scheduler:
    def __init__(self, kv_budget, max_batch_size):
        """kv_budget: KV cache 总槽位数（以 token 计）；max_batch_size: 每步最多运行的请求数。"""
        self.kv_budget = kv_budget
        self.max_batch_size = max_batch_size
        self.waiting = deque()
        self.running = []
        self.finished = []
        self.num_preemptions = 0

    def add_request(self, req):
        if req.prompt_len + req.max_new_tokens > self.kv_budget:
            raise ValueError(f"请求 {req.rid} 即使独占显存也放不下")
        self.waiting.append(req)

    def kv_used(self):
        return sum(r.context_len for r in self.running)

    def running_ids(self):
        return [r.rid for r in self.running]

    def waiting_ids(self):
        return [r.rid for r in self.waiting]

    def has_unfinished(self):
        return bool(self.waiting or self.running)

    def step(self):
        """执行一次迭代，返回本步参与 decode 的请求编号（按 running 顺序）。"""
        # 1. 本步每个运行中的请求要多写一个 token；显存不够就抢占最晚加入的请求
        preempted = False
        while self.running and self.kv_used() + len(self.running) > self.kv_budget:
            victim = self.running.pop()
            self.waiting.appendleft(victim)
            self.num_preemptions += 1
            preempted = True
        # 2. 本步没有抢占时，按 FCFS 从队头准入
        if not preempted:
            while self.waiting and len(self.running) < self.max_batch_size:
                req = self.waiting[0]
                if self.kv_used() + len(self.running) + req.context_len + 1 > self.kv_budget:
                    break
                self.running.append(self.waiting.popleft())
        # 3. decode 一步，生成满 max_new_tokens 的请求结束并释放显存
        ran = self.running_ids()
        still = []
        for r in self.running:
            r.generated += 1
            if r.generated >= r.max_new_tokens:
                self.finished.append(r.rid)
            else:
                still.append(r)
        self.running = still
        return ran


if __name__ == "__main__":
    sched = Scheduler(kv_budget=10, max_batch_size=4)
    for rid, (p, n) in enumerate([(3, 4), (3, 4), (2, 2)]):
        sched.add_request(Request(rid, p, n))
    step = 0
    while sched.has_unfinished():
        ran = sched.step()
        step += 1
        print(f"step {step}: 运行 {ran}，KV 占用 {sched.kv_used()}，等待 {sched.waiting_ids()}")
    print("完成顺序:", sched.finished, "抢占次数:", sched.num_preemptions)
