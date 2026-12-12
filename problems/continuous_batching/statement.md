实现一个 continuous batching 调度器的离散时间模拟。推理服务每一步（一次迭代）让运行中的每个请求生成一个 token。调度器在每一步之间决定哪些请求进入或退出运行批次。

每个请求有编号 `rid`、prompt 长度 `prompt_len` 和要生成的 token 数 `max_new_tokens`，`generated` 记录已生成的 token 数，初值为 0。请求的上下文长度 `context_len` 等于 `prompt_len + generated`。运行中的请求占用的 KV 槽位数等于它的上下文长度，`kv_used()` 返回所有运行中请求的上下文长度之和。KV 槽位总数为 `kv_budget`，同时运行的请求数不超过 `max_batch_size`。

调度器维护等待队列 waiting 和运行列表 running，running 按加入的先后排列。`add_request` 把请求放到 waiting 的队尾。如果请求独占全部槽位也放不下，即 `prompt_len + max_new_tokens > kv_budget`，则抛出 `ValueError`。`step()` 依次执行三个阶段：

1. 抢占。本步每个运行中的请求都要多写一个 token，所以需要 `kv_used() + len(running)` 个槽位。槽位不够时，把 running 中最后加入的请求移出，放到 waiting 的队头，释放它的全部槽位，它的 `generated` 保持不变。重复这一操作，直到槽位足够。
2. 准入。本步没有发生抢占时，按 waiting 的顺序从队头开始准入。队头请求准入后，本步结束时所有运行中请求的槽位占用为 `kv_used() + len(running) + context_len + 1`。这个值不超过 `kv_budget` 并且运行请求数小于 `max_batch_size` 时，队头请求加入 running 的末尾。否则停止准入，不跳过队头请求。被抢占后重新准入的请求需要为 prompt 和已生成的 token 重新计算 KV，所以它的 `context_len` 包含已生成的 token。
3. 生成。running 中的每个请求 `generated` 加 1。达到 `max_new_tokens` 的请求按 running 中的顺序追加到 `finished`，并从 running 中移除。

`step()` 返回本步参与生成的请求编号，按 running 中的顺序排列。没有请求时返回空列表。

## 接口

```python
class Request:
    def __init__(self, rid: int, prompt_len: int, max_new_tokens: int): ...  # generated 初值为 0
    rid: int
    prompt_len: int
    max_new_tokens: int
    generated: int
    @property
    def context_len(self) -> int: ...

class Scheduler:
    finished: list[int]      # 完成的请求编号，按完成顺序
    num_preemptions: int     # 累计抢占次数

    def __init__(self, kv_budget: int, max_batch_size: int): ...
    def add_request(self, req: Request) -> None: ...
    def step(self) -> list[int]: ...
    def kv_used(self) -> int: ...
    def running_ids(self) -> list[int]: ...
    def waiting_ids(self) -> list[int]: ...
    def has_unfinished(self) -> bool: ...  # waiting 或 running 非空
```

## 要求

- `context_len` 等于 `prompt_len + generated`。放不下的请求在 `add_request` 时抛出 `ValueError`。空调度器的 `step()` 返回空列表。
- 按到达顺序准入，不越过放不下的队头请求。运行请求数不超过 `max_batch_size`。
- 准入时为本步要生成的 token 预留槽位，完成的请求在本步结束时释放槽位。
- 抢占最晚加入的请求并放回 waiting 的队头，重新准入时按 `prompt_len + generated` 计算槽位。手算的抢占场景中每步运行的请求、`kv_used()`、完成顺序和抢占次数都与上述规则一致。
- 发生抢占的那一步不准入请求。
- 随机到达的负载下，每步结束后 `kv_used() <= kv_budget`，每步运行的请求数不超过 `max_batch_size`，每个请求恰好参与 `max_new_tokens` 步并最终完成。
