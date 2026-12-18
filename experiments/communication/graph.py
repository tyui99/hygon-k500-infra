"""Measure whether a static TP-style AllReduce graph reduces dispatch overhead."""
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

from bench import devices, emit, metrics


def measure(rank, local_rank, size):
    source = torch.full((size // 2,), rank + 1, dtype=torch.bfloat16, device="cuda")
    buffer = torch.empty_like(source)

    def eager():
        buffer.copy_(source)
        dist.all_reduce(buffer)

    for _ in range(5):
        eager()
    torch.cuda.synchronize()
    dist.barrier(device_ids=[local_rank])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        eager()

    for path in (eager, graph.replay):
        for extra in (0, 1):
            source.fill_(rank + 1 + extra)
            path()
            torch.cuda.synchronize()
            if not torch.all(buffer == 3 + 2 * extra).item():
                raise RuntimeError("AllReduce output mismatch")
    samples = {"eager": [], "graph": []}
    for name, fn in [("eager", eager), ("graph", graph.replay),
                     ("graph", graph.replay), ("eager", eager)] * 5:
        dist.barrier(device_ids=[local_rank])
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        samples[name].append((time.perf_counter() - begin) * 1e6 / 20)
    for name, durations in samples.items():
        times = torch.tensor(durations, dtype=torch.float64, device="cuda")
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        if rank == 0:
            emit(path=name, ranks=2, dtype="torch.bfloat16", bytes=size,
                 **metrics(times.cpu().tolist(), size))


if __name__ == "__main__":
    devices()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        if dist.get_world_size() != 2:
            raise RuntimeError("Requires two local ranks")
        for size in (4096, 65536, 1048576):
            measure(dist.get_rank(), local_rank, size)
    finally:
        dist.destroy_process_group()
