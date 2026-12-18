"""Two-card K500 communication diagnostics. Expose exactly two allocated DCUs."""
import argparse
import json
import math
import statistics
import time
from datetime import timedelta

import torch
import torch.distributed as dist

SIZES = (4, 4096, 65536, 1048576, 16777216, 67108864)


def emit(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)


def devices():
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Expose exactly two allocated devices")
    for index in range(2):
        prop = torch.cuda.get_device_properties(index)
        if not prop.gcnArchName.startswith("gfx928") or prop.multi_processor_count != 120:
            raise RuntimeError("Requires the validated gfx928/120 CU profile")
        emit(device=index, arch=prop.gcnArchName, cu=prop.multi_processor_count,
             memory_mib=prop.total_memory // (1024 * 1024))


def metrics(samples, byte_count):
    median = statistics.median(samples)
    return dict(median_us=median, p95_us=sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
                payload_gbs=byte_count / median / 1000, repeats=len(samples))


def timed(fn, synchronize, repeats):
    samples = []
    for i in range(repeats + 5):
        synchronize()
        begin = time.perf_counter()
        fn()
        synchronize()
        if i >= 5:
            samples.append((time.perf_counter() - begin) * 1e6)
    return samples


def copy_bench(repeats):
    def synchronize():
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

    for source, target in ((0, 1), (1, 0)):
        accessible = torch.cuda.can_device_access_peer(source, target)
        emit(source=source, target=target, peer_access=accessible)
        for size in SIZES:
            src = torch.arange(size // 4, dtype=torch.int32, device=f"cuda:{source}")
            dst = torch.empty_like(src, device=f"cuda:{target}")
            staging = torch.empty(size // 4, dtype=torch.int32, pin_memory=True)

            def device_copy():
                dst.copy_(src, non_blocking=True)

            def staged_copy():
                staging.copy_(src, non_blocking=True)
                torch.cuda.synchronize(source)
                dst.copy_(staging, non_blocking=True)

            for path, fn in (("device_copy", device_copy), ("host_staged", staged_copy)):
                samples = timed(fn, synchronize, repeats)
                src.add_(1)
                synchronize()
                fn()
                synchronize()
                if not torch.equal(src.cpu(), dst.cpu()):
                    raise RuntimeError(f"{path} data mismatch")
                emit(path=path, source=source, target=target, bytes=size,
                     **metrics(samples, size))


def collective_bench(local_rank, repeats):
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=90))
    try:
        if dist.get_world_size() != 2:
            raise RuntimeError("Requires two local ranks")
        rank = dist.get_rank()
        for dtype in (torch.float32, torch.bfloat16):
            for size in SIZES:
                tensor = torch.empty(size // dtype.itemsize, dtype=dtype, device="cuda")
                samples = []
                for i in range(repeats + 5):
                    tensor.fill_(rank + 1 + i % 2)
                    dist.barrier(device_ids=[local_rank])
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    dist.all_reduce(tensor)
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - begin) * 1e6
                    if not torch.all(tensor == 3 + 2 * (i % 2)).item():
                        raise RuntimeError("AllReduce data mismatch")
                    if i >= 5:
                        samples.append(elapsed)
                durations = torch.tensor(samples, dtype=torch.float64, device="cuda")
                dist.all_reduce(durations, op=dist.ReduceOp.MAX)
                if rank == 0:
                    emit(path="all_reduce", ranks=2, dtype=str(dtype), bytes=size,
                         **metrics(durations.cpu().tolist(), size))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("copy", "collective"))
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    devices()
    if args.mode == "copy":
        copy_bench(args.repeats)
    else:
        import os

        collective_bench(int(os.environ["LOCAL_RANK"]), args.repeats)
