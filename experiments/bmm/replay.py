"""Single-stream graph replay of the adapted BMM. One static shape per graph."""

import argparse
from statistics import median
from time import perf_counter

import torch

from cross_card import SmallTile
from matrix import Gfx928BMM, kernel, ops


def elapsed_us(fn):
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(100):
        fn()
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1_000_000 / 100


def measure(a, b):
    fn = ops.bmm_batch_invariant
    x, y = a.clone(), b.clone()
    for _ in range(5):
        fn(x, y)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(x, y)

    def replay(left, right):
        x.copy_(left)
        y.copy_(right)
        graph.replay()
        return out.clone()

    first = replay(a, b)
    other = replay(-a, -b * 0.5)
    if not torch.equal(first, fn(a, b)) or not torch.equal(other, fn(-a, -b * 0.5)):
        raise RuntimeError("graph output changed or stale")
    paths = {
        "native": lambda: torch.bmm(a, b),
        "eager": lambda: fn(a, b),
        "copy_replay": lambda: replay(a, b),
        "static": graph.replay,
    }
    times = {name: [] for name in paths}
    for name in [*paths, *reversed(paths)] * 3:
        times[name].append(elapsed_us(paths[name]))
    print(
        a.dtype,
        *a.shape,
        b.size(2),
        {name: round(median(samples), 2) for name, samples in times.items()},
        flush=True,
    )


if __name__ == "__main__":
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(
        0
    ).gcnArchName.startswith("gfx928"):
        raise RuntimeError("Expose one gfx928 device")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--small", action="store_true", help="Use 64 by 64 output tiles"
    )
    args = parser.parse_args()
    torch.manual_seed(9183)
    ops.bmm_kernel_persistent = SmallTile() if args.small else Gfx928BMM()
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for batch, m, k, n in [(8, 127, 64, 127), (8, 256, 256, 64)]:
                    a = torch.randn(batch, m, k, device="cuda", dtype=dtype)
                    b = torch.randn(batch, k, n, device="cuda", dtype=dtype)
                    measure(a, b)
    finally:
        ops.bmm_kernel_persistent = kernel
