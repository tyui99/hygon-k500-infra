"""Run once per isolated gfx928 device. Compare digests only for matching inputs."""

import hashlib
import json
from statistics import median

import torch

from matrix import Gfx928BMM, kernel, ops, time_us


class SmallTile:
    def __getitem__(self, grid):
        def launch(*args, **kw):
            batch, m, n, _ = args[3:7]
            tiles = batch * ((m + 63) // 64) * ((n + 63) // 64)
            kw.update(
                BLOCK_SIZE_M=64,
                BLOCK_SIZE_N=64,
                BLOCK_SIZE_K=32,
                num_warps=4,
                num_stages=1,
            )
            return kernel[(min(tiles, kw["NUM_SMS"]),)](*args, **kw)

        return launch


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def measure(a, b, layout):
    ref = torch.bmm(a.float(), b.float())
    results = {}
    timings = {"adapt": [], "small": []}
    try:
        for name, impl in (
            ("adapt", Gfx928BMM()),
            ("small", SmallTile()),
            ("small", SmallTile()),
            ("adapt", Gfx928BMM()),
        ):
            ops.bmm_kernel_persistent = impl
            fn = ops.bmm_batch_invariant
            out = fn(a, b)
            split = torch.cat([fn(x, y) for x, y in zip(a.split(1), b.split(1))])
            if not torch.isfinite(out).all() or not torch.equal(out, split):
                raise RuntimeError(f"{name}: nonfinite or batch-dependent result")
            if name in results and not torch.equal(out, results[name]):
                raise RuntimeError(f"{name}: repeat mismatch")
            results[name] = out
            timings[name].append(time_us(lambda: fn(a, b)))
    finally:
        ops.bmm_kernel_persistent = kernel
    record = dict(
        dtype=str(a.dtype),
        shape=[*a.shape, b.size(2)],
        layout=layout,
        inputs=[digest(a), digest(b)],
    )
    for name, out in results.items():
        record[name] = dict(
            sha256=digest(out),
            us=median(timings[name]),
            rel_l2=float((out.float() - ref).norm() / ref.norm()),
        )
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(
        0
    ).gcnArchName.startswith("gfx928"):
        raise RuntimeError("Expose one gfx928 device")
    gen = torch.Generator().manual_seed(9183)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for batch, m, k, n in [
            (8, 127, 64, 127),
            (2, 128, 64, 128),
            (8, 256, 256, 64),
            (4, 63, 65, 97),
        ]:
            a = torch.randn(batch, m, k, generator=gen).to("cuda", dtype)
            w = torch.randn(batch, n, k, generator=gen).to("cuda", dtype).mT
            pad = torch.empty(batch, k, n * 2, device=a.device, dtype=dtype)
            pad[..., ::2].copy_(w)
            for layout, b in (("C", w.contiguous()), ("T", w), ("S", pad[..., ::2])):
                measure(a, b, layout)
