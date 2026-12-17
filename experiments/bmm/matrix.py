"""Isolated SGLang BMM diagnostic for gfx928. Run in a fresh process."""
import statistics
import torch
from sglang.srt.batch_invariant_ops import batch_invariant_ops as ops

kernel = ops.bmm_kernel_persistent


class Gfx928BMM:
    def __getitem__(self, grid):
        def launch(*args, **kw):
            if args[0].dtype in (torch.float16, torch.float32):
                kw.update(BLOCK_SIZE_K=32, num_stages=1)
            return kernel[grid](*args, **kw)
        return launch


def time_us(fn):
    samples = []
    for _ in range(6):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 50)
    return statistics.median(samples[1:])


def run(a, b, layout):
    key = (a.dtype, *a.shape, b.shape[-1], layout)
    native = torch.bmm(a, b)
    ref = a.float() @ b.float()
    print("native", *key, round(time_us(lambda: torch.bmm(a, b)), 2), flush=True)
    for label, impl in (("stock", kernel), ("adapt", Gfx928BMM())):
        ops.bmm_kernel_persistent = impl
        try:
            fn = lambda: ops.bmm_batch_invariant(a, b)
            result = fn()
            first = ops.bmm_batch_invariant(a[:1], b[:1])
            err = (result.float() - ref).norm() / ref.norm()
            print(label, *key, round(time_us(fn), 2), torch.equal(result[:1], first),
                  torch.isfinite(result).all().item(), float(err),
                  (result - native).abs().max().item(), flush=True)
        except Exception as exc:
            if type(exc).__name__ != "OutOfResources":
                raise
            print(label, *key, "OutOfResources", flush=True)
        finally:
            ops.bmm_kernel_persistent = kernel


if __name__ == "__main__":
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx928"):
        raise RuntimeError("This diagnostic is limited to gfx928")
    torch.manual_seed(9183)
    for dtype in (torch.bfloat16, torch.float32, torch.float16):
        for batch, m, k, n in [(8, 127, 64, 127), (2, 128, 64, 128),
                                (8, 256, 256, 64), (4, 63, 65, 97)]:
            x = torch.randn(batch, m, k, device="cuda", dtype=dtype)
            w = torch.randn(batch, n, k, device="cuda", dtype=dtype).mT
            padded = torch.empty(batch, k, n * 2, device=x.device, dtype=dtype)
            padded[..., ::2].copy_(w)
            for name, rhs in (("C", w.contiguous()), ("T", w), ("S", padded[..., ::2])):
                run(x, rhs, name)
