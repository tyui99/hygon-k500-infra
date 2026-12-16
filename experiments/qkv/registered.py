"""Measure BF16 row sensitivity before and after SGLang's ATen registration."""

from statistics import median

import torch


def measure(x, w):
    out = torch.mm(x, w.T)
    for _ in range(4):
        torch.mm(x, w.T)
    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            torch.mm(x, w.T)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 10)
    if not torch.equal(out, torch.mm(x, w.T)):
        raise ValueError("fixed-shape repeat changed")
    if not out.isfinite().all():
        raise ValueError("non-finite projection")
    return out[:76], median(samples)


def compare(name, cases):
    for x, w in cases:
        short, t82 = measure(x[:82], w)
        long, t348 = measure(x, w)
        changed = (short != long).sum().item()
        print(f"{name} N={len(w)} changed={changed}/{short.numel()} "
              f"us82={t82:.2f} us348={t348:.2f}", flush=True)


def main():
    torch.manual_seed(9183)
    cases = []
    for n, k in [(6144, 4096), (4096, 1024)]:
        x = torch.randn(348, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device=x.device, dtype=x.dtype)
        cases.append((x, w))
    compare("native", cases)

    import sglang.srt.batch_invariant_ops.batch_invariant_ops as ops

    print("hits_deepgemm_enabled", ops._ENABLE_MM_DEEPGEMM, flush=True)
    calls = 0
    original = ops.mm_batch_invariant

    def counted(a, b):
        nonlocal calls
        calls += 1
        return original(a, b)

    ops.mm_batch_invariant = counted
    ops.enable_batch_invariant_mode()
    compare("registered", cases)
    print("hits", calls)
    if calls != 224:
        raise RuntimeError("unexpected ATen dispatch count")


if __name__ == "__main__":
    main()
