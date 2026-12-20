"""Compare BF16 weight-gradient GEMMs with FP32 output on training operands."""
import json
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from cycle import Block, frames
from numerics import backward, difference
from train import prepare


def mixed_mm(a, b):
    return torch.mm(a, b, out_dtype=torch.float32)


class FP32WeightGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        with torch.autocast("cuda", enabled=False):
            xb, wb = x.to(torch.bfloat16), weight.to(torch.bfloat16)
            output = F.linear(xb, wb)
        ctx.save_for_backward(xb, wb)
        ctx.input_dtype = x.dtype
        return output

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        with torch.autocast("cuda", enabled=False):
            dy = dy.reshape(-1, weight.shape[0])
            dx = torch.mm(dy, weight).reshape(x.shape).to(ctx.input_dtype) if ctx.needs_input_grad[0] else None
            dw = mixed_mm(dy.T, x.reshape(-1, weight.shape[1]))
        return dx, dw


class FP32WeightGradBlock(Block):
    def forward(self, x):
        a, b = FP32WeightGrad.apply(x, self.up.weight).chunk(2, -1)
        return x + FP32WeightGrad.apply(F.silu(a) * b, self.down.weight)


def verify_candidate(rank, world):
    net, data, _, _ = prepare(6101, rank, world, 128, steps=1)
    candidate = nn.Sequential(FP32WeightGradBlock(), FP32WeightGradBlock()).cuda()
    candidate.load_state_dict(net.state_dict())
    x, target = data[0, :, :64], data[0, :, 8:]
    native = backward(net, x, target, trace=True)
    revised = backward(candidate, x, target)
    if not torch.equal(native[1], revised[1]) or not torch.equal(native[0], revised[0]):
        raise RuntimeError("FP32 weight-gradient candidate changed the fixed-shape forward")
    errors = []
    for capture, gradient in zip(native[3].values(), revised[2]):
        x, dy = capture["x"], capture["dy"]
        a = dy.reshape(-1, dy.shape[-1]).T
        b = x.to(torch.bfloat16).reshape(-1, x.shape[-1])
        errors.append(difference(mixed_mm(a, b), gradient)["relative_l2"])
    if not all(error <= 1e-4 for error in errors):
        raise RuntimeError(f"Candidate weight gradients differ from the isolated mixed GEMM: {errors}")
    return max(errors)


def measure(ops):
    samples = {name: [] for name in ops}
    for op in ops.values():
        for _ in range(3):
            op()
    torch.cuda.synchronize()
    names = list(ops)
    for order in (names, names[::-1], names, names[::-1]):
        for name in order:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            wall = time.perf_counter()
            begin.record()
            for _ in range(10):
                ops[name]()
            end.record()
            end.synchronize()
            samples[name].append((begin.elapsed_time(end) / 10,
                                  (time.perf_counter() - wall) * 100))
    return {name: dict(event_ms=statistics.median(x[0] for x in rows),
                       wall_ms=statistics.median(x[1] for x in rows))
            for name, rows in samples.items()}


def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one allocated card")
    prop = torch.cuda.get_device_properties(0)
    if not prop.gcnArchName.startswith("gfx928") or prop.multi_processor_count != 120:
        raise RuntimeError("Requires K500SM_AI")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for seed in (6101, 6301):
        frames.cache_clear()
        net, data, _, _ = prepare(seed, 0, 1, 128, steps=1)
        for batch in (128, 64):
            _, _, _, captured = backward(net, data[0, :batch, :64],
                                          data[0, :batch, 8:], trace=True)
            for name in ("0.up", "0.down"):
                x, dy = captured[name]["x"], captured[name]["dy"]
                a = dy.reshape(-1, dy.shape[-1]).T
                b = x.to(torch.bfloat16).reshape(-1, x.shape[-1])
                ops = {
                    "native": lambda: torch.mm(a, b).float(),
                    "mixed": lambda: mixed_mm(a, b),
                    "fp32": lambda: torch.mm(a.float(), b.float()),
                }
                ref = ops["fp32"]()
                errors = {mode: difference(ref, op()) for mode, op in ops.items()}
                times = measure(ops)
                for mode in ops:
                    print(json.dumps(dict(seed=seed, batch=batch, layer=name, mode=mode,
                                          **times[mode], **errors[mode])), flush=True)


if __name__ == "__main__":
    main()
