"""K500 ASR benchmark only: fixed betas, epsilon and decay, no skipped gradients."""
import torch
import triton
import triton.language as tl


@triton.jit
def moments(V, D, P, G, M, alpha, beta, b, decay, scale, n, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    ok = j < n
    tl.store(P + j, tl.load(P + j, ok, 0.) * decay, ok)
    g = tl.load(G + j, ok, 0.)
    m = tl.load(M + j, ok, 0.)
    tl.store(M + j, tl.fma(alpha, g - m, m), ok)
    v = tl.fma(b, g * g, tl.load(V + j, ok, 0.) * beta)
    tl.store(V + j, v, ok)
    # Match the K500 foreach rounding path before the FP32 bias correction.
    root = tl.sqrt(v.to(tl.float64)).to(tl.float32)
    tl.store(D + j, root / scale + 1e-8, ok)


class MatchedAdamW:
    """Fixed FP32 AdamW for the ASR experiment. Keep the native final addcdiv."""

    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = lr
        self.steps = 0
        self.first = [torch.zeros_like(p) for p in self.params]
        self.second = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self, set_to_none=True):
        if not set_to_none:
            raise ValueError("Expected set_to_none=True")
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for p in self.params:
            if (p.grad is None or p.dtype != torch.float32 or not p.is_contiguous()
                    or not p.grad.is_contiguous()):
                raise ValueError("Expected contiguous FP32 parameters and gradients")
        self.steps += 1
        scale = (1 - 0.999**self.steps) ** 0.5
        denom = [torch.empty_like(v) for v in self.second]
        for p, m, v, d in zip(self.params, self.first, self.second, denom):
            moments[(triton.cdiv(p.numel(), 512),)](
                v, d, p, p.grad, m, 1 - 0.9, 0.999, 1 - 0.999,
                1 - self.lr * 0.01, scale, p.numel(), 512, enable_fp_fusion=False,
            )
        rate = -self.lr / (1 - 0.9**self.steps)
        torch._foreach_addcdiv_(self.params, self.first, denom, [rate] * len(self.params))
