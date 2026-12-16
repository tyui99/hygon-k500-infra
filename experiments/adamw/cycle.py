"""Single-device FLEURS spectral prediction proxy. Run from the staged audio directory."""

import time
from functools import lru_cache

import soundfile as sf
import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F


@triton.jit
def moments(V, D, P, G, M, alpha, beta, b, decay, scale, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(P + j, tl.load(P + j) * decay)
    g = tl.load(G + j)
    m = tl.load(M + j)
    tl.store(M + j, tl.fma(alpha, g - m, m))
    v = tl.fma(b, g * g, tl.load(V + j) * beta)
    tl.store(V + j, v)
    root = tl.sqrt(v.to(tl.float64)).to(tl.float32)
    tl.store(D + j, root / scale + 1e-8)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(1024, 6144, bias=False)
        self.down = nn.Linear(3072, 1024, bias=False)

    def forward(self, x):
        a, b = self.up(x).chunk(2, -1)
        return x + self.down(F.silu(a) * b)


@lru_cache(maxsize=16)
def frames(lang, i):
    audio, rate = sf.read(f"{lang}{i}.wav", dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise ValueError("expected 16 kHz mono")
    windows = torch.from_numpy(audio).unfold(0, 2048, 320)
    spectrum = torch.fft.rfft(windows * torch.hann_window(2048))
    return torch.log1p(spectrum.abs()[:, :1024])


@torch.no_grad()
def update(params, m, v, step):
    scale = (1 - 0.999**step) ** 0.5
    den = [torch.empty_like(w) for w in v]
    for p, first, second, d in zip(params, m, v, den):
        if any(not x.is_contiguous() or x.dtype != torch.float32
               or x.shape != p.shape or x.numel() % 512
               for x in (p, first, second, p.grad, d)):
            raise ValueError("expected contiguous FP32 matrices in complete blocks")
        moments[(p.numel() // 512,)](
            second, d, p, p.grad, first, 1 - 0.9, 0.999, 1 - 0.999,
            1 - 1e-4 * 0.01, scale, 512, enable_fp_fusion=False,
        )
    torch._foreach_addcdiv_(params, m, den, [-1e-4 / (1 - 0.9**step)] * len(v))


def run(seed, arm):
    if arm in (0, 1):
        frames.cache_clear()
    torch.cuda.synchronize()
    start = time.perf_counter()
    train = [frames(lang, i) for i in range(6) for lang in ("zh", "en")]
    held = [frames(lang, i) for i in (6, 7) for lang in ("zh", "en")]
    torch.manual_seed(seed)
    net = nn.Sequential(Block(), Block()).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, foreach=True, fused=False)
    offsets = [0]
    for t in train:
        offsets.append(offsets[-1] + len(t))
    starts = []
    for i in range(128 * 8):
        k = i % len(train)
        starts.append(offsets[k] + int(torch.randint(len(train[k]) - 72, (1,))))
    src = torch.cat(train).cuda()
    idx = torch.tensor(starts, device="cuda")[:, None] + torch.arange(72, device="cuda")
    data = src.index_select(0, idx.flatten()).view(128, 8, 72, 1024)
    valid = torch.cat([t[:-8] for t in held]).cuda()
    target = torch.cat([t[8:] for t in held]).cuda()
    torch.cuda.synchronize()
    params = list(net.parameters())
    initial = [p.detach().clone() for p in params]
    m, v = ([torch.zeros_like(p) for p in params] for _ in range(2))
    scores = []
    for i in range(128):
        if i == 8:
            torch.cuda.synchronize()
            warm = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.mse_loss(net(data[i, :, :64]), data[i, :, 8:])
        loss.backward()
        if arm in (1, 2):
            update(params, m, v, i + 1)
        else:
            opt.step()
        scores.append(loss.detach())
        if (i + 1) % 16 == 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                scores.append(F.mse_loss(net(valid), target))
    torch.cuda.synchronize()
    end = time.perf_counter()
    delta = torch.cat([(p.detach() - w).flatten() for p, w in zip(params, initial)])
    return torch.stack(scores).cpu(), delta.cpu(), (end - start) * 1000, (end - warm) * 1000 / 120


def main():
    torch.set_num_threads(1)
    print("seed,arm,cycle_ms,step_ms,max_relative_loss,relative_update_l2")
    for seed in (73, 6101, 6203, 6301, 6407):
        order = (0, 1, 2, 3) if seed < 6300 else (1, 0, 3, 2)
        for j, arm in enumerate((0, 1) if seed == 73 else order + order[::-1]):
            loss, delta, cycle, step = run(seed, arm)
            if j == 0:
                ref, initial = loss, delta
            dl = ((loss - ref).abs() / ref.abs().clamp_min(1e-12)).max()
            dw = (delta - initial).norm() / initial.norm()
            if not torch.isfinite(dl + dw) or dl != 0 or dw != 0:
                raise ValueError(f"trajectory mismatch at seed={seed} arm={arm}")
            if seed != 73:
                print(f"{seed},{arm},{cycle:.3f},{step:.3f},{dl.item()},{dw.item()}", flush=True)


if __name__ == "__main__":
    main()
