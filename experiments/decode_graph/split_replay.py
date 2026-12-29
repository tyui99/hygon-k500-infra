"""One-row KV split replay for Triton grouped decode. No model or audio."""
import json
import math

import torch
from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd_grouped

B, L, H, KV, D, CAP = 8, 82, 16, 8, 128, 8


def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one allocated device")
    rng = torch.Generator().manual_seed(6101)

    def sample(*dims):
        return torch.randn(*dims, generator=rng).to(torch.bfloat16).cuda()

    q = sample(B, H, D)
    k = sample(B * L, KV, D)
    v = sample(B * L, KV, D)
    ptr = torch.arange(B + 1, dtype=torch.int32, device="cuda") * L
    idx = torch.arange(B * L, dtype=torch.int64, device="cuda")
    parts = torch.ones(B, dtype=torch.int32, device="cuda")
    buf = torch.empty((B, H, CAP, D), device="cuda", dtype=torch.float32)
    lse = torch.empty((B, H, CAP), device="cuda", dtype=torch.float32)
    out = torch.empty_like(q)

    def call(splits):
        parts[0] = splits
        buf.fill_(float("nan"))
        lse.fill_(float("nan"))
        out.fill_(float("nan"))
        decode_attention_fwd_grouped(
            q, k, v, out, ptr, idx, buf, lse, parts, CAP, 1 / math.sqrt(D), 1.0
        )
        y = buf[0, :, :splits].cpu().double()
        z = lse[0, :, :splits].cpu().double()
        if not (torch.isfinite(y).all() and torch.isfinite(z).all() and torch.isfinite(out).all()):
            raise RuntimeError("Nonfinite decode result")
        return out.cpu(), y, z

    def expand(t):
        return t[:L].cpu().double().repeat_interleave(H // KV, dim=1).transpose(0, 1)

    scores = (q[0].cpu().double()[:, None] * expand(k)).sum(-1) / math.sqrt(D)
    reference = (scores.softmax(-1).unsqueeze(-1) * expand(v)).sum(1)
    first, _, _ = call(1)
    for n in (1, 3, 2, 1):
        actual, y, z = call(n)
        again, y2, z2 = call(n)
        assert torch.equal(actual, again) and torch.equal(y, y2) and torch.equal(z, z2)
        assert torch.equal(actual[1:], first[1:])
        if n == 1:
            assert torch.equal(first, actual)
        row = actual[0]
        merge = (y * z.softmax(1).unsqueeze(-1)).sum(1).to(row.dtype)
        print(json.dumps(dict(
            splits=n, different=int(row.ne(first[0]).sum()),
            max_change=float((row.float() - first[0].float()).abs().max()),
            fp64_merge_ne=int(merge.ne(row).sum()),
            oracle_ne=int(row.ne(reference.to(row.dtype)).sum()),
            oracle_max_abs=float((row.double() - reference).abs().max()),
        )), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
