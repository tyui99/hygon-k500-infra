"""Compare identical leading rows of two BF16 QKV projections on one device."""

import torch


@torch.inference_mode()
def main():
    torch.manual_seed(9183)
    torch.backends.cuda.matmul.allow_tf32 = False
    changed = 0
    total = 0
    for _ in range(8):
        x = torch.randn(348, 4096, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(6144, 4096, device=x.device, dtype=x.dtype)
        short = torch.mm(x[:82], w.T)[:76]
        long = torch.mm(x, w.T)[:76]
        if not (short.isfinite().all() and long.isfinite().all()):
            raise ValueError("non-finite projection")
        changed += (short != long).sum().item()
        total += short.numel()
    print(f"torch={torch.__version__} changed={changed} total={total}")


if __name__ == "__main__":
    main()
