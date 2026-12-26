"""Measure reuse across passes of one immutable FLEURS feature pool."""

import argparse
import json
import time
from pathlib import Path

import torch

from whisper import backbone, features


def sequence(net, data, pairs, reuse, train):
    """One cold pass and three repeat passes. Keep every row and update in order."""
    if net.encoder.training or any(p.requires_grad for p in net.encoder.parameters()):
        raise ValueError("Reuse requires a frozen encoder in evaluation mode")
    saved = {}
    optimizer = torch.optim.AdamW(net.head.parameters(), lr=1e-5, foreach=True) if train else None
    measurements = []
    output = []
    clips, valid, labels = data
    calls = 0
    torch.cuda.reset_peak_memory_stats()
    for repeat in range(4):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for key, rows in enumerate(pairs):
            if train:
                optimizer.zero_grad(set_to_none=True)
            if key in saved:
                pooled = saved[key]
            else:
                x, mask = clips[rows], valid[rows]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    y = net.encoder(x).last_hidden_state
                    pooled = (y.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
                    del y
                calls += 1
                if reuse:
                    saved[key] = pooled
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net.head(pooled)
                if train:
                    loss = torch.nn.functional.cross_entropy(logits, labels[rows])
                else:
                    loss = None
            if train:
                loss.backward()
                optimizer.step()
            output.append((pooled.detach(), logits.detach(), None if loss is None else loss.detach()))
        torch.cuda.synchronize()
        measurements.append(1000 * (time.perf_counter() - start))
    peak = torch.cuda.max_memory_allocated()
    values = [v.cpu() for sample in output for v in sample if v is not None]
    if train:
        params = list(net.head.parameters())
        values += [p.detach().cpu() for p in params]
        values += [optimizer.state[p][key].cpu() for p in params for key in ("exp_avg", "exp_avg_sq")]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        rows = torch.tensor([6, 7, 14, 15], device="cuda")
        h = net.encoder(clips[rows]).last_hidden_state
        held = (h.float() * valid[rows, :, None]).sum(1) / valid[rows].sum(1, keepdim=True)
        scores = net.head(held)
        values += [scores.cpu(), torch.nn.functional.cross_entropy(scores, labels[rows]).cpu()]
    if not all(torch.isfinite(v).all() for v in values):
        raise FloatingPointError("Non-finite state")
    stats = dict(train=train, reuse=reuse, calls=calls, wall_ms=measurements, peak_bytes=peak,
                 stored_bytes=sum(v.numel() * v.element_size() for v in saved.values()))
    return stats, values


def measure(checkpoint):
    data = features()
    torch.manual_seed(6101)
    net = backbone(checkpoint)
    initial = {k: v.clone() for k, v in net.head.state_dict().items()}
    net.cuda().eval()
    net.encoder.requires_grad_(False)
    pairs = torch.tensor([[i, 8 + (5 * i + 1) % 6] for i in range(6)], device="cuda")
    torch.use_deterministic_algorithms(True)
    with torch.backends.cudnn.flags(deterministic=True, benchmark=False):
        for train in (True, False):
            reference = None
            net.head.train(train)
            with torch.set_grad_enabled(train):
                for index, reuse in enumerate((False, True, True, False)):
                    for warm in (True, False):
                        net.head.load_state_dict(initial)
                        net.head.zero_grad(set_to_none=True)
                        torch.manual_seed(6101)
                        stats, values = sequence(net, data, pairs, reuse, train)
                        if warm:
                            continue
                        if reference is None:
                            reference = values
                        mismatches = sum(not torch.equal(x, y) for x, y in zip(values, reference, strict=True))
                        print(json.dumps(dict(arm=index, **stats, mismatches=mismatches), allow_nan=False), flush=True)
                        if mismatches:
                            raise RuntimeError("Drift in features, scores, loss, parameters or moments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    measure(parser.parse_args().checkpoint)
