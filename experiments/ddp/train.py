"""Fixed-global-batch DDP comparison using the published spectral training proxy."""
import argparse
import json
import os
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from cycle import Block, frames, update

STEPS = 128
GLOBAL_BATCH = 8


def sync(world):
    torch.cuda.synchronize()
    if world > 1:
        dist.barrier(device_ids=[torch.cuda.current_device()])


def prepare(seed, rank, world, global_batch, steps=STEPS, block_type=Block):
    train = [frames(lang, i) for i in range(6) for lang in ("zh", "en")]
    held = [frames(lang, i) for i in (6, 7) for lang in ("zh", "en")]
    torch.manual_seed(seed)
    net = nn.Sequential(block_type(), block_type()).cuda()
    offsets = [0]
    for tensor in train:
        offsets.append(offsets[-1] + len(tensor))
    starts = []
    for index in range(steps * global_batch):
        k = index % len(train)
        starts.append(offsets[k] + int(torch.randint(len(train[k]) - 72, (1,))))
    src = torch.cat(train).cuda()
    local_batch = global_batch // world
    indices = (torch.tensor(starts, device="cuda").view(steps, global_batch)
               [:, rank * local_batch:(rank + 1) * local_batch])
    indices = indices[..., None] + torch.arange(72, device="cuda")
    data = src.index_select(0, indices.flatten()).view(steps, local_batch, 72, 1024)
    valid = torch.cat([t[:-8] for t in held]).cuda()
    target = torch.cat([t[8:] for t in held]).cuda()
    return net, data, valid, target


def accumulated_backward(model, batch, microbatch, world):
    chunks = batch.split(microbatch)
    losses = []
    for index, part in enumerate(chunks):
        # DDP needs a single collective after the last local microbatch.
        context = model.no_sync() if world > 1 and index < len(chunks) - 1 else nullcontext()
        with context:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.mse_loss(model(part[:, :64]), part[:, 8:])
            (loss / len(chunks)).backward()
        losses.append(loss.detach())
    return torch.stack(losses).mean()


def run(seed, fused, bucket_mb, rank, world, global_batch, microbatch=None, block_type=Block):
    local_batch = global_batch // world
    if microbatch is not None and (microbatch <= 0 or local_batch % microbatch):
        raise ValueError("microbatch must divide the local batch")
    frames.cache_clear()
    sync(world)
    start = time.perf_counter()
    net, data, valid, target = prepare(seed, rank, world, global_batch, block_type=block_type)
    params = list(net.parameters())
    initial = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=1e-4, foreach=True, fused=False)
    if fused:
        moment1, moment2 = ([torch.zeros_like(p) for p in params] for _ in range(2))
    if world > 1:
        model = DistributedDataParallel(
            net, device_ids=[torch.cuda.current_device()], bucket_cap_mb=bucket_mb,
            gradient_as_bucket_view=True, broadcast_buffers=False,
        )
    else:
        model = net
    losses, validations = [], []
    for step in range(STEPS):
        if step == 8:
            sync(world)
            steady = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if microbatch is not None and microbatch < local_batch:
            loss = accumulated_backward(model, data[step], microbatch, world)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.mse_loss(model(data[step, :, :64]), data[step, :, 8:])
            loss.backward()
        if fused:
            update(params, moment1, moment2, step + 1)
        else:
            optimizer.step()
        losses.append(loss.detach())
        if rank == 0 and (step + 1) % 16 == 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                validations.append(F.mse_loss(net(valid), target))
    torch.cuda.synchronize()
    end = time.perf_counter()
    timing = torch.tensor([(end - start) * 1000, (end - steady) * 1000 / 120],
                          device="cuda", dtype=torch.float64)
    scores = torch.stack(losses)
    if world > 1:
        dist.all_reduce(timing, op=dist.ReduceOp.MAX)
        dist.all_reduce(scores)
        scores /= world
        diagnostics = model._get_ddp_logging_data()
        # Compare parameters between ranks before collecting the result.
        for param in params:
            copy = param.detach().clone()
            dist.broadcast(copy, src=0)
            if not torch.equal(param.detach(), copy):
                raise RuntimeError("DDP parameters differ across ranks")
    else:
        diagnostics = {}
    if rank != 0:
        return None
    delta = torch.cat([(p.detach() - old).flatten() for p, old in zip(params, initial)]).cpu()
    result = dict(seed=seed, fused=fused, bucket_mb=bucket_mb, world=world,
                  cycle_ms=float(timing[0]), step_ms=float(timing[1]),
                  global_batch=global_batch)
    for name in ("avg_backward_compute_time", "avg_backward_comm_time",
                 "avg_backward_compute_comm_overlap_time"):
        if name in diagnostics:
            result[name + "_ns"] = diagnostics[name]
    return result, torch.cat((scores, torch.stack(validations))).cpu(), delta


def main(args):
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 2) or torch.cuda.device_count() != world:
        raise RuntimeError("Expose exactly the allocated device count")
    if args.global_batch <= 0 or args.global_batch % world:
        raise ValueError("global batch must be positive and divisible by world size")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    prop = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not prop.gcnArchName.startswith("gfx928") or prop.multi_processor_count != 120:
        raise RuntimeError("Requires K500SM_AI")
    torch.set_num_threads(1)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        # Both topologies test native and fused in ABBA order. The second DDP
        # bucket setting isolates bucketing with the same global batch.
        order = [(False, 25), (True, 25), (True, 25), (False, 25)]
        if world > 1:
            order += [(True, 128), (True, 25), (True, 25), (True, 128)]
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
        sync(world)
        for seed in (6101, 6301):
            reference = None
            for fused, bucket in order:
                value = run(seed, fused, bucket, rank, world, args.global_batch, args.microbatch)
                if rank == 0:
                    record, losses, delta = value
                    if args.microbatch is not None:
                        record["microbatch"] = args.microbatch
                    if reference is None:
                        reference = (losses, delta)
                        torch.save(dict(losses=losses, delta=delta), args.output / f"{seed}.pt")
                    prior_losses, prior_delta = reference
                    record["relative_loss_max"] = float(
                        ((losses - prior_losses).abs() / prior_losses.abs().clamp_min(1e-12)).max())
                    record["final_validation_loss"] = float(losses[-1])
                    record["relative_validation_max"] = float(
                        ((losses[STEPS:] - prior_losses[STEPS:]).abs()
                         / prior_losses[STEPS:].abs().clamp_min(1e-12)).max())
                    record["relative_update_l2"] = float(
                        (delta - prior_delta).norm() / prior_delta.norm())
                    print(json.dumps(record), flush=True)
                    if not torch.isfinite(losses).all() or not torch.isfinite(delta).all():
                        raise RuntimeError("Nonfinite training")
                sync(world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--global-batch", type=int, default=GLOBAL_BATCH)
    parser.add_argument("--microbatch", type=int, help="Optional fixed local microbatch size")
    main(parser.parse_args())
