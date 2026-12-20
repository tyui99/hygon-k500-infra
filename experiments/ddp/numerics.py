"""Trace the first training step of the fixed-batch proxy on two K500 cards."""
import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from train import prepare


def difference(a, b):
    a, b = a.float(), b.float()
    delta = a - b
    return dict(relative_l2=float(delta.norm() / a.norm().clamp_min(1e-20)),
                max_abs=float(delta.abs().max()),
                unequal=int(torch.count_nonzero(delta)), elements=a.numel())


def emit(seed, stage, name, a, b):
    print(json.dumps(dict(seed=seed, stage=stage, tensor=name, **difference(a, b))), flush=True)


def backward(net, x, target, *, trace=False):
    captures, hooks = {}, []
    if trace:
        def capture(name):
            def hook(module, inputs, output):
                captures[name] = dict(x=inputs[0].detach(), y=output.detach())
                output.register_hook(lambda grad: captures[name].update(dy=grad.detach()))
            return hook

        for name, module in net.named_modules():
            if isinstance(module, nn.Linear):
                hooks.append(module.register_forward_hook(capture(name)))
    try:
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = net(x)
            loss = F.mse_loss(output, target)
        loss.backward()
        gradients = [p.grad.detach().clone() for p in net.parameters()]
    finally:
        for hook in hooks:
            hook.remove()
    return loss.detach(), output.detach(), gradients, captures


def weight_gradient_fp32(capture):
    # The native BF16 linear backward consumes BF16 activations and adjoints.
    # Accumulate those same operands in FP32 and retain the FP32 result.
    x, dy = capture["x"], capture["dy"]
    x = x.to(torch.bfloat16).reshape(-1, x.shape[-1]).float()
    dy = dy.reshape(-1, dy.shape[-1]).float()
    return dy.T @ x


def compare_first_step(seed, rank):
    net, data, _, _ = prepare(seed, 0, 1, 128, steps=1)
    x, target = data[0, :, :64], data[0, :, 8:]
    for tensor in (data, *net.parameters()):
        probe = tensor.detach().clone()
        dist.broadcast(probe, src=0)
        if not torch.equal(tensor, probe):
            raise RuntimeError("Inputs/initial parameters differ across ranks")

    if rank == 0:
        full = backward(net, x, target, trace=True)
        second = backward(net, x[64:], target[64:], trace=True)
    local = backward(net, x[rank * 64:(rank + 1) * 64],
                     target[rank * 64:(rank + 1) * 64], trace=rank == 0)

    for index, grad in enumerate(local[2]):
        copy = grad.clone()
        dist.broadcast(copy, src=1)
        if rank == 0:
            emit(seed, "half_cross_device", str(index), second[2][index], copy)
    manual = [grad * 0.5 for grad in local[2]]
    for grad in manual:
        dist.all_reduce(grad)

    model = DistributedDataParallel(net, device_ids=[rank], bucket_cap_mb=25,
                                    gradient_as_bucket_view=True, broadcast_buffers=False)
    ddp = backward(model, x[rank * 64:(rank + 1) * 64], target[rank * 64:(rank + 1) * 64])
    if rank != 0:
        return
    emit(seed, "loss", "mse", full[0], (local[0] + second[0]) * 0.5)
    emit(seed, "forward", "output", full[1], torch.cat((local[1], second[1])))
    for index, (name, capture) in enumerate(full[3].items()):
        a, b = local[3][name], second[3][name]
        for field in ("x", "y", "dy"):
            joined = torch.cat((a[field], b[field]))
            if field == "dy":
                joined = joined * 0.5  # The global mean has twice the denominator.
            emit(seed, "forward" if field != "dy" else "adjoint", f"{name}.{field}", capture[field], joined)
        exact_full = weight_gradient_fp32(capture)
        exact_split = (weight_gradient_fp32(a) + weight_gradient_fp32(b)) * 0.5
        native = full[2][index]
        split = (local[2][index] + second[2][index]) * 0.5
        emit(seed, "native_weight_grad", name, native, split)
        emit(seed, "fp32_weight_grad", name, exact_full, exact_split)
        emit(seed, "native_vs_fp32", name, exact_full, native)
        emit(seed, "native_vs_rounded_fp32", name, exact_full.to(torch.bfloat16).float(), native)
        emit(seed, "same_card_split_vs_rccl", name, split, manual[index])
        emit(seed, "manual_rccl_vs_ddp", name, manual[index], ddp[2][index])


def main():
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or torch.cuda.device_count() != 2:
        raise RuntimeError("Requires exactly two allocated devices")
    torch.cuda.set_device(rank)
    prop = torch.cuda.get_device_properties(rank)
    if not prop.gcnArchName.startswith("gfx928") or prop.multi_processor_count != 120:
        raise RuntimeError("Requires K500SM_AI")
    torch.set_num_threads(1)
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        for seed in (6101, 6301):
            compare_first_step(seed, rank)
            dist.barrier(device_ids=[rank])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
