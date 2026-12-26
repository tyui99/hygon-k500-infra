"""Full-parameter Qwen3-ASR SFT diagnosis on fixed public FLEURS clips."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import soundfile as sf
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration


def prepare_data(model_dir):
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    conversations, prefixes, train, holdout = [], [], [], []
    for lang, language in (("en", "English"), ("zh", "Chinese")):
        manifest = Path(f"{lang}.lst").resolve(strict=True)
        rows = manifest.read_text().splitlines()
        if len(rows) != 8:
            raise ValueError("Expected the eight pinned FLEURS samples per language")
        for i, row in enumerate(rows):
            sample, reference, audio, target = row.split("|")
            if sample != f"{lang}{i}" or reference != target:
                raise ValueError("Unexpected FLEURS manifest")
            if audio != sample + ".wav" or Path(audio).resolve(strict=True).parent != manifest.parent:
                raise ValueError("Audio and FLEURS manifest must resolve to the same staged directory")
            waveform, rate = sf.read(audio, dtype="float32")
            if rate != 16000 or waveform.ndim != 1:
                raise ValueError("Expected 16 kHz mono audio")
            prefix = [{"role": "user", "content": [{"type": "audio", "audio": waveform}]}]
            full = prefix + [{"role": "assistant", "content": [
                {"type": "text", "text": f"language {language}<asr_text>{target}"}]}]
            (train if i < 6 else holdout).append(len(conversations))
            prefixes.append(prefix)
            conversations.append(full)
    batch = processor.apply_chat_template(
        conversations, tokenize=True, return_dict=True,
        processor_kwargs={"output_labels": True},
    )
    prompt = processor.apply_chat_template(prefixes, tokenize=True, return_dict=True, add_generation_prompt=True)
    for i in range(len(conversations)):
        positions = batch["attention_mask"][i].bool().nonzero().flatten()
        prefix_ids = prompt["input_ids"][i][prompt["attention_mask"][i].bool()]
        if not torch.equal(batch["input_ids"][i, positions[:len(prefix_ids)]], prefix_ids):
            raise RuntimeError("Assistant prefix is not a token prefix of the full conversation")
        batch["labels"][i, positions[:len(prefix_ids)]] = -100
    keys = ("input_ids", "attention_mask", "input_features", "input_features_mask", "labels")
    pool = {key: batch[key].contiguous() for key in keys}
    if any(value.shape[0] != 16 for value in pool.values()):
        raise RuntimeError("Expected independently indexable examples")
    counts = pool["labels"][:, 1:].ne(-100).sum(dim=1)
    if (counts <= 0).any():
        raise RuntimeError("No supervised assistant labels")
    return pool, train, holdout, counts


def load_model(path, attention):
    net, info = Qwen3ASRForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.float32,
        attn_implementation=attention, output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise RuntimeError(f"Checkpoint load {key}: {info[key]}")
    initial = [parameter.detach().clone() for parameter in net.parameters()]
    return net.cuda(), initial


def emit(**record):
    print(json.dumps(record), flush=True)


def select(pool, indices):
    return {key: tensor[indices].to("cuda") for key, tensor in pool.items()}


def event():
    stamp = torch.cuda.Event(enable_timing=True)
    stamp.record()
    return stamp


class PackedAssistantLoss(nn.Module):
    """Compute vocabulary logits only where a next-token label is supervised."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, labels, **inputs):
        hidden = self.net.model(**inputs).last_hidden_state
        targets = labels[:, 1:]
        keep = targets.ne(-100)
        logits = self.net.lm_head(hidden[:, :-1][keep])
        return F.cross_entropy(logits.float(), targets[keep])


def snapshot(net, gradients=False):
    values = [p.grad if gradients else p for p in net.parameters()]
    if any(v is None for v in values):
        raise RuntimeError("Missing full-parameter gradient")
    return [v.detach().cpu() for v in values]


def tensor_difference(a, b, initial=None):
    diff_sq = ref_sq = 0.0
    unequal = 0
    for i, (x, y) in enumerate(zip(a, b)):
        delta = x - y
        diff_sq += float(delta.norm()) ** 2
        reference = x if initial is None else x - initial[i]
        ref_sq += float(reference.norm()) ** 2
        unequal += int(torch.count_nonzero(delta))
    if not math.isfinite(diff_sq + ref_sq):
        raise RuntimeError("Nonfinite parameter or gradient comparison")
    return dict(relative_l2=(diff_sq / max(ref_sq, 1e-40)) ** 0.5, unequal=unequal)


def compare(a, b, initial, **extra):
    losses_a, losses_b = torch.tensor(a["losses"]), torch.tensor(b["losses"])
    update = tensor_difference(a["params"], b["params"], initial)
    gradient = tensor_difference(a["grad"], b["grad"])
    return dict(**extra, train_relative_max=float(((losses_a - losses_b).abs() / losses_a.abs().clamp_min(1e-12)).max()),
                validation_relative=abs(a["validation"] - b["validation"]) / max(abs(a["validation"]), 1e-12),
                update_relative_l2=update["relative_l2"], update_unequal=update["unequal"],
                grad_relative_l2=gradient["relative_l2"], grad_unequal=gradient["unequal"])


def restore(net, initial):
    with torch.no_grad():
        for parameter, base in zip(net.parameters(), initial):
            parameter.copy_(base)
    net.zero_grad(set_to_none=True)
    net.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def run_step(model, net, optimizer, pool, counts, indices, rank, world, micro, seed, capture):
    local = len(indices) // world
    global_tokens = int(counts[indices].sum())
    rank_indices = indices[rank * local:(rank + 1) * local]
    chunks = rank_indices.split(micro)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    phases, contributions = [], []
    for i, chunk in enumerate(chunks):
        torch.manual_seed(seed + rank * len(chunks) + i)
        valid = int(counts[chunk].sum())
        a = event()
        data = select(pool, chunk)
        b = event()
        context = model.no_sync() if world > 1 and i < len(chunks) - 1 else nullcontext()
        with context:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**data, use_cache=False)
                loss = output if isinstance(output, torch.Tensor) else output.loss
            c = event()
            (loss * (valid * world / global_tokens)).backward()
        d = event()
        phases.append((a, b, c, d))
        contributions.append(loss.detach() * (valid / global_tokens))
    first = snapshot(net, gradients=True) if capture else None
    a = event()
    optimizer.step()
    b = event()
    b.synchronize()
    wall = (time.perf_counter() - start) * 1000
    timing = [wall, sum(a.elapsed_time(b) for a, b, _, _ in phases),
              sum(b.elapsed_time(c) for _, b, c, _ in phases),
              sum(c.elapsed_time(d) for _, _, c, d in phases), a.elapsed_time(b)]
    loss = torch.stack(contributions).sum()
    if world > 1:
        dist.all_reduce(loss)
    return float(loss), timing, global_tokens, first


def run_arm(net, initial, pool, counts, train, holdout, rank, world, seed, steps, batch,
            micro, bucket, mode, fused=False, attention="eager"):
    if batch % world or (batch // world) % micro:
        raise ValueError("Microbatch must divide local batch")
    restore(net, initial)
    backend = "sdpa" if mode == "sdpa" else attention
    if net.config._attn_implementation != backend:
        net.set_attn_implementation(backend)
    training_model = PackedAssistantLoss(net) if mode == "packed" else net
    model = DistributedDataParallel(training_model, device_ids=[torch.cuda.current_device()],
                                    bucket_cap_mb=bucket, gradient_as_bucket_view=True,
                                    broadcast_buffers=False) if world > 1 else training_model
    if mode == "matched":
        from matched import MatchedAdamW

        optimizer = MatchedAdamW(net.parameters(), lr=1e-5)
    else:
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-5, foreach=not fused, fused=fused)
    g = torch.Generator().manual_seed(seed)
    train_indices = torch.tensor(train)
    losses, timings, tokens = [], [], []
    for step in range(steps):
        indices = train_indices[torch.randperm(len(train), generator=g)[:batch]]
        loss, timing, count, first_grad = run_step(
            model, net, optimizer, pool, counts, indices, rank, world, micro,
            seed * 10000 + step * 100, step == 0 and rank == 0,
        )
        if step == 0:
            gradient = first_grad
        if not torch.isfinite(torch.tensor(loss)):
            raise RuntimeError("Nonfinite training loss")
        losses.append(loss)
        timings.append(timing)
        tokens.append(count)
    memory = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                          device="cuda", dtype=torch.int64)
    measured = min(2, steps - 1)
    times = torch.tensor(timings[measured:], device="cuda", dtype=torch.float64)
    diagnostics = model._get_ddp_logging_data() if world > 1 else {}
    if world > 1:
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        dist.all_reduce(memory, op=dist.ReduceOp.MAX)
        for param in net.parameters():
            other = param.detach().clone()
            dist.broadcast(other, src=0)
            if not torch.equal(param, other):
                raise RuntimeError("DDP parameters differ between ranks")
    record, result = None, None
    if rank == 0:
        net.eval()
        if backend != attention:
            net.set_attn_implementation(attention)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            val = float(net(**select(pool, torch.tensor(holdout)), use_cache=False).loss)
        if not math.isfinite(val):
            raise RuntimeError("Nonfinite validation loss")
        values = times.cpu().tolist()
        names = ("step_ms", "input_ms", "forward_ms", "backward_ms", "optimizer_ms")
        record = dict(type="run", seed=seed, world=world, mode=mode, batch=batch, micro=micro,
                      bucket_mb=bucket, fused=fused, attention=backend, steps=steps, measured=steps-measured,
                      samples_s=batch * (steps-measured) * 1000 / sum(x[0] for x in values),
                      target_tokens_s=sum(tokens[measured:]) * 1000 / sum(x[0] for x in values),
                      peak_allocated_mib=float(memory[0]) / 2**20,
                      peak_reserved_mib=float(memory[1]) / 2**20, final_validation_loss=val,
                      **{name: statistics.median(column) for name, column in zip(names, zip(*values))})
        for key in ("avg_backward_compute_time", "avg_backward_comm_time", "avg_backward_compute_comm_overlap_time"):
            if key in diagnostics:
                record[key + "_ns"] = diagnostics[key]
        result = dict(losses=losses, validation=val, params=snapshot(net), grad=gradient)
    if world > 1:
        dist.barrier(device_ids=[torch.cuda.current_device()])
    del optimizer, model
    return record, result


def run_modes(net, initial, data, rank, world, seed, args, order):
    pool, train, holdout, counts = data
    first = {}
    for mode, micro, bucket, fused in order:
        row, outcome = run_arm(net, initial, pool, counts, train, holdout, rank, world, seed,
                               args.steps, args.batch, micro, bucket, mode, fused, args.attention)
        if rank == 0:
            if mode in first:
                check = compare(first[mode], outcome, initial)
                row.update(repeat_update_unequal=check["update_unequal"], repeat_grad_unequal=check["grad_unequal"],
                           repeat_loss_relative=check["train_relative_max"],
                           repeat_update_relative_l2=check["update_relative_l2"],
                           repeat_grad_relative_l2=check["grad_relative_l2"],
                           repeat_validation_relative=check["validation_relative"])
            else:
                first[mode] = outcome
            emit(**row)
    return first


def main(args):
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 2) or torch.cuda.device_count() != world:
        raise RuntimeError("Expose exactly one or two allocated K500 cards")
    if not 0 < args.batch <= 12 or args.steps < 2 or args.micro <= 0:
        raise ValueError("Expected 1–12 public training examples, positive microbatch and at least two steps")
    if args.phase == "tune" and "accum2" in args.candidates and args.micro % 2:
        raise ValueError("Accumulation comparison requires an even microbatch")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    prop = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not prop.gcnArchName.startswith("gfx928") or prop.multi_processor_count != 120:
        raise RuntimeError("Requires K500SM_AI")
    torch.set_num_threads(4)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=600))
    try:
        data = prepare_data(args.model)
        pool = data[0]
        digest = hashlib.sha256()
        for value in pool.values():
            digest.update(value.numpy().tobytes())
        if world > 1:
            hashes = [None] * world
            dist.all_gather_object(hashes, digest.hexdigest())
            if len(set(hashes)) != 1:
                raise RuntimeError("Prepared data differs between ranks")
        net, initial = load_model(args.model, args.attention)
        if rank == 0:
            emit(type="setup", world=world, parameters=sum(p.numel() for p in net.parameters()),
                 shape={key: list(tensor.shape) for key, tensor in pool.items()},
                 train_samples=len(data[1]), holdout_samples=len(data[2]), attention=args.attention)
        if args.phase == "smoke":
            run_modes(net, initial, data, rank, world, 6101, args, [("smoke", args.micro, 25, False)])
            return
        if world != 2:
            raise RuntimeError("Parity/tune requires two allocated cards")
        for seed in args.seeds:
            base = ("fixed", args.micro, 25, False)
            if args.phase == "parity":
                full = ("full", args.batch, 25, False)
                single_order = [full, base, base, full]
                if seed == 6301:
                    single_order = [base, full, full, base]
                topology_order = ("single", "ddp") if seed != 6301 else ("ddp", "single")
                for topology in topology_order:
                    if topology == "single" and rank == 0:
                        single = run_modes(net, initial, data, 0, 1, seed, args, single_order)
                    elif topology == "ddp":
                        ddp = run_modes(net, initial, data, rank, 2, seed, args, [base, base])
                    dist.barrier(device_ids=[torch.cuda.current_device()])
                if rank == 0:
                    for mode in ("full", "fixed"):
                        emit(type="pair", **compare(single[mode], ddp["fixed"], initial, seed=seed,
                                                    single_mode=mode, ddp_mode="fixed"))
                    del single, ddp
            else:
                options = {
                    "bucket128": ("bucket128", args.micro, 128, False),
                    "accum2": ("accum2", args.micro // 2, 25, False),
                    "packed": ("packed", args.micro, 25, False),
                    "matched": ("matched", args.micro, 25, False),
                    "fused": ("fused", args.micro, 25, True),
                    "sdpa": ("sdpa", args.micro, 25, False),
                }
                for name in args.candidates:
                    candidate = options[name]
                    order = [base, candidate, candidate, base] if seed != 6301 else [candidate, base, base, candidate]
                    runs = run_modes(net, initial, data, rank, world, seed, args, order)
                    if rank == 0:
                        emit(type="pair", **compare(runs["fixed"], runs[name], initial, seed=seed,
                                                    baseline_mode="fixed", candidate_mode=name))
                    del runs
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--phase", choices=("smoke", "parity", "tune"), default="parity")
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[6101, 6301])
    parser.add_argument("--candidates", nargs="+", choices=("packed", "bucket128", "accum2", "fused", "sdpa", "matched"),
                        default=["packed", "bucket128", "accum2"])
    main(parser.parse_args())
