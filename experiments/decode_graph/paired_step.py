"""Private single-worker Qwen3-ASR probe, pinned to SGLang 1.0. Never time this mode."""
import copy
import json
import os
from pathlib import Path

import torch
from sglang.srt.model_executor.model_runner import ModelRunner

root = Path(os.environ["K100_TRACE_LAYER"])
cases = json.loads((root.parent / "fixed.private").read_text())
max_prefix = max(len(c["shared"]) for c in cases.values())
log = None
original = ModelRunner.forward
reference = {}
history = {}
last_arm = None


def select_rows(batch, arm):
    global last_arm
    if arm != last_arm:
        history.clear()
        last_arm = arm
    slots = batch.req_pool_indices.tolist()
    lengths = batch.seq_lens.tolist()
    targets = []
    for i, (slot, size, value) in enumerate(zip(slots, lengths, batch.input_ids.tolist(), strict=True)):
        last, tokens = history.get(slot, (None, []))
        if last != size - 1:
            tokens = []
        if len(tokens) <= max_prefix:
            tokens.append(value)
        history[slot] = size, tokens
        for name, control in cases.items():
            if tokens == control["shared"]:
                targets.append((i, name))
    return lengths, targets


def descriptors(batch):
    names = ("req_pool_indices", "input_ids", "positions", "seq_lens",
             "out_cache_loc", "mrope_positions")
    return [getattr(batch, k).clone() if torch.is_tensor(getattr(batch, k, None)) else None
            for k in names]


def paired(runner, batch, args, kwargs, arm, lengths, targets):
    if runner.decode_cuda_graph_runner is None:
        raise RuntimeError('Decode graphs required')
    inputs = descriptors(batch)
    if any(x is None for x in inputs[:5]) or batch.out_cache_loc.numel() != batch.batch_size:
        raise ValueError("Missing decode metadata")
    req, _, _, lens, output, _ = inputs
    output = output.long()
    table = runner.req_to_token_pool.req_to_token.index_select(0, req.long())
    positions = torch.arange(max(lengths) - 1, device=table.device)
    slots = table[:, :positions.numel()][positions[None, :] < lens[:, None] - 1].long()
    if (slots.unique().numel() != slots.numel() or (slots <= 0).any()
            or torch.isin(slots, output).any()):
        raise RuntimeError("Requires private non-overlapping history, no prefix sharing")
    cache = runner.token_to_kv_pool
    buffers = list(cache.k_buffer) + list(cache.v_buffer)
    old = [p.index_select(0, slots) for p in buffers]
    new = [p.index_select(0, output) for p in buffers]
    spans = list(slots.split([n - 1 for n in lengths]))
    swaps = []
    for row, key in targets:
        start = sum(lengths[:row]) - row
        ids = spans[row]
        if key not in reference:
            if batch.batch_size != 1:
                raise RuntimeError("Send singleton controls first")
            reference[key] = [x[start:start + len(ids)].clone() for x in old]
        if reference[key][0].size(0) != len(ids):
            raise RuntimeError("Mismatched history lengths")
        swaps.append((ids, reference[key]))

    def restore(use_reference=False):
        for i, buf in enumerate(buffers):
            buf.index_copy_(0, slots, old[i])
            buf.index_copy_(0, output, new[i])
            if use_reference:
                for indices, values in swaps:
                    buf.index_copy_(0, indices, values[i])

    def verify():
        for x, y in zip(inputs, descriptors(batch), strict=True):
            if (x is None) != (y is None) or (x is not None and not torch.equal(x, y)):
                raise RuntimeError("Descriptor changed")
        for buf, before in zip(buffers, old, strict=True):
            if not torch.equal(buf.index_select(0, slots), before):
                raise RuntimeError("History changed")

    def run(graph, use_reference=False):
        restore(use_reference)
        saved = runner.decode_cuda_graph_runner
        try:
            if not graph:
                runner.decode_cuda_graph_runner = None
            out = original(runner, copy.copy(batch), *args, **kwargs)
            if bool(out.can_run_graph) != graph:
                raise RuntimeError("Unexpected execution path")
            y = out.logits_output.next_token_logits[:batch.batch_size].float().clone()
            if not use_reference:
                verify()
            return y
        finally:
            runner.decode_cuda_graph_runner = saved

    try:
        replay, eager, repeat = run(True), run(False), run(True)
        fixed, fixed_off = run(True, True), run(False, True)
    finally:
        restore()
    verify()
    result = original(runner, batch, *args, **kwargs)
    verify()
    actual = result.logits_output.next_token_logits
    for row, key in targets:
        if not torch.equal(actual[row].float(), replay[row]) or not torch.equal(replay[row], repeat[row]):
            raise RuntimeError("Replay diverged from the restored live forward")

        def gap(x, y):
            return (x[row] - y[row]).abs().max().item()

        def head(x):
            return x[row].argmax().item()

        item = dict(arm=arm, case=int(key), batch=batch.batch_size,
                    decode_max_abs=gap(replay, eager), fixed_max_abs=gap(fixed, fixed_off),
                    graph_diff=int(head(replay) != head(eager)),
                    history_diff=int(head(replay) != head(fixed)))
        print(json.dumps(item, allow_nan=False), file=log)
    return result


def forward(self, forward_batch, *args, **kwargs):
    global log
    arm_file = root / "armed"
    if forward_batch.forward_mode.is_decode() and arm_file.exists():
        if log is None:
            log = (root / f"decisions.{os.getpid()}.jsonl").open("x", buffering=1)
        arm = json.loads(arm_file.read_text())["arm"]
        lengths, selected = select_rows(forward_batch, arm)
        if selected:
            return paired(self, forward_batch, args, kwargs, arm, lengths, selected)
    return original(self, forward_batch, *args, **kwargs)


ModelRunner.forward = forward
