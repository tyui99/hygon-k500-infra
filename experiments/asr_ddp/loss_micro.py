"""K500 single-device Qwen3-ASR: compare microbatch 6+6 and 12 at fixed token weight."""

import math
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from train import compare, emit, load_model, prepare_data, run_arm


def head_mode(net, mode):
    if mode == "eager":
        return nullcontext()

    if mode != "loss_only":
        raise ValueError(mode)

    def forward(labels, **inputs):
        hidden = net.model(**inputs).last_hidden_state
        target = labels[:, 1:]
        valid = target.ne(-100)
        logits = net.lm_head(hidden)[:, :-1][valid]
        return SimpleNamespace(loss=F.cross_entropy(logits.float(), target[valid]))

    return patch.object(net, "forward", forward)


def experiment(net, initial, data):
    pool, train, holdout, counts = data
    if len(train) != 12 or len(holdout) != 4 or set(train).intersection(holdout):
        raise ValueError("Expected disjoint 12/4 split")
    seed_pair = (6101, 6301)
    keys = ("train_relative_max", "validation_relative", "update_relative_l2", "grad_relative_l2")
    variants = {"a": ("eager", 6), "b": ("loss_only", 6),
                "c": ("loss_only", 12), "d": ("eager", 12)}
    for module in net.modules():
        if isinstance(module, torch.nn.Dropout) and module.p:
            raise RuntimeError("Repartition changes dropout schedule")

    def arm(key, seed, steps):
        policy, micro = variants[key]
        with head_mode(net, policy):
            return run_arm(net, initial, pool, counts, train, holdout, 0, 1, seed,
                           steps, 12, micro, 25, "fixed")

    def check(ref, candidate, label, phase):
        diff = compare(ref, candidate, initial)
        good = all(math.isfinite(diff[k]) and diff[k] <= 1e-3 for k in keys)
        emit(stage=phase, seed=seed, contrast=label, passed=good, **diff)
        return good

    passed = set("bcd")
    for seed in seed_pair:
        _, base = arm('a', seed, 6)
        previous = None
        for key in "bcda":
            _, trial = arm(key, seed, 6)
            if not check(base, trial, 'a' + key, 'gate'):
                if key == 'a':
                    raise RuntimeError("Control drift")
                passed.discard(key)
            if key == 'b':
                previous = trial
            if key == 'c':
                if not check(previous, trial, 'bc', 'gate'):
                    passed.discard(key)
                previous = None
            del trial
        del base
    emit(stage='eligible', candidates=sorted(passed))
    # Prioritize a single 12-row backward, then same-shape loss savings.
    for key in 'cbd':
        if key not in passed:
            continue
        control = "b" if key == "c" and "b" in passed else "a"
        pending = []
        valid = True
        for seed in seed_pair:
            order = [control, key, key, control] if seed == seed_pair[0] else [key, control, control, key]
            start = None
            for pos, policy in enumerate(order):
                row, state = arm(policy, seed, 12)
                if start is None:
                    start = state
                else:
                    valid &= check(start, state, order[0] + policy, "repeat")
                pending.append(dict(stage="timing", policy=policy, arm=pos, **row))
                del state
            del start
        if not valid:
            raise RuntimeError("Repeat drift; reject timing")
        for row in pending:
            emit(**row)
        break


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise RuntimeError("One allocated idle card required")
    torch.set_num_threads(4)
    model = Path(sys.argv[1])
    dataset = prepare_data(model)
    net, initial = load_model(model, "eager")
    experiment(net, initial, dataset)
