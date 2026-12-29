"""Recompute the K500 training and classification comparisons from the published aggregate CSVs."""
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, median


def rows(name):
    with Path(__file__).with_name(name).open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source)


def show_reuse():
    groups = defaultdict(list)
    for row in rows("frozen_reuse.csv"):
        groups[row["mode"]].append(row)

    print("\nMiniCPM-o frozen encoder: four passes including cache fill")
    for mode in ("head_train", "classify"):
        arms = sorted(groups[mode], key=lambda r: int(r["arm"]))
        if [(int(r["arm"]), r["reuse"]) for r in arms] != list(enumerate("0110")):
            raise ValueError(f"{mode}: expected one ABBA block")
        totals = []
        for arm in arms:
            times = [float(arm[f"pass{i}_ms"]) for i in range(1, 5)]
            if int(arm["mismatch_tensors"]) or not all(isfinite(t) and t > 0 for t in times):
                raise ValueError(f"{mode}: state mismatch or invalid timing")
            totals.append(sum(times))
        base, reuse = mean((totals[0], totals[3])), mean(totals[1:3])
        print(f"{mode:12} {base:.2f} -> {reuse:.2f} ms  {base / reuse:.3f}x")


def show_ddp():
    times = defaultdict(list)
    for run in rows("runs.csv"):
        key = (run["experiment"], run["world"], run["mode"])
        times[key].append(float(run["step_ms"]))

    updates = defaultdict(list)
    for pair in rows("pairs.csv"):
        experiment = pair["experiment"]
        if pair["single_mode"]:
            baseline = (experiment, "1", pair["single_mode"])
            candidate = (experiment, "2", pair["ddp_mode"])
        else:
            baseline = (experiment, "2", pair["baseline_mode"])
            candidate = (experiment, "2", pair["candidate_mode"])
        updates[baseline, candidate].append(float(pair["update_relative_l2"]))

    print("group          comparison                base_ms   new_ms    delta  speedup  card_time  max_update_rel_L2")
    for (base, new), differences in updates.items():
        before = median(times[base])
        after = median(times[new])
        cost = after * int(new[1]) / (before * int(base[1]))
        name = f"{base[1]}x{base[2]} -> {new[1]}x{new[2]}"
        group = base[0] if base[0] in ("matched", "paired_ddp") else "old/" + base[0]
        print(
            f"{group:14} {name:24} {before:8.2f} {after:8.2f} {after / before - 1:+8.2%} "
            f"{before / after:7.2f}x {cost:9.2f}x {max(differences):17.3g}"
        )


if __name__ == "__main__":
    show_ddp()
    show_reuse()
