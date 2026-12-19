"""Read-only preflight for the DTK 26.04 profile. Does not import torch."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

def need(condition, message):
    if not condition:
        raise SystemExit(message)

def check(cards=None, runtime_only=False):
    need(platform.system() == "Linux" and platform.machine() == "x86_64", "Requires x86_64 Linux")
    need(sys.version_info[:2] == (3, 11), "Requires Python 3.11")
    need(Path("/opt/dtk/.info/rocm_version").read_text().strip() == "26.04", "Requires DTK 26.04")
    need(version("torch") == "2.9.0+das.opt1.dtk2604", "Select the DTK 26.04 Torch 2.9.0 DAS image")
    required_tools = ("hy-smi",) if runtime_only else ("hy-smi", "git", "curl", "tar", "g++", "uv")
    for name in required_tools:
        need(shutil.which(name), "Missing tool: " + name)
    if cards is None:
        cards = [os.environ.get("K100_CARD", "")]
    need(bool(cards) and all(card.isdecimal() for card in cards),
         "Set K100_CARD or --cards to allocated physical device numbers")
    cards = [str(int(card)) for card in cards]
    need(len(set(cards)) == len(cards), "Card numbers must be distinct")
    report = json.loads(subprocess.check_output(
        ["hy-smi", "--showproductname", "--showmeminfo", "vram", "--showuse", "--json"]
    ))
    for card in cards:
        need("card" + card in report, "Card not found: " + card)
        info = report["card" + card]
        series = info["Card Series"]
        need(series in ("K500SM_AI", "K100-AI", "K100_AI", "K100"), "Unsupported card series")
        need(int(info["vram Total Memory (MiB)"]) >= 64000, "Requires the 64 GiB profile")
        need(float(info["HCU use (%)"]) == 0 and int(info["vram Total Used Memory (MiB)"]) < 500,
             f"Card {card} looks busy. Use an idle allocated card.")
        label = "Device:" if len(cards) == 1 else f"Device {card}:"
        print(label, series, "DTK 26.04 /", version("torch"))
        if series != "K500SM_AI":
            print("Warning: this SKU is not validated. Confirm gfx928 before running.")
            need(os.environ.get("K100_ALLOW_UNVERIFIED") == "1", "Opt in with K100_ALLOW_UNVERIFIED=1")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", nargs="+", help="Allocated physical device numbers")
    parser.add_argument("--runtime-only", action="store_true",
                        help="Check an existing runtime without installer tooling")
    args = parser.parse_args()
    check(args.cards, args.runtime_only)
