"""Read-only preflight for the DTK 26.04 profile. Does not import torch."""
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

def check():
    need(platform.system() == "Linux" and platform.machine() == "x86_64", "Requires x86_64 Linux")
    need(sys.version_info[:2] == (3, 11), "Requires Python 3.11")
    need(Path("/opt/dtk/.info/rocm_version").read_text().strip() == "26.04", "Requires DTK 26.04")
    need(version("torch") == "2.9.0+das.opt1.dtk2604", "Select the DTK 26.04 Torch 2.9.0 DAS image")
    for name in ("hy-smi", "git", "curl", "tar", "g++", "uv"):
        need(shutil.which(name), "Missing tool: " + name)
    card = os.environ.get("K100_CARD", "")
    need(card.isdecimal(), "Set K100_CARD to your allocated physical card number")
    info = json.loads(subprocess.check_output(
        ["hy-smi", "--showproductname", "--showmeminfo", "vram", "--showuse", "--json"]
    ))["card" + card]
    series = info["Card Series"]
    need(series in ("K500SM_AI", "K100-AI", "K100_AI", "K100"), "Unsupported card series")
    need(int(info["vram Total Memory (MiB)"]) >= 64000, "Requires the 64 GiB profile")
    need(float(info["HCU use (%)"]) == 0 and int(info["vram Total Used Memory (MiB)"]) < 500,
         "Card looks busy. Use an idle allocated card.")
    print("Device:", series, "DTK 26.04 /", version("torch"))
    if series != "K500SM_AI":
        print("Warning: this SKU is not validated. Confirm gfx928 before running.")
        need(os.environ.get("K100_ALLOW_UNVERIFIED") == "1", "Opt in with K100_ALLOW_UNVERIFIED=1")

if __name__ == "__main__":
    check()
