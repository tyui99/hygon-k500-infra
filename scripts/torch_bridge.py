"""Expose only the host DAS Torch distribution inside a newly created private venv."""
from importlib.metadata import distribution
from pathlib import Path
import os

torch = distribution("torch")
if torch.version != "2.9.0+das.opt1.dtk2604":
    raise SystemExit("Unexpected vendor Torch build")
site = Path(os.environ["K100_WORK"]) / "venv/lib/python3.11/site-packages"
entries = ("torch", "torchgen", "functorch", f"torch-{torch.version}.dist-info")
for name in entries:
    source = Path(torch.locate_file(name)).resolve(strict=True)
    (site / name).symlink_to(source, target_is_directory=True)
