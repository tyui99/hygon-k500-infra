"""Create paired public audio inputs for Omni's greeting benchmark."""

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from frontend import enhance


def prepare(source, dest):
    names = {"cold_soft_hi", "cold_normal_hi", "noisy_cold_soft_hi", "cold_quiet_question"}
    trials = json.loads((source / "trials.json").read_text())
    trials = [trial for trial in trials if trial["name"] in names]
    if len(trials) != len(names) or {trial["name"] for trial in trials} != names:
        raise ValueError("expected four distinct greeting benchmark inputs")
    trials.append(dict(name="noise_only", events=[], duration_s=32))
    dest.mkdir()
    result = []
    for i, trial in enumerate(trials):
        if trial["name"] == "noise_only":
            noise = np.random.default_rng(9183).normal(0, 10 ** (-50 / 20), 512000)
            x = (noise * 32768).astype(np.int16) / 32768
        else:
            x, rate = sf.read(source / (trial["name"] + ".wav"))
            if rate != 16000 or x.shape != (512000,):
                raise ValueError("expected 32 seconds of mono 16 kHz audio")
        for mode in (["raw", "front"] if i % 2 == 0 else ["front", "raw"]):
            name = trial["name"] + "_" + mode
            pcm = np.rint((x if mode == "raw" else enhance(x)) * 32768).astype(np.int16)
            digest = hashlib.sha256(pcm.tobytes()).hexdigest()
            if mode == "raw" and "sha256" in trial and digest != trial["sha256"]:
                raise ValueError("input checksum mismatch")
            sf.write(dest / (name + ".wav"), pcm, 16000, subtype="PCM_16")
            result.append(dict(trial, name=name, sha256=digest))
    (dest / "trials.json").write_text(json.dumps(result))


if __name__ == "__main__":
    prepare(Path("fullinputs"), Path("pilot"))
