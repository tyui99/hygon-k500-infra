"""Prepare the eight counterfactual sessions from the existing public fixture."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def prepare(source, dest):
    trials = json.loads((source / "trials.json").read_text())
    trial = next(t for t in trials if t["name"] == "cold_soft_hi_raw")
    audio, rate = sf.read(source / "cold_soft_hi_raw.wav", dtype="int16")
    if rate != 16000 or audio.shape != (512000,):
        raise ValueError("Expected the public 32-second fixture")
    if hashlib.sha256(audio.tobytes()).hexdigest() != trial["sha256"]:
        raise ValueError("Input checksum mismatch")
    if np.any(audio[-4000:]):
        raise ValueError("Expected 250 ms of trailing silence")
    delayed = np.concatenate((np.zeros(4000, dtype=np.int16), audio[:-4000]))
    dest.mkdir(parents=True, exist_ok=False)
    output = []
    for index, shift in enumerate((0, 1, 0, 1, 0, 1, 1, 0)):
        wave = delayed if shift else audio
        name = f"mel{index}"
        events = [
            dict(event, start_s=event["start_s"] + 0.25 * shift,
                 end_s=event["end_s"] + 0.25 * shift)
            for event in trial["events"]
        ]
        sf.write(dest / f"{name}.wav", wave, rate, subtype="PCM_16")
        output.append(dict(trial, name=name, events=events,
                           sha256=hashlib.sha256(wave.tobytes()).hexdigest()))
    (dest / "trials.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.dest)
