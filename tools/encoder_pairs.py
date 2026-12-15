"""Compare private graph snapshots. Emit metrics only, never tensors or audio identities."""
import hashlib
import json
from pathlib import Path
import sys

import torch

torch.set_num_threads(1)


def samples(directory):
    for path in sorted(directory.glob("*.pt")):
        items, seen = torch.load(path, map_location="cpu", weights_only=True)
        if len(seen) != 1:
            raise ValueError("expected exactly one graph replay per batch")
        bucket, windows, hidden, output = seen[0]
        offset = 0
        for key, mel, embedding in items:
            end = offset + len(embedding)
            if not torch.equal(embedding, output[offset:end]):
                raise ValueError("split output mismatch")
            digest = hashlib.sha256(mel.contiguous().view(torch.uint8).numpy()).digest()
            yield key, digest, hidden[offset:end].clone(), embedding, bucket, len(items), offset
            offset = end
        if offset != sum(windows) or offset != len(output):
            raise ValueError("unexpected window size")


def compare(directory):
    rows = list(samples(directory))
    if len(rows) != 100:
        raise ValueError(f"expected 100, saw {len(rows)}")
    records = []
    for start in range(36, 100, 16):
        rate = (start-36)//16 % 2
        ref = rows[4+16*rate:20+16*rate]
        ids = {row[0]: i for i, row in enumerate(ref)}
        if len(ids) != 16 or {x[0] for x in rows[start:start+16]} != set(ids):
            raise ValueError("audio pairing failed")
        for key, digest, x, y, bucket, batch, offset in rows[start:start+16]:
            i = ids[key]
            _, d, a, b, base, _, _ = ref[i]
            delta = (y.float()-b.float()).norm()/b.float().norm()
            if not torch.isfinite(delta):
                raise ValueError("non-finite embedding")
            records.append(dict(c=2 if start < 68 else 4, rate=(16,48)[rate],
                                sample=("zh","en")[i%2]+str(i//2), mel=digest==d,
                                same_input=torch.equal(a,x), same_output=torch.equal(b,y),
                                relative_l2=round(float(delta), 7), bucket=bucket,
                                serial_bucket=base, batch=batch, offset=offset))
    return records


def join(directory, stream):
    from redact_fleurs import sanitize

    data = compare(directory)
    cells = sanitize(stream)
    for row in data:
        idx = int(row["sample"][2:])*2 + int(row["sample"][:2] == "en")
        group = int(row["rate"] == 48)
        trial = cells[row["c"] + group]["rows"][idx]
        base = cells[group]["rows"][idx]
        if trial["id"] != row["sample"] or "failure" in base:
            raise ValueError("invalid reference")
        if "failure" in trial:
            row["drift"] = "failure"
        elif trial["normalized_sha256"] != base["normalized_sha256"]:
            row["drift"] = "changed"
        else:
            row["drift"] = "same"
    return data


if __name__ == "__main__":
    print(json.dumps(join(Path(sys.argv[1]), sys.stdin)))
