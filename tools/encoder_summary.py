"""Recompute paired encoder diagnostics from public numeric rows."""
from pathlib import Path
from statistics import median
import json

root = Path(__file__).resolve().parents[1] / "results/encoder"
expected = {(c, hz, lang+str(i)) for c in (2,4) for hz in (16,48)
            for lang in ("en","zh") for i in range(8)}
print("phase  same_mel  same_graph_input  same_in_diff_out  max_rel_l2  changed  failed")
for path in sorted(root.glob("*-?.json")):
    rows = json.loads(path.read_text())
    if len(rows) != 64 or {(r["c"],r["rate"],r["sample"]) for r in rows} != expected:
        raise ValueError("missing or duplicate row")
    print(path.stem, sum(r["mel"] for r in rows), sum(r["same_input"] for r in rows),
          sum(r["same_input"] and not r["same_output"] for r in rows),
          max(r["relative_l2"] for r in rows),
          sum(r["drift"] == "changed" for r in rows),
          sum(r["drift"] == "failure" for r in rows))

totals = {2: [], 4: []}
print("run C Hz complete req/s p50_ms raw_changes normalized_changes zh_edits en_edits")
for run in ("inline", "cleana", "cleanb", "p1a", "p1b"):
    cells = json.loads((root / (run + ".json")).read_text())
    if [(x["c"],x["rate"]) for x in cells] != [(c,r) for c in (1,2,4) for r in (16000,48000)]:
        raise ValueError("invalid matrix")
    for i, cell in enumerate(cells):
        rows = cell["rows"]
        base = cells[i % 2]["rows"]
        if [x["id"] for x in rows] != [l+str(j) for j in range(8) for l in ("zh","en")]:
            raise ValueError("incorrect order")
        if any("failure" in x for x in base):
            raise ValueError("invalid reference")
        ok = [x for x in rows if "failure" not in x]
        changes = [sum(x[key] != y[key] for x,y in zip(rows,base) if "failure" not in x)
                   for key in ("output_sha256", "normalized_sha256")]
        if run in ("cleana", "cleanb") and cell["c"] in totals:
            totals[cell["c"]].append((len(rows), len(ok), *changes))
        edits = [sum(x["edits"] for x in ok if x["id"].startswith(l)) for l in ("zh","en")]
        print(run,cell["c"],cell["rate"],len(ok),round(len(ok)/cell["wall"],2),
              round(median(x["ms"] for x in rows),1),*changes,*edits)

print("inline_no_probe C attempted complete raw_changes normalized_changes")
for concurrency, counts in totals.items():
    print("pooled", concurrency, *(sum(column) for column in zip(*counts)))
