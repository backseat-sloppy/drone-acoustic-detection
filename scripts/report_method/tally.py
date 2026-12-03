"""Tally the iterations of docs/REPORT.md for the report's method section.

iterations.csv is a hand classification of the "Iterations at a glance" table and the iteration boxes:
- lever: what the iteration changed (training data, labels, training settings, model, frontend, decision stage).
- initiated_by: "request" when a team member or the supervisor asked for the change, "evidence" when the box's
  "Why" rests only on the previous iteration's result. Many requests also cite evidence; this is a judgement.
- outcome: the verdict of the iteration's own pre-stated rule ("held", "partly", "failed", ...).
The script also checks the iteration boxes in docs/REPORT.md for the fields of the template.

Run: uv run python scripts/report_method/tally.py
"""
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader(open(Path(__file__).with_name("iterations.csv"), encoding="utf-8")))
exp = [r for r in rows if r["outcome"] != "not an experiment"]

print(f"iterations: {len(rows)} ({len(exp)} experiments + {len(rows) - len(exp)} final-model training)")
print("\nlever:", Counter(r["lever"] for r in rows).most_common())
print("outcome (experiments):", Counter(r["outcome"] for r in exp).most_common())
print("initiated by (experiments):", Counter(r["initiated_by"] for r in exp).most_common())
print("council before the iteration:", Counter(r["council"] for r in rows).most_common())

print("\noutcome by initiator:")
for who in ("evidence", "request"):
    sub = [r for r in exp if r["initiated_by"] == who]
    print(f"  {who:8s} n={len(sub):2d}", Counter(r["outcome"] for r in sub).most_common())

print("\noutcome by lever:")
for lev, _ in Counter(r["lever"] for r in exp).most_common():
    sub = [r for r in exp if r["lever"] == lev]
    print(f"  {lev:17s} n={len(sub):2d}", Counter(r["outcome"] for r in sub).most_common())

half = len(exp) // 2
for name, part in (("first half", exp[:half]), ("second half", exp[half:])):
    c = Counter(r["initiated_by"] for r in part)
    print(f"{name}: iterations {part[0]['iteration']}..{part[-1]['iteration']}, requests {c['request']}/{len(part)}")

# template fields in the iteration boxes of the report (duplicated headings counted once by title)
lines = (ROOT / "docs" / "REPORT.md").read_text(encoding="utf-8").splitlines()
boxes = {}
for i, ln in enumerate(lines):
    if re.match(r"^# Iteration \d", ln) and ln not in boxes:
        box = []
        for nxt in lines[i + 1:]:
            if nxt.startswith("## ") or nxt.startswith("# "):
                break
            box.append(nxt)
        boxes[ln] = "\n".join(box)
fields = ["Changed from", "Why", "Kept the same", "Hypothesis", "Judged by"]
print(f"\niteration boxes in REPORT.md (unique headings): {len(boxes)}")
for f in fields:
    n = sum(bool(re.search(r"\*\*" + f, b)) for b in boxes.values())
    print(f"  with '{f}': {n}")
missing = [h for h, b in boxes.items() if not all(re.search(r"\*\*" + f, b) for f in fields)]
print("  missing a field:", missing)

dates = sorted(re.findall(r"^- Date:\s*(2026-\d\d-\d\d)", "\n".join(lines), re.M))
print(f"\ndated entries: {len(dates)}, {dates[0]} to {dates[-1]}")
print("entry headings:", sum(bool(re.match(r"^## \d{3}", ln)) for ln in lines))
print("council entries:", [ln for ln in lines if re.match(r"^## \d{3} - .*Council:", ln)].__len__())
