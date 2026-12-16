"""Aggregate a single non-overlapping operator statistics table."""
import csv
import math
import sys
from collections import defaultdict

totals = defaultdict(lambda: [0, 0.0])
with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        key = tuple(row[k] for k in ("Rank", "Chunk", "Step", "OP Type"))
        n, us = int(row["Count"]), float(row["Total Time(us)"])
        if n < 0 or us < 0 or not math.isfinite(us):
            raise ValueError(key)
        totals[key][0] += n
        totals[key][1] += us
if not totals:
    sys.exit("Empty table")
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["Rank", "Chunk", "Step", "Operator", "Calls", "KernelSum_ms"])
for key, (count, us) in sorted(totals.items()):
    out.writerow([*key, count, round(us / 1000, 6)])
