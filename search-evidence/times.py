"""Read Criterion's middle time estimate in each of the three stock search cases."""
from pathlib import Path
import re
from statistics import median

root = Path(__file__).resolve().parent
groups = {"base": [], "candidate": []}
for pair in range(2):
    for variant in (("base", "candidate") if pair == 0 else ("candidate", "base")):
        data = (root / f"official-{pair}-{variant}.log").read_text()
        times = re.findall(r"time:\s+\[[\d.]+ \w+\s+([\d.]+) (\w+)\s+", data)
        if len(times) != 3:
            raise ValueError(f"expected 3 cases in {variant} pair {pair}")
        row = [float(v) * {"ms": 1, "µs": 0.001, "us": 0.001, "s": 1000}[u] for v, u in times]
        row.append(sum(row))
        print(pair, variant, *[f"{t:.4f}" for t in row])
        groups[variant].append(row)

print("case | base ms | candidate ms | change")
for name, a, b in zip(("H100", "SN40L", "MoE", "sum"), *[zip(*rows) for rows in groups.values()]):
    print(f"{name} | {median(a):.4f} | {median(b):.4f} | {(median(b)/median(a)-1):+.2%}")
