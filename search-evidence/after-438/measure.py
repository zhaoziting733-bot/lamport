"""Compare two stock Criterion search executables in six interleaved pairs.

python3 measure.py BASE CANDIDATE --out RESULTS
python3 measure.py --analyze-only --out RESULTS

A is the base, B is the candidate. A positive reduction means B took less time.
Only Criterion's middle estimate counts. Its automatic change lines compare
adjacent invocations, which can be two runs of the same executable.
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path
from statistics import median

ORDER = ("AB", "BA") * 3
CASES = (
    "search/dense-405b-h100x64",
    "search/dense-405b-sn40l-64",
    "search/moe-1t-h100x1024",
)
UNITS = {"s": 3, "ms": 0, "us": -3, "µs": -3, "μs": -3, "ns": -6, "ps": -9}
ROW = re.compile(r"^(search/\S+)\s+time:\s*\[([^\]]+)\]", re.MULTILINE)


def parse(log):
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(encoding="utf-8"))
    rows = ROW.findall(text)
    if tuple(name for name, _ in rows) != CASES:
        raise ValueError(f"{log.name}: expected each stock search exactly once in order")
    times = {}
    for name, interval in rows:
        lo, lu, mid, mu, hi, hu = interval.split()
        values = [Decimal(v).scaleb(UNITS[u]) for v, u in ((lo, lu), (mid, mu), (hi, hu))]
        if not all(v.is_finite() for v in values) or not 0 < values[0] <= values[1] <= values[2]:
            raise ValueError(f"{log.name}: invalid time interval for {name}")
        times[name] = values[1]
    times["total"] = sum(times.values())
    return times


def compare(a, b):
    return {
        "base_ms": a,
        "candidate_ms": b,
        "delta_ms": b - a,
        "reduction_pct": 100 * (a - b) / a,
    }


def schedule(directory):
    for pair, order in enumerate(ORDER, 1):
        for position, label in enumerate(order, 1):
            number = 2 * (pair - 1) + position
            yield pair, label, directory / f"{number:02}-pair-{pair}-{label}.log"


def analyze(directory):
    runs = {(pair, label): parse(log) for pair, label, log in schedule(directory)}
    pairs = []
    for i, order in enumerate(ORDER, 1):
        a, b = runs[i, "A"], runs[i, "B"]
        results = {key: compare(a[key], b[key]) for key in a}
        pairs.append({"pair": i, "order": order, "results": results})

    def summarize(group):
        summary = {}
        for key in (*CASES, "total"):
            rows = [pair["results"][key] for pair in group]
            stats = compare(
                median(row["base_ms"] for row in rows),
                median(row["candidate_ms"] for row in rows),
            )
            stats["candidate_wins"] = sum(row["delta_ms"] < 0 for row in rows)
            stats["ties"] = sum(row["delta_ms"] == 0 for row in rows)
            stats["median_paired_reduction_pct"] = median(row["reduction_pct"] for row in rows)
            summary[key] = stats
        return summary

    return {
        "sequence": " ".join(ORDER),
        "method": "Sum the three middle estimates per run, then compare revision medians.",
        "medians": summarize(pairs),
        "medians_by_order": {
            order: summarize([pair for pair in pairs if pair["order"] == order])
            for order in ("AB", "BA")
        },
        "pairs": pairs,
    }


def collect(directory, a, b):
    binaries = {"A": a.resolve(strict=True), "B": b.resolve(strict=True)}
    if a.samefile(b) or not all(p.is_file() and os.access(p, os.X_OK) for p in binaries.values()):
        raise ValueError("Expected two distinct executable files")
    directory.mkdir(parents=True, exist_ok=False)
    # Isolate Criterion's automatic reports. The raw console logs are sufficient for replay.
    with tempfile.TemporaryDirectory(dir=directory) as reports:
        env = dict(os.environ, CRITERION_HOME=str(Path(reports).resolve()))
        for pair, label, log in schedule(directory):
            print(f"Pair {pair}/{len(ORDER)}, {label}", flush=True)
            with log.open("xb") as stream:
                result = subprocess.run(
                    [binaries[label], "--bench", "--noplot"],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            if result.returncode:
                raise RuntimeError(f"{log.name}: benchmark exited with {result.returncode}")
            parse(log)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", nargs="?", type=Path)
    parser.add_argument("candidate", nargs="?", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.analyze_only:
        if args.base or args.candidate:
            parser.error("--analyze-only takes no executables")
    elif not args.base or not args.candidate:
        parser.error("supply BASE and CANDIDATE, or use --analyze-only")
    else:
        collect(args.out, args.base, args.candidate)
    report = analyze(args.out)
    data = json.dumps(report, default=float, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(data + "\n", encoding="utf-8")
    print(json.dumps(report["medians"], default=float, indent=2))


if __name__ == "__main__":
    main()
