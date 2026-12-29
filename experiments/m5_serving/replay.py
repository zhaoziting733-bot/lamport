"""CPU-only audit of five stock Lamport A/B files, in their original launch order.

Run once per backend. The CLI records launch args, not the vLLM binary, inherited
environment, extra flags, prompt IDs or warm-up timings. Verify those separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import geometric_mean
from typing import Any

from lamport import bench

ORDERS = ("DP", "PD", "DD", "PD", "DP")
MODEL = "models/qwen3-0.6b-base"
LENGTHS = {"prompt_tokens": 256, "output_tokens": 64}
META = {
    "schema": "bench-result-v1",
    "model": MODEL,
    "concurrency": 5,
    "warmup": 5,
    "seed": 681351,
}
TP = ["--tensor-parallel-size", "1"]
COMMON = [
    "--max-model-len",
    "1024",
    "--dtype",
    "float16",
    "--kv-cache-dtype",
    "float16",
]
ARGS = {"D": [*TP, *COMMON], "P": [*TP, "--max-num-seqs", "5", *COMMON]}
Doc = dict[str, Any]


def require(ok: bool, where: str) -> None:
    if not ok:
        raise ValueError(where)


def match(actual: Any, expected: Any, where: str) -> None:
    """Compare every saved field, allowing only roundoff in floating-point metrics."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), where)
        for key, value in expected.items():
            match(actual[key], value, f"{where}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), where)
        for i, value in enumerate(expected):
            match(actual[i], value, f"{where}[{i}]")
    elif isinstance(expected, float):
        require(
            type(actual) in (int, float)
            and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14),
            where,
        )
    else:
        require(type(actual) is type(expected) and actual == expected, where)


def audit_arm(arm: Doc, role: str, label: str) -> str:
    match({k: arm[k] for k in META}, META, label)
    match(arm["launch"], {"args": ARGS[role], "env": {}, "replicas": 1}, label + ".launch")
    urls = arm["urls"]
    require(isinstance(urls, list) and len(urls) == 1, label + ".urls")
    port = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})", urls[0])
    require(port is not None and int(port[1]) <= 65535, label + ".port")
    data = arm["records"]
    require(isinstance(data, list) and len(data) == 60, label + ".records")
    records = []
    events = []
    for i, row in enumerate(data):
        at = f"{label}.records[{i}]"
        times = [row[k] for k in ("start_s", "first_s", "end_s")]
        require(all(type(t) in (int, float) and math.isfinite(t) for t in times), at)
        start, first, end = times
        require(0 <= start < first < end, at + ".timestamps")
        match(
            row,
            {
                **LENGTHS,
                "generated": 64,
                "error": None,
                "start_s": start,
                "first_s": first,
                "end_s": end,
            },
            at,
        )
        records.append(bench.Record(**row))
        events.extend([(start, 1), (end, -1)])
    active = 0
    for _, step in sorted(events):
        active += step
        require(active <= 5, label + ".concurrency")
    summary = bench.summarise(records)
    match(arm["summary"], summary, label + ".summary")
    # A window mean must account for all 3,840 generated tokens across the measured span.
    elapsed = max(row["end_s"] for row in data) - min(row["start_s"] for row in data)
    match(summary["output_tok_s"], 3840 / elapsed, label + ".throughput")
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def audit_pair(doc: Doc, order: str) -> tuple[Doc, list[str]]:
    require(order in ORDERS, "unknown launch order")
    match(doc["requests_from"], LENGTHS, "requests_from")
    a, b = doc["baseline"], doc["plan"]
    fingerprints = [audit_arm(a, order[0], "baseline"), audit_arm(b, order[1], "plan")]
    require(a["urls"] == b["urls"], "endpoint changed within pair")
    require(fingerprints[0] != fingerprints[1], "duplicated arm")
    raw = bench.compare(a, b, seed=0)
    match(doc["comparison"], raw, "comparison")
    require(not raw["warnings"], "comparison warnings")
    for slot, arm in (("baseline", a), ("plan", b)):
        match(
            raw["metrics"]["output_tok_s"][slot],
            arm["summary"]["output_tok_s"],
            slot + ".window_mean",
        )
    # In a PD file the first CLI slot is P. Rebootstrap in D,P order, including the CI.
    if order == "PD":
        a, b = b, a
        comparison = bench.compare(a, b, seed=0)
    else:
        comparison = raw
    return {**doc, "baseline": a, "plan": b, "comparison": comparison}, fingerprints


def describe(rows: list[Doc]) -> Doc:
    require(tuple(r["order"] for r in rows) == ORDERS, "incomplete schedule")
    pairs = [r for r in rows if r["order"] != "DD"]
    ratios = [r["metrics"]["output_tok_s"]["ratio"] for r in pairs]
    by_order = {
        order: geometric_mean(
            r["metrics"]["output_tok_s"]["ratio"] for r in pairs if r["order"] == order
        )
        for order in ("DP", "PD")
    }
    return {
        "official": rows[0]["metrics"]["output_tok_s"],
        "plan_over_default": {
            "pairs": len(ratios),
            "geomean": geometric_mean(ratios),
            "by_order": by_order,
            "range": [min(ratios), max(ratios)],
            "above_one": sum(x > 1 for x in ratios),
        },
        "second_over_first_geomean_excluding_dd": geometric_mean(
            r["second_over_first"] for r in pairs
        ),
        "dd_second_over_first": rows[2]["second_over_first"],
        "runs": rows,
    }


def replay(directory: Path, normalized: Path | None = None) -> Doc:
    """Never overwrite the CLI inputs. Emit consistently oriented copies only on request."""
    rows, copies = [], {}
    seen: set[str] = set()
    for i, order in enumerate(ORDERS, 1):
        name = f"{i:02}-{order}.json"
        raw = (directory / name).read_bytes()
        try:
            original = json.loads(raw)
            doc, fingerprints = audit_pair(original, order)
            require(seen.isdisjoint(fingerprints), "reused timing records")
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        seen.update(fingerprints)
        rows.append(
            {
                "file": name,
                "order": order,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "orientation": "D2/D1" if order == "DD" else "P/D",
                "second_over_first": original["comparison"]["metrics"]["output_tok_s"]["ratio"],
                "metrics": doc["comparison"]["metrics"],
            }
        )
        copies[name] = (
            (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode() if order == "PD" else raw
        )
    result = describe(rows)
    if normalized is not None:
        normalized.mkdir(parents=True, exist_ok=False)
        for name, contents in copies.items():
            (normalized / name).write_bytes(contents)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="raw files for a single backend")
    parser.add_argument("--normalized", type=Path, help="a new directory for D-first copies")
    args = parser.parse_args()
    print(json.dumps(replay(args.directory, args.normalized), indent=2, allow_nan=False))
