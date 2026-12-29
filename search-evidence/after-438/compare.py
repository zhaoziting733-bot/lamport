"""Recreate the frozen #438 requests, then verify both sets of result records."""

import argparse
import hashlib
import json
import re
from collections import Counter
from itertools import zip_longest
from pathlib import Path

SUITES = {
    "original": (11096, "e98bbc46b5af05d9f51bc33dd379bb2eec9b6d3e9ada6a989748bc95246eee18"),
    "expanded": (6083, "2b7d97f42ad0eb1bb96a1a7398e8617f2fa96416a95ecefd219a11f571a173b3"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract(archive, suite):
    tables = list((archive / "after-441" / "records" / suite).glob("*.tsv"))
    if len(tables) != 12:
        raise ValueError(f"Expected 12 tables for {suite}")
    rows = []
    for table in tables:
        for line in table.read_text(encoding="utf-8").splitlines()[1:]:
            fields = line.split("\t")
            rows.append((int(fields[0]), "\t".join(fields[1:14]) + "\n"))
    rows.sort()
    if [i for i, _ in rows] != list(range(1, SUITES[suite][0] + 1)):
        raise ValueError(f"Missing or duplicated ordinal in {suite}")
    return "".join(text for _, text in rows).encode("utf-8")


def check(suite, requests, folder):
    a, b = [(folder / f"{suite}-{tag}.tsv").read_bytes() for tag in ("base", "core")]
    if a != b:
        for i, (left, right) in enumerate(zip_longest(a.splitlines(), b.splitlines()), 1):
            if left != right:
                raise ValueError(f"{suite} mismatch at row {i}: {left} vs {right}")
        raise ValueError(f"{suite} line endings differ")
    outputs = a.decode("utf-8").splitlines()
    counts = Counter()
    for i, (row, answer) in enumerate(zip(requests, outputs, strict=True), 1):
        fields = answer.split("\t")
        if (len(fields) != 7 or fields[0] != row.split("\t")[0]
                or not re.fullmatch("[0-9a-f]{64}", fields[1])
                or fields[2] not in {"plan", "none"}
                or not all(s.isdecimal() for s in fields[3:])):
            raise ValueError(f"Invalid result in {suite} at row {i}")
        counts[fields[2]] += 1
        counts["with_ties"] += int(fields[6]) > 0
    return dict(counts, base_sha256=digest(a), core_sha256=digest(b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Checkout of the #438 evidence revision")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    args.inputs.mkdir(parents=True, exist_ok=True)
    result = {}
    seen = set()
    count = 0
    for suite, (number, checksum) in SUITES.items():
        path = args.inputs / f"paired-{suite}.tsv"
        raw = extract(args.archive, suite) if args.archive else path.read_bytes()
        requests = raw.decode("utf-8").splitlines()
        if digest(raw) != checksum or len(requests) != number:
            raise ValueError(f"Input differs from published {suite} list")
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError(f"Unexpected existing inputs for {suite}")
        else:
            path.write_bytes(raw)
        seen.update(requests)
        count += number
        result[suite] = {"requests": number, "input_sha256": checksum}
        if args.results:
            result[suite].update(check(suite, requests, args.results))
    print(json.dumps(dict(result, total=count, distinct=len(seen)), indent=2))


if __name__ == "__main__":
    main()
