"""Fixed-budget workload diagnostic. Run from the directory with both launch files.

`python secondary.py run secondary-raw` opens 16 fresh local servers in sequence.
Keep the sibling .logs directory private. `python secondary.py replay secondary-raw`
only needs the saved JSON, the two launches and the stock Lamport client.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import geometric_mean
from typing import Any

import primary
from lamport import bench

Doc = dict[str, Any]
# Workload order, engine order within both pairs, parity of short outputs in V.
BLOCKS = (("UV", "DP", 0), ("VU", "PD", 1), ("VU", "DP", 1), ("UV", "PD", 0))
MODEL = "models/qwen3-0.6b-base"
EXTRA = ["--host", "127.0.0.1", "--kv-cache-memory-bytes", "1073741824"]
PORT = 38157
SEED = 681352
CLIENTS = 10
COUNT = 80


def require(valid: bool, label: str) -> None:
    if not valid:
        raise ValueError(label)


def launches() -> dict[str, Doc]:
    plan = json.loads(Path("plan.vllm.json").read_text())
    default = json.loads(Path("default.vllm.json").read_text())
    require(default == bench.baseline_launch(plan), "default changed")
    require(plan["engine"] == "vllm" and plan["devices_per_replica"] == 1, "engine")
    require(plan["replicas"] == 1 and plan["env"] == {}, "topology or environment")
    require(plan["realisable"] and not plan["unrealised"] and not plan["approximations"], "plan")
    tp = ["--tensor-parallel-size", "1"]
    common = ["--max-model-len", "1024", "--dtype", "float16", "--kv-cache-dtype", "float16"]
    require(default["args"] == [*tp, *common], "default args")
    require(plan["args"] == [*tp, "--max-num-seqs", "5", *common], "plan args")
    return {"P": plan, "D": default}


def lengths(workload: str, short: int) -> list[int]:
    if workload == "U":
        return [64] * COUNT
    return [16 if i % 2 == short else 112 for i in range(COUNT)]


def group(rows: list[Doc]) -> Doc:
    latency = [row["end_s"] - row["start_s"] for row in rows]
    ttft = [row["first_s"] - row["start_s"] for row in rows]
    return {
        "n": len(rows),
        "requested_output": rows[0]["output_tokens"],
        "ttft_p90_s": bench.percentile(ttft, 90),
        "completion_p50_s": bench.percentile(latency, 50),
        "completion_p90_s": bench.percentile(latency, 90),
    }


def audit(result: Doc, outputs: list[int], short: int) -> Doc:
    expected = {
        "schema": "bench-result-v1",
        "model": MODEL,
        "urls": [f"http://127.0.0.1:{PORT}"],
        "concurrency": CLIENTS,
        "seed": SEED,
        "warmup": CLIENTS,
    }
    for key, value in expected.items():
        require(result[key] == value, key)
    rows = result["records"]
    require(len(rows) == COUNT, "request count")
    events: list[tuple[float, int]] = []
    for i, (row, target) in enumerate(zip(rows, outputs, strict=True)):
        require(row["error"] is None and row["prompt_tokens"] == 256, f"request {i}")
        require(row["generated"] == row["output_tokens"] == target, f"length {i}")
        times = [row[k] for k in ("start_s", "first_s", "end_s")]
        require(all(type(t) in (int, float) and math.isfinite(t) for t in times), f"time {i}")
        start, first, end = times
        require(0 <= start < first < end, f"time order {i}")
        events.extend(((start, 1), (end, -1)))
    active = 0
    for _, change in sorted(events):
        active += change
        require(active <= CLIENTS, "concurrent requests")
    summary = bench.summarise([bench.Record(**row) for row in rows])
    require(summary == result["summary"], "summary")
    require(sum(r["generated"] for r in rows) == 5120, "budget")
    return {
        "output_tok_s": summary["output_tok_s"],
        "ttft_p90_s": summary["ttft_s"]["p90"],
        "short_indices": group(rows[short::2]),
        "long_indices": group(rows[1 - short :: 2]),
    }


def capture(path: Path, prefix: Path, meta: Doc, outputs: list[int]) -> None:
    requests = [bench.Request(256, n) for n in [64] * CLIENTS + outputs]
    result = bench.run_arm(
        meta["launch"],
        MODEL,
        requests,
        CLIENTS,
        seed=SEED,
        extra=EXTRA,
        port=PORT,
        log_prefix=prefix,
        startup_timeout=180,
    )
    # Keep a failed arm for diagnosis even when no metric could be computed.
    with path.open("x") as f:
        json.dump({"meta": meta, "result": bench.finite(result)}, f, indent=2, allow_nan=False)
        f.write("\n")


def experiment(directory: Path, *, run: bool = False) -> Doc:
    configs = launches()
    if run:
        frozen = primary.launches()
        primary.offline_inputs()
    logs = directory.with_name(directory.name + ".logs")
    if run:
        directory.mkdir()
        logs.mkdir()
    seen: set[str] = set()
    blocks = []
    index = 0
    for block, (workloads, order, short) in enumerate(BLOCKS, 1):
        cells: dict[str, Doc] = {}
        ratios = {}
        for workload in workloads:
            outputs = lengths(workload, short)
            arms: Doc = {}
            for role in order:
                index += 1
                path = directory / f"{index:02}-block{block}-{workload}-{role}.json"
                meta = {
                    "index": index,
                    "block": block,
                    "workload": workload,
                    "role": role,
                    "launch": configs[role],
                    "extra": EXTRA,
                    "warmup_outputs": [64] * CLIENTS,
                    "outputs": outputs,
                }
                if run:
                    print(path.name, flush=True, file=sys.stderr)
                    require(primary.launches() == frozen, "frozen inputs changed")
                    capture(path, logs / path.stem, meta, outputs)
                    evidence = primary.inspect_log(
                        logs / f"{path.stem}.0.log", role, COUNT + CLIENTS
                    )
                    primary.save(directory / f"{path.stem}.engine.json", evidence)
                    require(primary.launches() == frozen, "inputs changed during run")
                raw = path.read_bytes()
                doc = json.loads(raw)
                require(doc["meta"] == meta, f"{path.name}: launch or schedule")
                result = doc["result"]
                metrics = audit(result, outputs, short)
                signature = json.dumps(result["records"], sort_keys=True)
                require(signature not in seen, f"{path.name}: repeated records")
                seen.add(signature)
                arms[role] = {
                    "file": path.name,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    **metrics,
                }
            cells[workload] = arms
            ratios[workload] = arms["P"]["output_tok_s"] / arms["D"]["output_tok_s"]
        blocks.append(
            {
                "block": block,
                "workloads": workloads,
                "order": order,
                "short_parity": short,
                "cells": cells,
                "plan_over_default": ratios,
                "interaction": ratios["V"] / ratios["U"],
            }
        )
    return {
        "blocks": blocks,
        "interaction_geomean": geometric_mean(b["interaction"] for b in blocks),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "replay"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = experiment(args.directory, run=args.mode == "run")
    print(json.dumps(report, indent=2, allow_nan=False))
