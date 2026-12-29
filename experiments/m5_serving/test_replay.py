"""Synthetic records only. No network, model files or GPU needed."""

from __future__ import annotations

import json
import runpy
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from lamport import bench

audit = runpy.run_path(str(Path(__file__).with_name("replay.py")))
Doc = dict[str, Any]


def arm(role: str, speed: float, offset: int) -> Doc:
    records = []
    for i in range(60):
        start = offset + (i // 5) / speed
        records.append(bench.Record(256, 64, start, start + 0.1 / speed, start + 1 / speed, 64))
    return {
        **audit["META"],
        "urls": ["http://127.0.0.1:18100"],
        "launch": {"args": audit["ARGS"][role], "env": {}, "replicas": 1},
        "records": [asdict(r) for r in records],
        "summary": bench.summarise(records),
    }


def pair(order: str, index: int = 1) -> Doc:
    # P quadruples throughput. The second launch independently doubles it again.
    a = arm(order[0], 4 if order[0] == "P" else 1, 2 * index)
    b = arm(order[1], 8 if order[1] == "P" else 2, 2 * index + 1)
    return {
        "requests_from": audit["LENGTHS"],
        "baseline": a,
        "plan": b,
        "comparison": bench.compare(a, b, seed=0),
    }


def test_balanced_orders_and_control(tmp_path: Path) -> None:
    for i, order in enumerate(audit["ORDERS"], 1):
        (tmp_path / f"{i:02}-{order}.json").write_text(json.dumps(pair(order, i)))
    dest = tmp_path / "normalized"
    report = audit["replay"](tmp_path, dest)
    assert report["official"]["ratio"] == pytest.approx(8)
    assert report["plan_over_default"]["geomean"] == pytest.approx(4)
    assert report["plan_over_default"]["by_order"] == pytest.approx({"DP": 8, "PD": 2})
    assert report["second_over_first_geomean_excluding_dd"] == pytest.approx(2)
    assert report["dd_second_over_first"] == pytest.approx(2)
    assert (dest / "01-DP.json").read_bytes() == (tmp_path / "01-DP.json").read_bytes()
    raw = json.loads((tmp_path / "02-PD.json").read_text())
    fixed = json.loads((dest / "02-PD.json").read_text())
    assert raw["comparison"]["metrics"]["output_tok_s"]["ratio"] == pytest.approx(0.5)
    assert fixed["comparison"]["metrics"]["output_tok_s"]["ratio"] == pytest.approx(2)
    assert fixed["baseline"] == raw["plan"]
    assert fixed["comparison"] == bench.compare(raw["plan"], raw["baseline"], seed=0)


def test_refuses_corrupt_raw_data() -> None:
    original = pair("DP")
    for path, value in [
        ("baseline.launch.replicas", 2),
        ("plan.launch.args", audit["ARGS"]["D"]),
        ("baseline.model", "wrong"),
        ("plan.warmup", 4),
        ("plan.seed", 0),
        ("plan.records.0.prompt_tokens", 255),
        ("baseline.records.1.generated", 63),
        ("baseline.records.0.error", "failed"),
        ("plan.records.2.first_s", float("nan")),
        ("plan.records.3.end_s", 0),
        ("plan.summary.errors", 1),
        ("comparison.metrics.output_tok_s.ci95.0", 0),
    ]:
        changed = deepcopy(original)
        node: Any = changed
        keys = [int(k) if k.isdigit() else k for k in path.split(".")]
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value
        with pytest.raises(ValueError, match=path.split(".")[0]):
            audit["audit_pair"](changed, "DP")
