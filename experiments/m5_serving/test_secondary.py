"""Purely synthetic test. The GPU launcher is replaced for the entire run."""

from __future__ import annotations

import json
import runpy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import primary
import pytest
from lamport import bench

s = runpy.run_path(str(Path(__file__).with_name("secondary.py")))


def test_schedule_and_replay(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["--tensor-parallel-size", "1", "--max-num-seqs", "5", "--max-model-len", "1024"]
    plan = {
        "engine": "vllm",
        "devices_per_replica": 1,
        "replicas": 1,
        "args": [*args, "--dtype", "float16", "--kv-cache-dtype", "float16"],
        "env": {},
        "realisable": True,
        "unrealised": [],
        "approximations": [],
    }
    Path("plan.vllm.json").write_text(json.dumps(plan))
    Path("default.vllm.json").write_text(json.dumps(bench.baseline_launch(plan)))
    calls = []

    def fake(
        launch: dict[str, Any], model: str, requests: list[Any], clients: int, **kwargs: Any
    ) -> dict[str, Any]:
        assert len(requests) == 90 and clients == 10
        assert [r.output_tokens for r in requests[:10]] == [64] * 10
        assert kwargs["seed"] == 681352 and kwargs["port"] == 38157
        outputs = [r.output_tokens for r in requests[10:]]
        assert sum(outputs) == 5120
        role = "P" if launch == plan else "D"
        calls.append((outputs[0], role))
        speed = 1 if role == "D" else 2 if outputs[0] == 64 else 4
        rows = []
        for i, n in enumerate(outputs):
            start = len(calls) + (i // 10) / speed
            first = start + (0.25 if i % 2 else 0.125) / speed
            rows.append(bench.Record(256, n, start, first, start + 1 / speed, n))
        return {
            "model": model,
            "schema": "bench-result-v1",
            "urls": ["http://127.0.0.1:38157"],
            "seed": 681352,
            "concurrency": clients,
            "warmup": 10,
            "summary": bench.summarise(rows),
            "records": [asdict(row) for row in rows],
        }

    def inspect(path: Path, role: str, requests: int) -> dict[str, int]:
        assert path.name.endswith(f"{role}.0.log") and requests == 90
        return {"http_200": requests}

    monkeypatch.setattr(primary, "offline_inputs", lambda: None)
    monkeypatch.setattr(primary, "launches", lambda: {})
    monkeypatch.setattr(primary, "inspect_log", inspect)
    monkeypatch.setattr(bench, "run_arm", fake)
    folder = Path("raw")
    doc = s["experiment"](folder, run=True)
    assert len(list(folder.glob("*.engine.json"))) == 16
    assert doc == s["experiment"](folder)
    assert calls == [
        (n, role)
        for n, order in zip(
            [64, 16, 112, 64, 112, 64, 64, 16],
            ["DP", "DP", "PD", "PD"] * 2,
            strict=True,
        )
        for role in order
    ]
    assert doc["interaction_geomean"] == pytest.approx(2.0)
    for i, block in enumerate(doc["blocks"]):
        expected = 0.125 if i in (0, 3) else 0.25
        assert block["plan_over_default"] == {"U": 2, "V": 4}
        for workload in ("U", "V"):
            arm = block["cells"][workload]["D"]
            assert arm["short_indices"]["ttft_p90_s"] == expected
            assert arm["long_indices"]["requested_output"] == (64 if workload == "U" else 112)
    with pytest.raises(FileExistsError):
        s["experiment"](folder, run=True)
    path = folder / "03-block1-V-D.json"
    raw = json.loads(path.read_bytes())
    raw["result"]["summary"]["output_tok_s"] *= 2
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="summary"):
        s["experiment"](folder)
    raw["result"]["records"][0]["generated"] = 15
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="length"):
        s["experiment"](folder)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        s["experiment"](folder)
